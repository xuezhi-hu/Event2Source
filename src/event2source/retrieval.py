"""Select ranked events by source novelty and pack original dialogue evidence."""

from collections import defaultdict

from .events import CALENDAR, DASH_BOUNDARY, recover_dash_dates


def source_ids(event):
    return list(dict.fromkeys(ref['turn_id'] for ref in [event['primary_source'], *event['support_sources']]))



def ranked_hits(candidate_ids, scores, entries):
    ranked = sorted(zip(candidate_ids, scores), key=lambda pair: (-pair[1], pair[0]))
    output = {}
    for uid, score in ranked:
        event_id = entries[uid]['event_id']
        output.setdefault(event_id, {'event_id': event_id, 'entry_id': uid, 'score': float(score)})
    return list(output.values())



def select_distinct_sources(ranked, events, limit=15):
    """Spend slots on events that add at least one original turn to the evidence."""
    selected, covered = [], set()
    for hit in ranked:
        ids = set(source_ids(events[hit['event_id']]))
        if ids <= covered:
            continue
        selected.append(hit)
        covered.update(ids)
        if len(selected) == limit:
            break
    return selected



def calendar_note(event):
    start, end = event['event_time_start'], event['event_time_end']
    span = start if start == end else f'{start} to {end}'
    label = 'Scheduled date' if event['time_role'] == 'scheduled' else 'Event date'
    if event['time_role'] == 'unspecified':
        label = 'Calendar reference'
    return f'{label} for "{event["time_expression"]}": {span}'

def _sentence_bounds(text, start, end):
    """Expand an event span to the smallest readable sentence span."""
    start = max(0, min(len(text), start))
    end = max(start, min(len(text), end))
    left = max(text.rfind(mark, 0, start) for mark in '.!?\n') + 1
    # Retain the following sentence when the event span ends on punctuation:
    # the tested compact-evidence variant uses it as local context.
    right_candidates = [text.find(mark, end) for mark in '.!?\n']
    right_candidates = [value for value in right_candidates if value >= 0]
    right = (min(right_candidates) + 1) if right_candidates else len(text)
    return left, max(left, right)


def _event_snippet(turn, refs):
    """Return source text for the selected event without copying a whole long turn."""
    text = turn['text'].strip()
    spans = [(max(0, ref['start']), min(len(turn['text']), ref['end'])) for ref in refs]
    spans = [(start, end) for start, end in spans if end > start]
    if not spans:
        return text
    start = min(start for start, _ in spans)
    end = max(end for _, end in spans)
    # Short messages are useful as complete question/answer context. Long
    # messages are clipped to the sentence(s) that contain the indexed event.
    if len(text.split()) <= 96 and start <= 8 and end >= len(turn['text'].rstrip()) - 8:
        return text
    left, right = _sentence_bounds(turn['text'], start, end)
    snippet = turn['text'][left:right].strip()
    return snippet or text[start:end].strip() or text



def _clip_paragraph(paragraph, render_with, tok, budget):
    """Keep the source header intact and clip only original content."""
    cut = paragraph.find('] ')
    if cut < 0:
        return ''
    header, body = paragraph[:cut + 2], paragraph[cut + 2:]
    if tok.count(render_with(header)) > budget:
        return ''
    # Slice the original text, not a decoded token prefix: a token boundary can
    # fall inside a UTF-8 character and otherwise introduce a replacement glyph.
    low, high = 0, len(body)
    while low < high:
        mid = (low + high + 1) // 2
        trial = header + body[:mid].rstrip()
        if tok.count(render_with(trial)) <= budget:
            low = mid
        else:
            high = mid - 1
    if not low or not body[:low].rstrip():
        return ''
    return header + body[:low].rstrip()



def assemble(selected, events, turns, dash_parser, tokenizer, max_tokens, *, clip_overflow=False):
    selected_events = [events[hit['event_id']] for hit in selected]
    ids = {uid for event in selected_events for uid in source_ids(event)}
    primary_ids = {event['primary_source']['turn_id'] for event in selected_events}
    referenced_turns = defaultdict(set)
    for event in events.values():
        primary_id = event['primary_source']['turn_id']
        if primary_id not in primary_ids or not event.get('relative_reference'):
            continue
        antecedent = events.get(event['reference_event_id'])
        if antecedent is not None and antecedent.get('identified_object'):
            antecedent_id = antecedent['primary_source']['turn_id']
            if antecedent_id != primary_id:
                referenced_turns[primary_id].add(antecedent_id)
    # A matched sentence retrieves its full utterance, which may contain a referring clause.
    for linked in referenced_turns.values():
        if len(linked) == 1:
            ids.update(linked)
    dates = defaultdict(dict)
    for event in selected_events:
        anchor = event.get('time_anchor') or {}
        if (anchor.get('basis') != 'mention_time' or not event.get('event_time_start')
                or not (event.get('time_role') in {'actual', 'scheduled'} or
                        (event.get('time_resolution') == 'resolved' and event['status'] == 'asserted'))):
            continue
        dates[event['primary_source']['turn_id']][calendar_note(event)] = None
    # Keep the exact source references for every selected event.  The previous
    # implementation copied the complete turn, which made a single hit in a
    # long assistant message consume the entire evidence budget.
    refs_by_turn = defaultdict(list)
    for event in selected_events:
        for ref in [event['primary_source'], *event['support_sources']]:
            refs_by_turn[ref['turn_id']].append(ref)
    archive = {row['id']: row for row in turns}
    priority = []
    for event in selected_events:
        for uid in source_ids(event):
            if uid in ids and uid not in priority:
                priority.append(uid)
    priority.extend(row['id'] for row in turns if row['id'] in ids and row['id'] not in priority)
    evidence = {}
    for uid in priority:
        row = archive[uid]
        snippet = _event_snippet(row, refs_by_turn.get(uid, []))
        paragraph = f"[{row['date']} | {row['role']} | {uid}] {snippet}"
        if dash_parser is not None and DASH_BOUNDARY.search(row['text']) and CALENDAR.search(row['text']):
            for event in recover_dash_dates(dash_parser(row['text']), row, dash_parser):
                dates[row['id']][calendar_note(event)] = None
        if row['id'] in dates:
            paragraph += '\n[Rule-based calendar notes: ' + '. '.join(dates[row['id']]) + ']'
        def render_with(text):
            candidate = dict(evidence, **{uid: text})
            return '\n\n'.join(candidate[t['id']] for t in turns if t['id'] in candidate)

        if tokenizer.count(render_with(paragraph)) > max_tokens:
            if clip_overflow:
                partial = _clip_paragraph(paragraph, render_with, tokenizer, max_tokens)
                if partial:
                    evidence[uid] = partial
                break
            continue
        evidence[uid] = paragraph
    picked_ids = [row['id'] for row in turns if row['id'] in evidence]
    return '\n\n'.join(evidence[uid] for uid in picked_ids), picked_ids
