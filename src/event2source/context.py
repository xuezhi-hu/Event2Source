"""Build speaker-aware retrieval text without rewriting source claims."""
import re

from .events import source_ref

SOCIAL = re.compile(r"(?:hey|hello|hi|thanks|thank you|wow|awesome|cool|nice|okay|ok|great|congrats|good morning|long time no see|how are you|what's up)[ !?,.]*", re.I)
DEPENDENT = re.compile(r"^(?:yes|no|yeah|yep|sure|absolutely|it|he|she|they|this|that|these|those|his|her|their|its|we|the latter|the former)\b", re.I)


def contextualize(rows, turn, previous, count, include_prior=True):
    """Previous turns are chronological, visible and restricted to the current session."""
    def social(text):
        text = text.strip()
        for other in previous:
            text = re.sub(r'[, ]+' + re.escape(other['role']) + r'(?=[!.?]*$)', '', text, flags=re.I)
        return bool(SOCIAL.fullmatch(text)) or not any(c.isalnum() for c in text)

    facts = [r for r in rows if not social(r['source_text'])]
    for row in facts:
        text = row['source_text'].strip()
        row['context_rule'] = 'standalone'
        context = []
        dependent = (DEPENDENT.match(text) or not row['subject'] or len(text.split()) <= 8
                     or 'object' in row['unresolved_fields'])
        if include_prior and not text.endswith('?'):
            for prior in reversed(previous):
                if prior['role'] == turn['role'] or social(prior['text']):
                    continue
                questions = [s for s in re.split(r'(?<=[.!?])\s+', prior['text'])
                             if s.endswith('?') and not social(s)]
                if questions and (dependent or row is facts[0]):
                    context = [prior, questions[-1]]
                    row['context_rule'] = 'question_answer'
                elif dependent and DEPENDENT.match(text):
                    context = [prior, prior['text']]
                    row['context_rule'] = 'dialogue_reference'
                break
        parts = [f"{turn['role']}: {text}"]
        if context and count(context[1]) <= 128:
            prior, excerpt = context
            parts.append(f"{prior['role']}: {excerpt}")
            if not any(s['turn_id'] == prior['id'] for s in row['support_sources']):
                row['support_sources'].append(source_ref(prior))
        if row['reference_event_id'] and '\n' in row['index_text']:
            antecedent = row['index_text'].splitlines()[-1]
            if antecedent not in text:
                parts.append(antecedent)
        if row['event_time_start']:
            parts.append(row['event_time_start'])
        row['index_text'] = '\n'.join(dict.fromkeys(parts))
        row['index_aliases'] = []
        row['time_resolution'] = 'resolved' if row['event_time_start'] else 'unknown'
    return facts
