"""Extract predicates and their constraints while retaining exact source offsets."""

from datetime import date, timedelta
from hashlib import sha256
import re

from .time_rules import CALENDAR, YEAR, RELATIONAL, NUMBERS, normalized_date, time_metadata


MONEY = re.compile(
    r"(?<![\w.])(?:(?P<sign>[$€£])\s*(?P<prefix>\d+(?:,\d{3})*(?:\.\d+)?)|"
    r"(?P<suffix>\d+(?:,\d{3})*(?:\.\d+)?)\s*(?P<unit>USD|EUR|GBP|(?:US )?dollars?|euros?|pounds sterling)\b)", re.I
)
QUANTITY = re.compile(r"\b(\d+(?:\.\d+)?)\s*(minutes?|hours?|days?|weeks?|months?|years?|miles?|kilometers?|km|kg|liters?)\b", re.I)

SUBJECT = {'nsubj', 'nsubjpass', 'csubj', 'csubjpass'}
OBJECT = {'dobj', 'obj', 'iobj', 'dative', 'attr', 'oprd', 'acomp'}
PLAN = {'plan', 'intend', 'hope', 'want', 'consider', 'expect', 'schedule'}
CONDITIONAL = {'if', 'unless', 'provided', 'assuming'}
REPORT = {'say', 'tell', 'claim', 'think', 'report', 'suggest', 'recommend', 'ask'}
CANCEL = {'cancel', 'abandon', 'postpone'}
PRONOUNS = {'it', 'they', 'them', 'this', 'that', 'one', 'ones'}
STATE = {'live': 'residence', 'reside': 'residence', 'move': 'residence',
         'work': 'workplace', 'prefer': 'preference', 'like': 'preference'}
DISTRIBUTIVE = {'visit', 'meet', 'contact', 'interview', 'call', 'read', 'watch'}
LATER = re.compile(r'\b(\d{1,4}|' + '|'.join(NUMBERS) + r') (days?|weeks?) (later|earlier|before|after)\b', re.I)
KEY = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", re.I)
QUOTED = re.compile(r'["“][^"”]+["”]')


def lemma(token):
    return (token.lemma_ or token.text).lower()


def subject(head):
    direct = next((t for t in head.children if t.dep_ in SUBJECT), None)
    if direct is None and head.dep_ == 'conj' and head.head.pos_ in {'VERB', 'AUX'}:
        return subject(head.head)
    return direct


def noun_span(token):
    keep = {'amod', 'compound', 'nummod', 'poss', 'det', 'flat'}
    tokens = [token] + [t for t in token.children if t.dep_ in keep]
    return token.doc[min(t.i for t in tokens):max(t.i for t in tokens) + 1]


def entity_key(span):
    words = [lemma(t) for t in span if not t.is_punct and t.dep_ not in {'det', 'poss'}]
    return ' '.join(words)


def objects(head, structural=False):
    values = [t for t in head.children if t.dep_ in OBJECT and not t.is_space and t.pos_ not in {'NUM', 'SYM'}]
    if not values:
        values = [obj for prep in head.children if prep.dep_ in {'prep', 'agent'}
                  and lemma(prep) in ({'to'} if not structural and lemma(head) == 'move' else {'to', 'in', 'at', 'from', 'for', 'with'})
                  for obj in prep.children if obj.dep_ == 'pobj' and obj.ent_type_ not in {'DATE', 'TIME'}
                  and obj.pos_ not in {'NUM', 'SYM'}]
    shared_and = {'and', '&'}
    return [(value, *[c for c in value.conjuncts if c.dep_ == 'conj'
                      and any(lemma(t) in shared_and for t in [*c.children, *value.children] if t.dep_ == 'cc')])
            for value in values]


def described_reference(head, arguments, sent):
    """Recognize a demonstrative object with a second-person identifying clause."""
    if head is None:
        return None
    for argument in arguments:
        if not any(t.dep_ == 'det' and lemma(t) in {'that', 'those'} for t in argument.children):
            continue
        for verb in sent:
            if (verb.head not in (argument, head) or verb.dep_ not in {'relcl', 'ccomp'}
                    or not 0 < verb.i - argument.i <= 5 or lemma(verb) not in REPORT):
                continue
            actor = subject(verb)
            if (actor is not None and lemma(actor) == 'you'
                    and not any(t.dep_ in OBJECT | {'neg'} or t.tag_ == 'MD' for t in verb.children)):
                return {'predicate': lemma(verb), 'object_head': lemma(argument)}
    return None


def reference_object(head, arguments, actor, turn, sent, polarity, status):
    """Keep the utterance that explicitly identifies the object of a speech act."""
    if head is None or lemma(head) not in REPORT or polarity != 'affirmed':
        return None
    if status in {'planned', 'negated', 'conditional', 'cancelled', 'quoted'}:
        return None
    if actor == turn['role'] and len(arguments) == 1 and arguments[0].pos_ in {'NOUN', 'PROPN'}:
        span = noun_span(arguments[0])
        if len(entity_key(span).split()) > 1 or arguments[0].pos_ == 'PROPN':
            return {'object_head': lemma(arguments[0]), 'label': entity_key(span), 'quoted': False}
    # An elliptical endorsement can identify a single named work in its own turn.
    if (lemma(head) in {'suggest', 'recommend'} and subject(head) is None and head.dep_ == 'ROOT' and head.tag_ == 'VB'
            and not sent.text.rstrip().endswith('?') and len(arguments) == 1 and lemma(arguments[0]) == 'it'):
        labels = {match.group()[1:-1].strip() for match in QUOTED.finditer(head.doc.text[:sent.start_char])}
        if len(labels) == 1:
            return {'object_head': None, 'label': next(iter(labels)).casefold(), 'quoted': True}
    return None


def source_ref(turn, start=0, end=None):
    return {'turn_id': turn['id'], 'session_id': turn['session'],
            'start': start, 'end': len(turn['text']) if end is None else end}


def predicate_heads(sent, complete=False):
    root = sent.root
    if root.pos_ not in {'VERB', 'AUX'} and not any(t.dep_ == 'cop' for t in root.children):
        return []
    heads = [root]
    for token in sent:
        if (complete and token.pos_ == 'VERB' and token.dep_ in {'relcl', 'parataxis', 'ccomp', 'advcl'}
                and subject(token) is not None and lemma(root) not in REPORT | PLAN
                and not any(t.dep_ == 'neg' or t.tag_ == 'MD' for t in root.children)
                and not sent.text.rstrip().endswith('?')):
            heads.append(token)
            continue
        if token.pos_ not in {'VERB', 'AUX'} or token.dep_ != 'conj':
            continue
        parent = token.head
        while parent.dep_ == 'conj' and parent.head != parent:
            parent = parent.head
        if parent == root and subject(token) is not None:
            heads.append(token)
    return sorted(heads, key=lambda t: t.i)


def is_conditional(head):
    return any(t.dep_ == 'mark' and lemma(t) in CONDITIONAL for t in head.subtree)


def time_expressions(sent, heads):
    """Walk dependency governors before normalizing a date for each predicate."""
    found = []
    start = sent.start_char
    for pattern in (LATER, CALENDAR, YEAR, RELATIONAL):
        for m in pattern.finditer(sent.text):
            if not any(m.start() < b and a < m.end() for a, b, _, _ in found):
                found.append((m.start(), m.end(), m.group(), pattern))
    assigned = {head.i: [] for head in heads}
    for a, b, text, pattern in sorted(found, key=lambda row: row[0]):
        span = sent.doc.char_span(start + a, start + b, alignment_mode='expand')
        if not span:
            continue
        # Some temporal modifiers are attached to a noun phrase rather than the event.
        # Keep them unknown when a relative clause or a reported action intervenes.
        cursor = span.root
        for ancestor in (cursor, *cursor.ancestors):
            if ancestor.i in assigned:
                assigned[ancestor.i].append((text, pattern))
                break
            if ancestor.dep_ in {'relcl', 'ccomp', 'acl', 'advcl'} and ancestor.pos_ == 'VERB':
                break
    return assigned


def resolve_time(expressions, turn, status, prior):
    when = {'mention_time': turn['date'] or None, 'event_time_start': None, 'event_time_end': None,
            'time_expression': None, 'time_precision': 'unknown', 'time_anchor': None,
            'time_role': 'scheduled' if status == 'planned' else 'actual' if status == 'completed' else 'unspecified'}
    if not expressions:
        return when
    when['time_expression'] = ' / '.join(value for value, _ in expressions)
    if len(expressions) != 1 or status in {'conditional', 'quoted', 'negated', 'uncertain'}:
        return when
    value, pattern = expressions[0]
    if pattern is LATER:
        count, unit, direction = LATER.fullmatch(value).groups()
        # Bare later/earlier can refer to a previous unambiguous day in this turn.
        if len(prior) == 1 and direction.lower() in {'later', 'earlier'}:
            anchor = prior[0]
            if anchor['event_time_end'] and anchor['time_precision'] == 'day' and anchor['time_role'] == 'actual':
                amount = int(count) if count.isdigit() else NUMBERS[count.lower()]
                delta = amount * (7 if unit.startswith('week') else 1) * (-1 if direction.lower() == 'earlier' else 1)
                try:
                    day = (date.fromisoformat(anchor['event_time_end']) + timedelta(days=delta)).isoformat()
                except OverflowError:
                    return when
                mention = normalized_date(turn['date'])
                if status == 'completed' and mention and day > mention:
                    return when
                when.update(event_time_start=day, event_time_end=day, time_precision='day',
                            time_anchor={'event_id': anchor['event_id']})
        return when
    match = time_metadata(value, turn['date'], infer_past_year=status == 'completed',
                          infer_planned_year=status == 'planned')['event_time']
    if match:
        mention = normalized_date(turn['date'])
        if status == 'completed' and mention and match['event_start'] > mention:
            return when
        explicit = bool(re.search(r'\b\d{4}\b', value))
        when.update(event_time_start=match['event_start'], event_time_end=match['event_end'],
                    time_precision=match['precision'],
                    time_anchor={'basis': 'explicit' if explicit else 'mention_time',
                                 'date': None if explicit else mention})
    return when


def predicate_status(head, sent, closure, structural=False):
    children = list(head.children)
    own_negative = any(t.dep_ == 'neg' or lemma(t) == 'never' for t in children)
    governing_negation = (head.dep_ == 'conj' and not any(t.dep_ in SUBJECT or t.dep_.startswith('aux')
                            or t.dep_ == 'cc' and lemma(t) in {'but', 'yet'} for t in children)
                          and any(t.dep_ == 'neg' for t in head.head.children)
                          and not any(lemma(t) in {'but', 'yet'} for t in head.head.children if t.dep_ == 'cc'))
    polarity = 'negated' if own_negative or governing_negation else 'affirmed'
    if closure and is_conditional(sent.root):
        return polarity, 'conditional'
    if closure and (QUOTED.search(sent.text) or lemma(head) in REPORT and any(t.dep_ in {'ccomp', 'xcomp'} for t in children)):
        return polarity, 'quoted'
    if sent.text.rstrip().endswith('?'):
        return 'unknown', 'uncertain'
    if polarity == 'negated':
        return polarity, 'negated'
    auxiliary_scope = children
    if head.dep_ == 'conj' and not any(t.dep_ in SUBJECT or t.dep_.startswith('aux') for t in children):
        if not any(t.dep_ == 'cc' and lemma(t) in {'but', 'yet'} for t in head.head.children):
            auxiliary_scope = children + list(head.head.children)
    future = any(t.dep_ in {'aux', 'auxpass'} and lemma(t) in {'will', 'shall'} for t in auxiliary_scope)
    if lemma(head) in PLAN or future or (lemma(head) == 'go' and any(t.dep_ == 'xcomp' for t in children)):
        return polarity, 'planned'
    if any(t.tag_ == 'MD' or lemma(t) in {'maybe', 'probably', 'perhaps'} for t in auxiliary_scope):
        return polarity, 'uncertain'
    if lemma(head) in CANCEL:
        return polarity, 'cancelled'
    if head.tag_ in {'VBD', 'VBN'} and (structural or lemma(head) not in STATE):
        return polarity, 'completed'
    return polarity, 'asserted'


def bounded_noun_candidates(records, head_key=None):
    return {key: row for row in records if row['status'] in {'asserted', 'completed'}
            for key in row['object_keys'] if key and key not in PRONOUNS
            and (head_key is None or row['object_head'] == head_key)}


def extract(doc, turn, lookup, count, scope, closure=True, temporal=True, structural=False, complete=False):
    speaker = turn['role']
    output = []
    for sent in doc.sents:
        if not sent.text.strip():
            continue
        heads = predicate_heads(sent, complete)
        protected = closure and (is_conditional(sent.root) or bool(QUOTED.search(sent.text)))
        if protected:
            heads = [sent.root] if heads else []
        assigned = time_expressions(sent, heads) if temporal else {}
        sent_rows = []
        for head in heads or [None]:
            polarity, status = predicate_status(head, sent, closure, structural) if head is not None else ('unknown', 'uncertain')
            sub = subject(head) if head is not None else None
            actor = speaker if sub is not None and lemma(sub) == 'i' else (
                noun_span(sub).text.lower() if sub is not None else None)
            if head is not None and actor is None and head.dep_ == 'ROOT' and head.tag_ == 'VB':
                status = 'uncertain'
            action = lemma(head) if head is not None else ''
            objects_ = objects(head, structural) if head is not None else []
            historical_state = head is not None and action == 'use' and bool(re.match(
                r'used\s+to\b', doc.text[head.idx:sent.end_char], re.I))
            # A planned or habitual action inherits the subject of its governing verb.
            if head is not None and (status == 'planned' or historical_state):
                comp = next((t for t in head.children if t.dep_ == 'xcomp' and t.pos_ == 'VERB'), None)
                if comp is not None:
                    if historical_state:
                        status = 'asserted'
                    action = lemma(comp)
                    objects_ = objects(comp, structural)
                    if temporal:
                        assigned[head.i] = list(dict.fromkeys(assigned.get(head.i, []) + time_expressions(sent, [comp]).get(comp.i, [])))
            flat = [t for group in objects_ for t in group]
            relative_reference = described_reference(head, flat, sent) if closure else None
            identified_object = reference_object(head, flat, actor, turn, sent, polarity, status) if closure else None
            if not flat and sub is not None and lemma(sub) != 'i' and not complete:
                flat = [sub]
                actor = speaker if any(lemma(t) in {'my', 'our'} for t in sub.children) else actor
            prior = [r for r in output + sent_rows if r['primary_source']['turn_id'] == turn['id']]
            possible = bounded_noun_candidates(prior[-2:])
            support = []
            antecedent_id = None
            spans = [noun_span(t) for t in flat]
            keys = [entity_key(s) for s in spans]
            unresolved = [k for k, v in [('subject', actor), ('predicate', action)] if not v]
            object_head = lemma(flat[0]) if flat else None
            if len(keys) == 1 and keys[0] in PRONOUNS and closure:
                if not possible:
                    possible = bounded_noun_candidates(lookup)
                if len(possible) == 1:
                    key, row = next(iter(possible.items()))
                    ref = row['primary_source']
                    if count(row['source_text']) <= 256:
                        keys, object_head = [key], row['object_head']
                        support = [ref]
                        antecedent_id = row['event_id']
                        if not complete and (actor is None or actor in PRONOUNS):
                            actor = row['subject']
                if not support:
                    unresolved.append('object')
                    keys = []
            if head is not None:
                subtree = set(head.subtree)
                for other in heads:
                    if other != head and other in subtree:
                        subtree.difference_update(other.subtree)
                # Full spans stay available for the Reader. Restrict attributes to this clause.
                start = min((t.idx for t in subtree), default=sent.start_char)
                end = max((t.idx + len(t) for t in subtree), default=sent.end_char)
                clause = doc.text[start:end]
                # A non-projective span can enclose another predicate; use only owned tokens.
                attribute_text = ' '.join(t.text_with_ws.strip() for t in sorted(subtree, key=lambda t: t.i))
            else:
                start, end, clause, attribute_text = sent.start_char, sent.end_char, sent.text, sent.text
            amounts = [m.group() for m in MONEY.finditer(clause) if re.sub(r'\s+', '', m.group()) in re.sub(r'\s+', '', attribute_text)]
            quantities = [m.group() for m in QUANTITY.finditer(clause)] if len(heads) <= 1 else []
            ref = source_ref(turn, start, end)
            groups = list(zip(keys, [s.text for s in spans]))
            if support and groups:
                groups = [(keys[0], keys[0])]
            distributive = not structural and closure and len(groups) > 1 and action in DISTRIBUTIVE and not (amounts or quantities)
            split = [[pair] for pair in groups] if distributive else [groups]
            for index, group in enumerate(split):
                identity = '\x1f'.join(map(str, (scope, turn['id'], sent.start_char, head.i if head is not None else -1, index)))
                when = resolve_time(assigned.get(head.i, []) if head is not None and temporal else [], turn, status, prior)
                missing = unresolved + (['event_time'] if when['time_expression'] and not when['event_time_start'] else [])
                description = ' and '.join(label for _, label in group)
                if head is None or protected or 'object' in missing:
                    index_text = sent.text
                else:
                    fields = [actor or '', status if status in {'planned', 'cancelled', 'negated', 'uncertain', 'quoted'} else '',
                              action, description, *amounts, *quantities, when['time_expression'] or '', when['event_time_start'] or '']
                    signature = ' '.join(field for field in fields if field)
                    index_text = '\n'.join(dict.fromkeys([signature, sent.text if len(heads) == 1 else clause.strip(' ,;')]))
                if support:
                    linked = next(r for r in prior + lookup if r['event_id'] == antecedent_id)
                    index_text += '\n' + linked['source_text']
                if structural and closure and not protected and not support and not missing:
                    coordinated = [token for linked in objects_ if len(linked) > 1 for token in linked]
                    aliases = list(dict.fromkeys(
                        f"{action} · {noun_span(token).text}\n{index_text}" for token in coordinated
                        if lemma(token) not in PRONOUNS))[:4]
                else:
                    aliases = []
                sent_rows.append(dict(event_id=sha256(identity.encode()).hexdigest()[:24], session_id=turn['session'],
                    speaker_id=speaker, subject=actor, predicate=action, object=description,
                    object_keys=[key for key, _ in group], object_head=(lemma(flat[index]) if distributive else object_head),
                    status=status, polarity=polarity, amounts=amounts, quantities=quantities,
                    quantity_scope=f"{turn['id']}:{start}:{end}", attribute=None if structural else STATE.get(action),
                    historical_state=historical_state,
                    primary_source=ref, support_sources=support, source_text=sent.text, index_text=index_text,
                    **({"index_aliases": aliases} if structural else {}),
                    relative_reference=relative_reference, identified_object=identified_object,
                    reference_event_id=antecedent_id, unresolved_fields=sorted(set(missing)),
                    extraction_rule='sentence_fallback' if head is None or protected else 'dependency', **when))
        output.extend(sent_rows)
    return output


DASH_BOUNDARY = re.compile(r'\s+-\s+|\s*[—–]\s*')


def recover_dash_dates(doc, turn, parser):
    """Recover dates in independently asserted clauses before a dash."""
    for sentence in doc.sents:
        parts = DASH_BOUNDARY.split(sentence.text, maxsplit=1)
        if len(parts) != 2 or not CALENDAR.search(parts[0]):
            continue
        prefix = parts[0].strip()
        clause = list(parser(prefix).sents)
        if len(clause) != 1 or QUOTED.search(prefix):
            continue
        heads = predicate_heads(clause[0])
        if len(heads) != 1 or subject(heads[0]) is None:
            continue
        head = heads[0]
        _, status = predicate_status(head, clause[0], closure=True)
        if status not in {'completed', 'planned'}:
            continue
        expressions = time_expressions(clause[0], heads)[head.i]
        when = resolve_time(expressions, turn, status, [])
        if when['event_time_start'] and when['time_anchor']['basis'] == 'mention_time':
            yield when
