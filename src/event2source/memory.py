"""Construct context-complete event entries with original source offsets."""

from collections import defaultdict, deque

from .context import contextualize
from .events import extract
from .history import fragments
from .references import ReferenceIndex


class MemoryBuilder:
    def __init__(self, tokenizer, encoder):
        import spacy

        self.tokenizer = tokenizer
        self.encoder = encoder
        self.parser = spacy.load('en_core_web_sm', exclude=['ner'])
        if self.parser.meta['version'] != '3.8.0' or 'parser' not in self.parser.pipe_names:
            raise ValueError('Install the dependency parser pinned in requirements.txt.')
        self.parsed = {}

    def parse(self, turns):
        missing = dict.fromkeys(turn['text'] for turn in turns if turn['text'].strip()
                                and turn['text'] not in self.parsed)
        for text, doc in zip(missing, self.parser.pipe(missing, batch_size=64)):
            self.parsed[text] = doc

    def construct(self, scope, turns, profile, include_assistant=False):
        selected = [turn for turn in turns if profile == 'locomo' or turn['role'] == 'user'
                    or (include_assistant and turn['role'] == 'assistant')]
        # Cap parser input on sentence boundaries when possible. Convert offsets back to the parent turn.
        pieces = [(turn, start, end) for turn in selected
                  for start, end in fragments(turn['text'], self.tokenizer, 512)]
        self.parse([dict(turn, text=turn['text'][start:end]) for turn, start, end in pieces])
        rows, entries = [], []
        references = ReferenceIndex()
        recent = defaultdict(lambda: deque(maxlen=4))
        dialogue = defaultdict(lambda: deque(maxlen=2))
        speakers = {turn['role'] for turn in selected}
        turn_text = {turn['id']: turn['text'] for turn in selected}
        for turn, start, end in pieces:
            text = turn['text'][start:end]
            if not text.strip():
                continue
            history_key = (turn['session'], turn['role'])
            context = [record for batch in recent[history_key] for record in batch]
            batch = extract(self.parsed[text], dict(turn, text=text), context, self.tokenizer.count,
                            f'{scope}:{start}', closure=True, temporal=True,
                            structural=True, complete=True)
            previous = dialogue[turn['session']]
            prior_turns = [t for t in previous if t['id'] != turn['id']]
            batch = contextualize(batch, turn, prior_turns, self.tokenizer.count)
            if not start:
                previous.append(turn)
            shifted = {id(old["primary_source"]) for old in context}
            for row in batch:
                for ref in [row['primary_source'], *row['support_sources']]:
                    if start:
                        # extract returns shared source dicts for dependencies within the current fragment.
                        marker = id(ref)
                        if marker not in shifted and ref['turn_id'] == turn['id']:
                            ref['start'] += start
                            ref['end'] += start
                            shifted.add(marker)
                row['quantity_scope'] = ':'.join(str(row['primary_source'][key]) for key in ('turn_id', 'start', 'end'))
                if profile == 'locomo':
                    references.attach_referenced_source(row, speakers, turn_text, self.tokenizer.count)
                    references.add(row)
                rows.append(row)
                parts = self.encoder.split_text(row['index_text'])
                entries.extend(dict(id=f"{row['event_id']}:{i}", event_id=row['event_id'], text=part)
                               for i, part in enumerate(parts) if part.strip())
            recent[history_key].append(batch)
        sources = {turn['id']: turn for turn in turns}
        for row in rows:
            for ref in [row['primary_source'], *row['support_sources']]:
                src = sources[ref['turn_id']]
                if src['session'] != ref['session_id'] or not 0 <= ref['start'] < ref['end'] <= len(src['text']):
                    raise ValueError(f"Invalid source reference in {row['event_id']}")
        return rows, entries
