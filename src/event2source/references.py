"""Index prior explicit object mentions for LoCoMo source links."""

from collections import defaultdict


class ReferenceIndex:
    def __init__(self):
        self.events = {}
        self.reference_objects = defaultdict(list)

    def attach_referenced_source(self, row, speakers, turn_text, count):
        """Add one underlying turn when exactly one prior object fits the referring clause."""
        reference = row.get('relative_reference')
        other_speakers = speakers - {row['speaker_id']}
        if not reference or row['support_sources'] or len(other_speakers) != 1:
            return
        other = next(iter(other_speakers))
        # The assistant archive is retained for provenance in user-only runs, but never supplies an anchor.
        if row['speaker_id'] in {'user', 'assistant'} or other in {'user', 'assistant'}:
            return
        eligible = {}
        for event_id in self.reference_objects[(other, reference['predicate'])]:
            prior = self.events[event_id]
            obj = prior['identified_object']
            if obj['quoted'] or obj['object_head'] == reference['object_head']:
                key = prior['primary_source']['turn_id']
                eligible[key] = prior
        if len(eligible) != 1:
            return
        prior = next(iter(eligible.values()))
        if count(turn_text[prior['primary_source']['turn_id']]) > 256:
            return
        row['support_sources'].append(prior['primary_source'])
        row['reference_event_id'] = prior['event_id']

    def add(self, row):
        event_id = row['event_id']
        self.events[event_id] = row
        if row.get('identified_object'):
            self.reference_objects[(row['speaker_id'], row['predicate'])].append(event_id)
