"""Local encoders for the paper's index and token budgets."""

import os

import numpy as np


class EvidenceTokenizer:
    def __init__(self, path):
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=False)

    def count(self, text):
        return len(self.tokenizer.encode(text, add_special_tokens=False))


class MiniLM:
    def __init__(self, path, device='cpu'):
        from sentence_transformers import SentenceTransformer
        import torch

        if device == 'cpu':
            torch.set_num_threads(min(int(os.environ.get('EVENT2SOURCE_CPU_THREADS', '4')), torch.get_num_threads()))
        self.model = SentenceTransformer(path, device=device, trust_remote_code=False)
        self.limit = self.model.max_seq_length
        if self.limit != 256:
            raise ValueError(f'Expected the paper encoder limit of 256 tokens, got {self.limit}.')

    def embed(self, texts):
        return self.model.encode(texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False)

    def embed_query(self, question):
        vectors = self.embed(self.split_text(question))
        return np.mean(vectors, axis=0, dtype=np.float32)

    def split_text(self, text):
        """Return ordered, non-overlapping text pieces that fit the actual tokenizer."""
        if len(self.model.tokenizer.encode(text, verbose=False)) <= self.limit:
            return [text]
        offsets = self.model.tokenizer(text, add_special_tokens=False, truncation=False,
                                 return_offsets_mapping=True)["offset_mapping"]
        capacity = self.limit - self.model.tokenizer.num_special_tokens_to_add()
        if capacity < 1 or not offsets:
            raise ValueError("Cannot split embedding input safely")
        result, cursor, i = [], 0, 0
        while i < len(offsets):
            end_index = min(i + capacity, len(offsets))
            end = len(text) if end_index == len(offsets) else offsets[end_index][0]
            while end_index > i and len(self.model.tokenizer.encode(text[cursor:end], verbose=False)) > self.limit:
                end_index -= 1
                end = offsets[end_index][0]
            if end_index <= i or end <= cursor:
                raise ValueError("Could not split input under MiniLM limit")
            result.append(text[cursor:end])
            cursor, i = end, end_index
        if cursor != len(text) or "".join(result) != text:
            raise ValueError("Embedding split did not preserve source text")
        return result
