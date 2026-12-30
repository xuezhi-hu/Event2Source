"""Qwen3 pointwise reranking by the final-token yes/no probability."""

from itertools import islice

# Prompt format from the official Qwen3-Reranker model card.
INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"
PREFIX = (
    '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query '
    'and the Instruct provided. Note that the answer can only be "yes" or "no".'
    '<|im_end|>\n<|im_start|>user\n'
)
SUFFIX = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'


class QwenReranker:
    def __init__(self, model, device, *, batch_size=8, max_length=8192):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if batch_size < 1:
            raise ValueError("Reranker batch size must be at least one.")
        self.torch = torch
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model, padding_side="left", trust_remote_code=False)
        dtype = torch.bfloat16 if device.startswith("cuda") and torch.cuda.is_bf16_supported() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            model, dtype=dtype, trust_remote_code=False
        ).to(device).eval()
        self.device = device
        self.prefix = self.tokenizer.encode(PREFIX, add_special_tokens=False)
        self.suffix = self.tokenizer.encode(SUFFIX, add_special_tokens=False)
        self.input_limit = max_length - len(self.prefix) - len(self.suffix)
        if self.input_limit < 1:
            raise ValueError("Reranker input limit is smaller than the prompt wrapper.")
        self.labels = self.tokenizer.convert_tokens_to_ids(["no", "yes"])
        if len(set(self.labels)) != 2 or self.tokenizer.unk_token_id in self.labels:
            raise ValueError("The reranker tokenizer must have distinct yes and no tokens.")

    def score(self, question, documents):
        scores = []
        items = iter(documents)
        while batch := list(islice(items, self.batch_size)):
            text = [f"<Instruct>: {INSTRUCTION}\n<Query>: {question}\n<Document>: {doc}" for doc in batch]
            tokens = self.tokenizer(
                text, add_special_tokens=False, truncation=True, max_length=self.input_limit,
            )["input_ids"]
            inputs = self.tokenizer.pad(
                {"input_ids": [self.prefix + ids + self.suffix for ids in tokens]},
                return_tensors="pt", padding=True,
            ).to(self.device)
            with self.torch.inference_mode():
                logits = self.model(**inputs, logits_to_keep=1).logits[:, -1, self.labels]
                scores.extend(logits.float().softmax(dim=-1)[:, 1].cpu().tolist())
        return scores
