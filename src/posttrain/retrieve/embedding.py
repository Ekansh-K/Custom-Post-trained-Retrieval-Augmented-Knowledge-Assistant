"""Pinned BGE encoding matching the upgraded retriever's CLS and FP16 recipe."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import re

import numpy as np


@dataclass(frozen=True)
class EmbeddingRecipe:
    model_id: str
    revision: str
    crop_model_id: str
    crop_revision: str
    passage_tokens: int = 256
    document_max_length: int = 256
    query_max_length: int = 128
    query_prefix: str = "Represent this sentence for searching relevant passages: "
    pooling: str = "cls"
    normalize: bool = True
    output_dtype: str = "float16"
    inference_dtype: str = "float16"

    def __post_init__(self):
        if not all(re.fullmatch(r"[0-9a-f]{40}", r) for r in (self.revision, self.crop_revision)):
            raise ValueError("Pin both model revisions to full commit hashes")
        if self.pooling != "cls" or not self.normalize or self.output_dtype != "float16":
            raise ValueError("This migration supports normalized CLS embeddings exported through FP16")
        if self.inference_dtype not in ("float16", "float32"):
            raise ValueError("Unsupported inference dtype")
        if min(self.passage_tokens, self.document_max_length, self.query_max_length) < 1:
            raise ValueError("Token limits must be positive")

    @classmethod
    def from_config(cls, config: dict):
        return cls(**{k: v for k, v in config.items() if k not in ("device", "batch_size")})

    def to_dict(self) -> dict:
        return asdict(self)


class BgeEncoder:
    def __init__(self, recipe: EmbeddingRecipe, *, device="cuda:0", batch_size=64):
        import torch
        from transformers import AutoModel, AutoTokenizer

        if batch_size < 1:
            raise ValueError("Batch size must be positive")
        if device.startswith("cpu") and recipe.inference_dtype == "float16":
            raise ValueError("Choose inference_dtype=float32 for CPU and build a separate index")
        self.recipe, self.device, self.batch_size = recipe, device, batch_size
        self.tok = AutoTokenizer.from_pretrained(recipe.model_id, revision=recipe.revision,
                                                trust_remote_code=False)
        self.model, loading = AutoModel.from_pretrained(recipe.model_id, revision=recipe.revision,
                                               dtype=getattr(torch, recipe.inference_dtype),
                                               trust_remote_code=False, output_loading_info=True)
        if any(loading.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")):
            raise RuntimeError(f"Incomplete embedding model: {loading}")
        self.model.to(device).requires_grad_(False).eval()
        self.dimension = self.model.config.hidden_size

    def encode(self, texts: list[str], *, queries=False) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        if queries:
            texts = [self.recipe.query_prefix + t for t in texts]
        limit = self.recipe.query_max_length if queries else self.recipe.document_max_length
        chunks = []
        with torch.inference_mode():
            for start in range(0, len(texts), self.batch_size):
                batch = self.tok(texts[start:start + self.batch_size], padding=True,
                                 truncation=True, max_length=limit, return_tensors="pt")
                out = self.model(**{k: v.to(self.device) for k, v in batch.items()})
                vectors = F.normalize(out.last_hidden_state[:, 0].float(), p=2, dim=-1).half()
                if not torch.isfinite(vectors).all() or (vectors.float().norm(dim=-1) == 0).any():
                    raise FloatingPointError("Invalid BGE embeddings")
                chunks.append(vectors.float().cpu().numpy())
        return np.concatenate(chunks)

    def documents(self, docs: list[dict]) -> np.ndarray:
        return self.encode([f"{d['title']}\n{d['text']}" for d in docs])

    def query(self, text: str) -> np.ndarray:
        return self.encode([text], queries=True)[0]
