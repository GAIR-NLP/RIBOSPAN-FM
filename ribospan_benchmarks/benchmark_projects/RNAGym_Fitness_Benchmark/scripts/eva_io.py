# Copyright (c) 2026 RIBOSPAN Team Authors.
# SPDX-License-Identifier: Apache-2.0

"""EVA causal LM for RNAGym sequence log-likelihood scoring.

EVA is autoregressive, so it is scored the way RNAGym scores Evo 2: the mean
next-token log-probability of each full variant sequence, with no wild-type
subtraction. The input is ``<bos>5{sequence}3<eos>`` and the mean runs over the
nucleotide targets only.
"""

from __future__ import annotations

import gc
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from scripts.backends import normalize_sequence
from scripts.mutations import apply_mutations, parse_mutant

# <bos>, 5, 3, <eos> around the nucleotides.
_BOUNDARY_TOKENS = 4
_TOKEN_BUDGET = 65536
_MAX_BATCH = 64


def _eva_src() -> Path:
    return Path(__file__).resolve().parents[3] / "model_src" / "EVA"


def _is_oom(exc: BaseException) -> bool:
    text = str(exc).lower()
    return isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in text


@dataclass
class LoadedEVA:
    spec: Any
    model: Any
    tokenizer: Any
    device: torch.device
    dtype: torch.dtype
    effective_max_length: int

    def close(self) -> None:
        del self.model
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


class EVAScorer:
    """Mean nucleotide log-probability of each variant sequence."""

    strategy = "autoregressive-mean-ll"

    def __init__(self, loaded: LoadedEVA):
        self.loaded = loaded
        self.kind = "eva"
        self.max_nucleotides = int(loaded.effective_max_length)
        tokenizer = loaded.tokenizer
        self.bos_id = int(tokenizer.token_to_id("<bos>"))
        self.five_id = int(tokenizer.token_to_id("5"))
        self.three_id = int(tokenizer.token_to_id("3"))
        self.eos_id = int(tokenizer.token_to_id("<eos>"))
        self.base_ids = np.full(256, -1, dtype=np.int64)
        for base in "AUGC":
            self.base_ids[ord(base)] = int(tokenizer.token_to_id(base))
        expected = [
            self.bos_id,
            self.five_id,
            *(int(self.base_ids[ord(base)]) for base in "AUGC"),
            self.three_id,
            self.eos_id,
        ]
        if tokenizer.encode("<bos>5AUGC3<eos>") != expected:
            raise RuntimeError("unexpected EVA tokenization of <bos>5AUGC3<eos>")

    def encode(self, sequences: list[str]) -> torch.Tensor:
        """Token ids of ``<bos>5{sequence}3<eos>`` for equal-length sequences."""

        width = len(sequences[0])
        if any(len(sequence) != width for sequence in sequences):
            raise ValueError("EVA scoring needs equal-length sequences")
        raw = np.frombuffer("".join(sequences).encode("ascii"), dtype=np.uint8)
        bases = self.base_ids[raw.reshape(len(sequences), width)]
        if (bases < 0).any():
            raise ValueError("sequence contains a base outside A/C/G/U")
        tokens = np.empty((len(sequences), width + _BOUNDARY_TOKENS), dtype=np.int64)
        tokens[:, 0] = self.bos_id
        tokens[:, 1] = self.five_id
        tokens[:, 2:-2] = bases
        tokens[:, -2] = self.three_id
        tokens[:, -1] = self.eos_id
        return torch.from_numpy(tokens)

    def mean_log_likelihood(self, tokens: torch.Tensor) -> torch.Tensor:
        position_ids = (
            torch.arange(tokens.shape[1], device=tokens.device)
            .unsqueeze(0)
            .expand(tokens.shape[0], -1)
        )
        with torch.inference_mode():
            logits = self.loaded.model(
                input_ids=tokens,
                position_ids=position_ids,
                sequence_ids=torch.zeros_like(tokens),
                use_cache=False,
                return_dict=True,
            ).logits
        if not torch.isfinite(logits).all():
            raise FloatingPointError("non-finite EVA logits")
        log_probs = torch.log_softmax(logits[:, :-1, :], dim=-1)
        targets = tokens[:, 1:]
        gathered = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        keep = torch.ones_like(targets, dtype=torch.bool)
        for token_id in (self.five_id, self.three_id, self.eos_id):
            keep &= targets.ne(token_id)
        counts = keep.sum(dim=1)
        scores = gathered.masked_fill(~keep, 0).sum(dim=1) / counts.to(gathered.dtype)
        return scores.detach().float().cpu()

    def score_variants(self, wt_sequence: str, mutants: list[str]) -> np.ndarray:
        wt = normalize_sequence(wt_sequence)
        if len(wt) > self.max_nucleotides:
            raise ValueError(
                f"length {len(wt)} exceeds max_nucleotides {self.max_nucleotides}"
            )
        scores = np.full(len(mutants), np.nan, dtype=np.float64)
        rows: list[int] = []
        sequences: list[str] = []
        for row_index, raw in enumerate(mutants):
            parsed = parse_mutant(raw)
            if parsed is None:
                continue
            rows.append(row_index)
            sequences.append(apply_mutations(wt, parsed).replace("T", "U"))
        if not sequences:
            return scores
        tokens = self.encode(sequences)
        values = np.empty(len(sequences), dtype=np.float64)
        step = max(1, min(_MAX_BATCH, _TOKEN_BUDGET // tokens.shape[1]))
        cursor = 0
        while cursor < len(tokens):
            stop = min(len(tokens), cursor + step)
            try:
                batch = tokens[cursor:stop].to(self.loaded.device)
                values[cursor:stop] = self.mean_log_likelihood(batch).numpy()
            except Exception as exc:
                if not _is_oom(exc) or step == 1:
                    raise
                torch.cuda.empty_cache()
                step = max(1, step // 2)
                continue
            cursor = stop
        scores[np.asarray(rows, dtype=np.int64)] = values
        return scores


def load_eva(
    spec: Any,
    *,
    device: torch.device,
    dtype: torch.dtype,
    requested_max_length: int | None = None,
) -> LoadedEVA:
    if device.type != "cuda":
        raise ValueError("EVA needs a CUDA device for its MegaBlocks layers")
    src = _eva_src()
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from eva.causal_lm import EvaForCausalLM
    from eva.config import EvaConfig
    from eva.lineage_tokenizer import LineageRNATokenizer

    weights = Path(spec.path)
    config_path = weights / "config.json"
    weight_path = weights / "model_weights.pt"
    if not config_path.is_file() or not weight_path.is_file() or not (weights / "tokenizer.json").is_file():
        raise FileNotFoundError(f"EVA checkpoint is incomplete under {weights}")
    tokenizer = LineageRNATokenizer.from_pretrained(str(weights))
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    config = EvaConfig(tokenizer=tokenizer, **payload)
    config.moe_world_size = 1
    state = torch.load(weight_path, map_location="cpu", weights_only=False)
    config.vocab_size = state["model.embed_tokens.weight"].shape[0]
    capacity = int(config.max_position_embeddings) - _BOUNDARY_TOKENS
    requested = int(requested_max_length if requested_max_length is not None else spec.trained_context_window)
    model = EvaForCausalLM(config)
    model.load_state_dict(state)
    model.to(device=device, dtype=dtype)
    model.eval()
    return LoadedEVA(
        spec=spec,
        model=model,
        tokenizer=tokenizer,
        device=device,
        dtype=dtype,
        effective_max_length=min(requested, capacity),
    )
