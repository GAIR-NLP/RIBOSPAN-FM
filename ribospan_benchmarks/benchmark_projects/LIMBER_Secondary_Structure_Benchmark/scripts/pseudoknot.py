# Copyright (c) 2026 RIBOSPAN Team Authors.
# SPDX-License-Identifier: Apache-2.0

"""Crossing base-pair scores of finished ArchiveII runs, decoded again from ``best.pt``.

``result.json`` keeps per-sequence F1 but not the predicted pairs, so each held-out
family is decoded once more with its saved weights and threshold. A predicted
crossing pair counts only when the reference holds the same pair and it crosses
there too, as in IPknot (Sato and Kato 2022, https://doi.org/10.1093/bib/bbab395).
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import torch

from scripts.backbones import load_backbone
from scripts.config import model_rows, output_dir, task_spec
from scripts.data import load_ss_dir
from scripts.decoder import prob_mat_to_sec_struct
from scripts.head import SecStructPredictionHead
from scripts.metrics import crossing_counts, crossing_pairs, ss_f1

ARCHIVE_TASK = "archiveII_lfo"


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


@torch.no_grad()
def _score_family(backbone, head, items: list[dict], device: torch.device, threshold: float) -> dict:
    names, f1, tp, fp, fn = [], [], [], [], []
    num_pk = ref_crossing = pred_crossing = 0
    for item in items:
        states = backbone.hidden(item["seq"], device)
        probabilities = torch.sigmoid(head(states)[0]).float().cpu().numpy()
        pairing = prob_mat_to_sec_struct(probabilities, item["seq"], threshold=threshold)
        hits, false_hits, misses = crossing_counts(item["pair"], pairing)
        reference = len(crossing_pairs(item["pair"]))
        num_pk += reference > 0
        ref_crossing += reference
        pred_crossing += hits + false_hits
        names.append(item["id"])
        f1.append(ss_f1(item["pair"], pairing))
        tp.append(hits)
        fp.append(false_hits)
        fn.append(misses)
    precision = _ratio(sum(tp), sum(tp) + sum(fp))
    recall = _ratio(sum(tp), sum(tp) + sum(fn))
    return {
        "num_test": len(items),
        "num_pk": num_pk,
        "ref_crossing_pairs": ref_crossing,
        "pred_crossing_pairs": pred_crossing,
        "Fcb_precision": precision,
        "Fcb_recall": recall,
        "Fcb_F1": _ratio(2 * precision * recall, precision + recall),
        "mean_F1": statistics.mean(f1) if f1 else 0.0,
        "per_seq_ids": names,
        "per_seq_tp": tp,
        "per_seq_fp": fp,
        "per_seq_fn": fn,
    }


def score_pseudoknots(
    config: dict,
    root: Path,
    *,
    model_name: str,
    families: tuple[str, ...],
    device: torch.device,
    skip_existing: bool,
) -> list[Path]:
    """Write ``pseudoknot.json`` beside each family's ``result.json``; return the paths."""

    row = next(item for item in model_rows(config, root) if item["name"] == model_name)
    spec = task_spec(config, root, ARCHIVE_TASK)
    max_len = int(config.get("max_len", 512))
    backbone = None
    head = None
    written = []
    for family in families:
        destination = output_dir(config, root, model_name, ARCHIVE_TASK, family)
        path = destination / "pseudoknot.json"
        if skip_existing and path.is_file():
            print(f"skip existing {path.relative_to(root)}", flush=True)
            continue
        checkpoint_path = destination / "best.pt"
        if not checkpoint_path.is_file():
            print(f"skip {model_name} {family}: no {checkpoint_path.relative_to(root)}", flush=True)
            continue
        if backbone is None:
            backbone = load_backbone(row, device)
            head = SecStructPredictionHead(backbone.hidden_size, num_blocks=2).to(device)
            backbone.module.eval()
            head.eval()
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        backbone.module.load_state_dict(checkpoint["model"])
        head.load_state_dict(checkpoint["head"])
        threshold = float(checkpoint["threshold"])
        del checkpoint
        items, _ = load_ss_dir(Path(spec["root"]) / family / "test", max_len)
        scored = _score_family(backbone, head, items, device, threshold)
        result = {
            "model": model_name,
            "task": ARCHIVE_TASK,
            "family": family,
            "metric": "exact_crossing_pair_F1",
            "threshold": threshold,
            **scored,
        }
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(
            f"PSEUDOKNOT {model_name} {family} Fcb={result['Fcb_F1']:.4f} "
            f"P={result['Fcb_precision']:.4f} R={result['Fcb_recall']:.4f} "
            f"crossing ref/pred={result['ref_crossing_pairs']}/{result['pred_crossing_pairs']} "
            f"mean_F1={result['mean_F1']:.4f}",
            flush=True,
        )
        written.append(path)
    return written
