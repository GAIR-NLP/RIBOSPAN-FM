# LIMBER Secondary Structure Benchmark

RiNALMo gradual-unfreeze fine-tuning on bpRNA TS0, Rivas TestSetB, and
ArchiveII leave-one-family-out. Sequences longer than 512 nt are dropped.

Environment and checkpoints: [`../../README.md`](../../README.md).

```bash
conda activate benchmark
python run_limber.py --device cuda:0
```

To reproduce these numbers, use the frozen splits under `data/`. Please cite
Wang et al. 2026, https://doi.org/10.64898/2026.10.28.762670. `best.pt` is the
highest validation flexible F1; test numbers are written once to `result.json`.
A finished `result.json` is skipped. `summarize` collects them into
`outputs/limber_ss/summary.tsv`: mean and median F1 on TS0 and TestSetB, and,
as LIMBER reports ArchiveII, the mean F1 pooled over the test sequences of all
nine held-out families. `summary_archiveII_by_family.tsv` lists each family.
`secondary_structure_flexible_f1.pdf` shows the per-sequence F1 of the models
under `figure.models` in `configs/experiment.yaml`: a violin per test set with
the median as a line and as the number above, the mean as a dot, and a box per
ArchiveII family.

`pseudoknot` scores crossing base pairs alone on the ArchiveII families under
`pseudoknot.families`, whose reference structures carry pseudoknots. A pair
(i, j) is crossing when another pair (k, l) has i < k < j < l or k < i < l < j.
Each family's `best.pt` is decoded again at its saved threshold, and a
predicted crossing pair counts only when the reference holds the same pair
and it crosses there too, as in IPknot (Sato and Kato 2022,
https://doi.org/10.1093/bib/bbab395). The counts go to `pseudoknot.json`
beside `result.json`; a finished one is skipped. `summarize` lists them in
`summary_pseudoknot.tsv`: the crossing-pair precision, recall, and F1 per
model and family, with no pooled row.

`run_limber.py`:

| Option | Meaning |
|---|---|
| `STAGE` | `check`, `train`, `pseudoknot`, `summarize`, or `all` |
| `--model NAME` | One registry model. Default: all. |
| `--task NAME` | `bprna_ts0`, `rivas_testsetb`, or `archiveII_lfo` |
| `--family NAME` | One ArchiveII family. Default: all nine. |
| `--device DEVICE` | Torch device |
| `--max-train N` | Cap the training split. `0` uses all of it. |
| `--no-skip-existing` | Rerun even when `result.json` or `pseudoknot.json` exists |

Experiment settings: `configs/experiment.yaml`. Model list: `configs/models.yaml`.
