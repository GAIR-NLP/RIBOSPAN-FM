# RIBOSPAN Benchmarks

```text
ribospan_benchmarks/
  setup.sh
  envs/benchmark.yml
  model_src/
  model_weights/
  benchmark_projects/
    Long_Context_Representation_Benchmark/
    RNA_Type_Representation_Benchmark/
    mRNABench_Linear_Probe_Benchmark/
    RNAGym_Fitness_Benchmark/
    LIMBER_Secondary_Structure_Benchmark/
    StructRFM_Secondary_Structure_Benchmark/
```

## Setup

```bash
./setup.sh
```

`--weights-only` skips the conda env; `--env NAME` sets the env name (default `benchmark`). Public checkpoints land in `model_weights/`; place RIBOSPAN under `model_weights/RIBOSPAN-*/`.

`setup.sh` fetches third-party weights from their official release URLs; their use remains subject to the original providers' licenses and terms.

Do not install packages by hand (`pip`, `conda install`, or `conda env create -f envs/benchmark.yml`) unless you know exactly what you are doing: `mamba-ssm`, `flash-attn`, `grouped_gemm`, and `megablocks` need the flags in `setup.sh`.

## Projects

Reproduce from the project README after `./setup.sh`:

- [Long-Context Representation Benchmark](benchmark_projects/Long_Context_Representation_Benchmark/README.md) — cosine geometry, diffusion, masked-nucleotide accuracy, and attention on complete mRNAs
- [RNA Type Representation Benchmark](benchmark_projects/RNA_Type_Representation_Benchmark/README.md) — frozen 10-NN / t-SNE on biotypes and Rfam families
- [mRNABench Linear Probe Benchmark](benchmark_projects/mRNABench_Linear_Probe_Benchmark/README.md) — frozen last-layer mean-pool probes on HL, MRL, eCLIP, GO, VEP, and TE
- [RNAGym Fitness Benchmark](benchmark_projects/RNAGym_Fitness_Benchmark/README.md) — frozen zero-shot scores on RNAGym DMS assays
- [LIMBER Secondary Structure Benchmark](benchmark_projects/LIMBER_Secondary_Structure_Benchmark/README.md) — RiNALMo gradual-unfreeze fine-tuning on bpRNA TS0, Rivas TestSetB, and ArchiveII
- [StructRFM Secondary Structure Benchmark](benchmark_projects/StructRFM_Secondary_Structure_Benchmark/README.md) — frozen encoder plus MixedFold / Zuker head on bpRNA and RNAStrAlign
