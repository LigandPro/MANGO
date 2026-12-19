<div align="center">

# MANGO

**M**odular **A**utoregressive **N**ano**G**PT for molecular Generation and **O**ptimization

[![Python 3.11–3.12](https://img.shields.io/badge/python-3.11%E2%80%933.12-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8%E2%80%932.10-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-2ea44f?style=flat-square)](LICENSE)
[![Preprint: ChemRxiv](https://img.shields.io/badge/preprint-ChemRxiv-B31B1B?style=flat-square)](https://doi.org/10.26434/chemrxiv.15013432/v1)
[![Weights: Zenodo](https://img.shields.io/badge/weights-Zenodo-024DAD?style=flat-square)](https://doi.org/10.5281/zenodo.25414407)
[![LigandPro](https://img.shields.io/badge/LigandPro-ligandpro.ru%2Fen-0A66C2?style=flat-square)](https://ligandpro.ru/en)

[Install](#install) · [Quickstart](#train-a-prior-or-sample-from-existing-weights) · [Guides](#cli-commands-and-guides) · [Weights & Data](#model-weights-and-data) · [Citation](#citation)

</div>

---

**MANGO** is a modular transformer framework developed by [LigandPro](https://ligandpro.ru/en) for molecular sequence tokenization, autoregressive prior pretraining, unconditional sampling, REINVENT-style reinforcement learning (RL), and Optuna hyperparameter optimization.

```mermaid
flowchart LR
    A["Molecule-level Splits<br/>(train / val .smi)"] --> B["mango-tokenizer<br/>Representations &amp; BPE/Atomwise"]
    B --> C["mango-pretrain<br/>Modded NanoGPT Prior"]
    C --> D["mango-sample<br/>Prior Inference"]
    C --> E["mango-rl / mango-hpo<br/>REINVENT RL &amp; Optuna"]
    E --> F["mango-sample<br/>Agent Inference"]
```

## CLI commands and guides

All five commands accept `--help`. Example YAML configurations live in [`examples/`](examples/) with paths resolved relative to the repository root.

| Command | Purpose | Documentation |
| --- | --- | --- |
| `mango-tokenizer` | Fit and save molecular tokenizers (atomwise or BPE) | [Molecular tokenizers](docs/tokenization.md) |
| `mango-pretrain` | Pretrain decoder-only transformer priors (local or Slurm, 1 or multi-GPU) | [Prior pretraining](docs/pretraining.md) |
| `mango-sample` | Sample molecules from a pretrained prior or exported RL agent | [Sampling](docs/sampling.md) |
| `mango-rl` | Fine-tune agents with REINVENT RL, replay, scaffold rewards, or curriculum stages | [Reinforcement learning](docs/rl.md) |
| `mango-hpo` | Tune RL and reward hyperparameters with Optuna | [Optuna searches](docs/hpo.md) |

## Install

From the repository root on Linux, install the locked environment with [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync
```

The project selects Python 3.11 (`.python-version`) and supports Python 3.11–3.12.

## Train a prior or sample from existing weights

### 1. Pretrain a small demo prior

Provide one SMILES per line in `data/train.smi` and `data/validation.smi`. Split by molecule **before** generating any randomized SMILES so variants of the same molecule never cross split boundaries. The starter example fits a tokenizer on the training split and trains a small 1-epoch prior with on-the-fly SMILES randomization:

```bash
uv run mango-tokenizer --config examples/tokenizer.yaml
uv run mango-pretrain --config examples/pretrain/basic.yaml
cp artifacts/pretrain/checkpoints/last.ckpt artifacts/prior.ckpt
```

For CPU-only execution, pass `training.accelerator=cpu training.devices=1 training.precision=32-true data.num_workers=0` (see [Prior pretraining](docs/pretraining.md)).

### 2. Sample from a prior or RL agent

Place an existing prior checkpoint at `artifacts/prior.ckpt` and its matching tokenizer directory at `artifacts/tokenizer/`, or pass explicit paths. Sampling works identically for pretrained priors and RL agent checkpoints exported by `mango-rl`:

```bash
uv run mango-sample \
  --checkpoint artifacts/prior.ckpt \
  --tokenizer artifacts/tokenizer \
  --num-mols 100 \
  --batch-size 16 \
  --seed 42 \
  --output outputs/samples.smi
```

Each output line corresponds to one draw. Duplicates are retained and failed representation conversions can produce empty lines. Set `--device cpu` or `--device cuda` to select the target device.

### Supported representations and tokenizations

| Representation | Config key | Tokenization | Notes |
| --- | --- | --- | --- |
| SMILES | `smiles` | `atomwise`, `bpe` | Supports on-the-fly `random_smiles` augmentation |
| SELFIES | `selfies` | `atomwise`, `bpe` | Set `tokenizer.convert_to_representation: true` when fitting from SMILES |
| DeepSMILES | `deepsmiles` | `atomwise`, `bpe` | Set `tokenizer.convert_to_representation: true` when fitting from SMILES |
| SAFE | `safe` | `atomwise`, `bpe` | Set `tokenizer.convert_to_representation: true` when fitting from SMILES |
| Atom-in-SMILES (AIS) | `atom_in_smiles` | `atomwise`, `bpe` | For the paper's AIS codec, also set `representation_kwargs: {codec_version: mango_v2}` |

Always reuse the original vocabulary and BPE merges when loading trained weights.

## Fine-tune an agent with RL

The [basic example](examples/rl/basic.yaml) initializes an agent and frozen prior from the same checkpoint and runs two CPU RL updates. The [scaffold example](examples/rl/scaffold.yaml) uses a soft-gated scaffold-decoration reward, and the [curriculum example](examples/rl/curriculum.yaml) transitions from whole-molecule similarity to scaffold-aware scoring. Edit the reward YAML to change the reference molecule.

```bash
uv run mango-rl --config examples/rl/basic.yaml
uv run mango-rl --config examples/rl/curriculum.yaml
uv run mango-sample \
  --checkpoint outputs/rl-smoke/final_agent.ckpt \
  --tokenizer artifacts/tokenizer \
  --num-mols 100 \
  --output outputs/agent.smi
```

Training metrics are written under `training.log_dir`. To run the standalone scaffold example on CUDA:

```bash
uv run mango-rl --config examples/rl/scaffold.yaml \
  --overrides training.accelerator=gpu training.precision=32-true
```

## Tune RL with Optuna

```bash
uv run mango-hpo --search-config examples/hpo/quickstart.yaml --n-trials 1
uv run mango-hpo --search-config examples/hpo/quickstart.yaml --n-trials 2 --if-exists resume
```

The second command resumes the SQLite study under `outputs/hpo/quickstart/` to reach two trials and writes trial scores, best parameters, and resolved configurations. To train the selected agent, set `WINNING_CONFIG` to the printed path and run `mango-rl` with a fresh output directory:

```bash
uv run mango-rl --config "$WINNING_CONFIG" --overrides \
  training.output_dir=outputs/selected-agent \
  training.log_dir=outputs/selected-agent/logs \
  training.save_final_checkpoint=true
```

### Paper configurations

- **Prior pretraining:** Seed-42 YAMLs for GuacaMol (15 conditions), MOSES, and [CuMAr](https://github.com/LigandPro/CuMAr) (2M, 10M, 50M) are under [`examples/pretrain/paper_runs/`](examples/pretrain/paper_runs/) (see [Prior pretraining](docs/pretraining.md#paper-pretraining-configurations)).
- **Scaffold-decoration HPO:** [`examples/hpo/paper_*.yaml`](examples/hpo/) configure the four target-specific Optuna searches (lenacapavir, lorlatinib, odevixibat, and pacritinib) using the GuacaMol atomwise SMILES prior trained with 75% augmentation (seed 42). Each targets 30 completed trials ranked by median unnormalized AUC across selection seeds 21–23; the paper evaluated selected settings separately on seeds 42–44.

## Model weights and data

Open-benchmark pretrained MANGO priors (15 GuacaMol seed-42 priors and 3 MOSES priors, weights-only) and all 10 matching ChEMBL 33 tokenizers are publicly available on Zenodo at [https://doi.org/10.5281/zenodo.25414407](https://doi.org/10.5281/zenodo.25414407) (CC BY-SA 4.0).

Curated [CuMAr](https://github.com/LigandPro/CuMAr) datasets and CuMAr-trained priors (2M, 10M, and 50M) are excluded from the public Zenodo release due to ChemDiv licensing restrictions and may be provided upon direct request to [p.gurevich@ligandpro.ru](mailto:p.gurevich@ligandpro.ru), subject to the licensing and redistribution terms of the underlying sources.

## Citation

If you use MANGO in your research, please cite the accompanying manuscript (also available via GitHub's **Cite this repository** button from [`CITATION.cff`](CITATION.cff)):

```bibtex
@article{gurevich2026mango,
  title   = {MANGO: A Modular Autoregressive Transformer for Molecular Generation and Optimization},
  author  = {Gurevich, Pavel E. and Kholmanskikh, Daniil D. and Schneider, Mark Yu. and Ryabchenko, Daria A. and Fedisheva, Kseniia A. and Kadyrov, Shamil D. and Oseledets, Ivan V. and Nikolenko, Sergei A. and Pak, Marina A.},
  journal = {ChemRxiv},
  year    = {2026},
  doi     = {10.26434/chemrxiv.15013432/v1},
  url     = {https://doi.org/10.26434/chemrxiv.15013432/v1}
}
```

## License and links

- Released under the [MIT License](LICENSE). Third-party license notices are listed in [NOTICE](NOTICE).
- Companion dataset curation pipeline: [LigandPro/CuMAr](https://github.com/LigandPro/CuMAr).
- Companion benchmark suite: [LigandPro/MANGO-benchmark](https://github.com/LigandPro/MANGO-benchmark).
- Developed at [LigandPro](https://ligandpro.ru/en).
