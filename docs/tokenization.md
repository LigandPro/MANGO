# Fitting and reusing a molecular tokenizer

A tokenizer fixes how molecular strings become integer sequences. Fit it before pretraining. When sampling or fine-tuning a checkpoint, load the tokenizer used to train that checkpoint. Two vocabularies of the same size can assign different IDs to the same token.

## Fit from a training file

The [starter configuration](../examples/tokenizer.yaml) reads one SMILES per line from `data/train.smi` and writes an atomwise SMILES tokenizer to `artifacts/tokenizer/`. Run this from the repository root.

```bash
uv run mango-tokenizer --config examples/tokenizer.yaml
```

Set `paths.input` to the fitting corpus and `paths.output` to a directory for this tokenizer. For a new split-based experiment, use the training split for fitting and keep validation and test molecules out of the fit. `training.max_mols` takes the first specified number of input records. `training.n_jobs` controls parallel conversion and validation. Records that fail conversion or representation validation do not contribute to the vocabulary.

## Choose the representation and segmentation

The representation can be `smiles`, `deepsmiles`, `selfies`, `safe`, or `atom_in_smiles`. Each supports `atomwise` and `bpe`. Atomwise tokenization learns the vocabulary of representation-specific units. BPE also learns merges from the fitting corpus. To fit the paper's AIS v2 codec with BPE from raw SMILES, save the following as a new YAML and pass its path to `mango-tokenizer --config`.

```yaml
paths:
  input: data/train.smi
  output: artifacts/tokenizers/ais_v2_bpe
tokenizer:
  source_format: smiles
  representation: atom_in_smiles
  convert_to_representation: true
  tokenization: bpe
representation_kwargs:
  codec_version: mango_v2
tokenization_kwargs:
  vocab_size: 2000
  min_frequency: 2000
training:
  n_jobs: 1
```

`convert_to_representation: true` converts SMILES before fitting a non-SMILES representation. For an input file already in the chosen representation, set `source_format` accordingly and disable conversion. `vocab_size` is the requested BPE size, and `min_frequency` sets the minimum count for a merge. A small corpus may produce fewer vocabulary entries.

## Use the saved tokenizer

Keep `config.json` and `tokenizer.pkl` together. They hold the representation settings, special tokens, ID mappings, and any learned merges. Point the pretraining configuration's `data.tokenizer_path`, the RL configuration's `tokenizer.tokenizer_path`, or the sampler's `--tokenizer` to that directory. The loader recognizes the earlier AIS metadata used by the paper checkpoints. A new fit on another corpus produces a new tokenizer.

See [prior pretraining](pretraining.md) to train a model with the resulting vocabulary.
