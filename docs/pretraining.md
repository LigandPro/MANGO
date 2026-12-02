# Pretraining MANGO

`mango-pretrain` trains a decoder-only molecular language model from a tokenizer and molecule-level data splits. Run the commands below from the repository root, after installing the package and its training dependencies. Paths in configurations are relative to the working directory unless absolute. The [basic configuration](../examples/pretrain/basic.yaml) is a starting point. Supply your own data and tokenizer and choose a new output name.

## Data and tokenizer

Prepare UTF-8 text files with one molecular string per line for `data.train_data` and `data.val_data`. Fix molecule-level train, validation and test splits before generating randomized SMILES. Variants of a molecule must stay in the same split. `data.source_format` describes the input, while `data.representation` and `data.tokenization` assert the representation and tokenization of the saved tokenizer at `data.tokenizer_path`. The trainer can convert SMILES to a supported non-SMILES representation on the fly. See [tokenization](tokenization.md) for building and checking tokenizer artifacts.

On-the-fly training reads the training file by line offset and applies the configured `data.modifiers` during training. Validation is loaded into memory and uses deterministic encoding. Select `data.max_length` and a tokenizer appropriate for the corpus. Inputs and tokenizer must use compatible representations. A pretokenized binary training cache can instead be selected with `data.pretokenized_path` and `data.pretokenized_k_enumerations`. This requires a compatible offsets file and tokenizer. Cache preparation and consistency are the user's responsibility. The trainer still requires the configured training and validation paths to exist. Do not assume a cached enumeration is equivalent to fresh on-the-fly randomization.

## Local training

For example, after putting the files and a tokenizer at the specified paths:

```bash
uv run mango-pretrain --config examples/pretrain/basic.yaml \
  data.train_data=data/train.smi data.val_data=data/validation.smi \
  data.tokenizer_path=artifacts/tokenizer \
  training.output_dir=outputs training.experiment_name=example_gpu \
  training.accelerator=gpu training.devices=1
```

For a small CPU run, use the basic model configuration with `training.accelerator=cpu training.devices=1 training.precision=32-true data.num_workers=0`. For single-node multi-GPU training, Lightning can launch one worker per GPU.

```bash
uv run mango-pretrain --config examples/pretrain/basic.yaml \
  data.train_data=data/train.smi data.val_data=data/validation.smi \
  data.tokenizer_path=artifacts/tokenizer \
  training.output_dir=outputs training.experiment_name=example_2gpu \
  training.accelerator=gpu training.devices=2 training.strategy=ddp
```

The requested GPU count must match the devices available to the allocation. In multi-process runs the trainer uses a distributed training sampler and shards validation across ranks. A distributed validation sampler may pad its shards when the validation size is not divisible by the number of ranks. Multi-process TensorBoard logging is disabled in this implementation. Check the console and checkpoint artifacts as well as the resolved configuration.

## SLURM examples

Adapt the allocation directives, environment activation and working directory to your cluster. These examples use **one node and one Slurm task**. On a two-GPU allocation, the single trainer command starts both workers.

```bash
#!/bin/bash
#SBATCH --job-name=mango-1gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00

cd /path/to/mango
srun uv run mango-pretrain --config examples/pretrain/basic.yaml \
  data.train_data=data/train.smi data.val_data=data/validation.smi \
  data.tokenizer_path=artifacts/tokenizer \
  training.output_dir=outputs training.experiment_name=slurm_1gpu \
  training.accelerator=gpu training.devices=1
```

For two GPUs on one node, use a separate job script with the same setup, changing the allocation and command:

```bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8

srun uv run mango-pretrain --config examples/pretrain/basic.yaml \
  data.train_data=data/train.smi data.val_data=data/validation.smi \
  data.tokenizer_path=artifacts/tokenizer \
  training.output_dir=outputs training.experiment_name=slurm_2gpu \
  training.accelerator=gpu training.devices=2 training.strategy=ddp
```

Save the complete job script as `pretrain.sbatch` and submit it with `sbatch pretrain.sbatch`. For the two-GPU version, keep the shebang, time limit and working-directory change from the first example. Set the partition, GPU resource name and time limit for your cluster.

## Batch size and schedule

`data.batch_size` is the microbatch per process. If `training.global_batch_size` is set, the trainer chooses accumulation as `ceil(global_batch_size / (data.batch_size × world_size))`, at least one. Thus the nominal effective batch for a full accumulation window is `data.batch_size × world_size × accumulation`. It can exceed the requested global batch because of rounding. For example, 32 per GPU on two GPUs with a requested global batch of 128 gives accumulation 2 and a nominal batch of 128. The final accumulation window in an epoch may be shorter. Training drops incomplete microbatches, and the split must contain at least one full microbatch per process. Changing GPU count, batch size or accumulation can change the number of optimizer updates and the training trajectory.

`scheduler.max_steps` controls the learning-rate schedule in optimizer-update units. `training.num_epochs` controls the trainer's epoch limit. A numeric schedule uses explicit Muon warmup and cooldown step settings. With `scheduler.max_steps: auto`, the trainer resolves update counts from the per-rank dataloader, accumulation and epochs. Configure `muon_warmup_frac` and `muon_cooldown_frac` rather than explicitly setting their step counterparts. Optional `post_cooldown_frac` reserves a portion of the total updates after the main schedule. Review the runtime-resolved configuration when changing data or hardware. The code uses AdamW and Muon with its configured learning-rate and momentum schedules.

## Validation, checkpoints and continuation

Validation loss is calculated on `data.val_data`. Checkpoint selection and optional early stopping monitor `val_loss`. When checkpointing is enabled, the trainer keeps a best-loss checkpoint and `last.ckpt` under `<training.output_dir>/<experiment_name>/checkpoints/`. The input and resolved configurations are saved in the run directory. For a full Lightning checkpoint resume, use the same compatible configuration and run directory:

```bash
uv run mango-pretrain --config examples/pretrain/basic.yaml \
  training.output_dir=outputs training.experiment_name=example_gpu \
  --ckpt outputs/example_gpu/checkpoints/last.ckpt
```

Include the original data, tokenizer and other overrides if they were not saved in the input YAML. Full resume restores optimizer and training state. The trainer checks schedule-critical and optimizer settings. A legacy checkpoint lacking the recorded optimizer-update counter requires an explicitly justified `training.legacy_optimizer_update_step`, or a weights-only restart. To initialize a **new** run from weights without optimizer or schedule state, use a new `training.experiment_name`, `--ckpt <path>`, and `training.weights_only_resume=true`. By default the model state must match.

## Paper pretraining configurations

The YAMLs use the recorded settings for seed 42. Replace the three `path/to/...` values under `data` with the training file, monitoring split and matching tokenizer directory. The configurations keep the model dimensions, vocabulary sizes, optimizer settings, schedules, per-device batch sizes, GPU counts, and epoch budgets from the saved runs. ClearML and periodic sampling or evaluation callbacks are omitted.

| Priors | Conditions and checkpoint used in the paper |
| --- | --- |
| [GuacaMol](../examples/pretrain/paper_runs/guacamol/) | Fifteen conditions cover six SMILES augmentation probabilities and ten representation–tokenizer combinations. The two comparisons share the 75% atomwise SMILES condition. Training ran for ten epochs and evaluation used the lowest validation-loss checkpoint. |
| [MOSES](../examples/pretrain/paper_runs/moses/) | The model trained on the official training split for ten epochs. The official test split was monitored, early stopping was disabled, and the terminal checkpoint was evaluated. Test monitoring did not guide hyperparameter or checkpoint selection. |
| [CuMAr](../examples/pretrain/paper_runs/cumar/) | The 2M, 10M and 50M ZINC-based priors trained for 10, 10 and 8 epochs, respectively. All used atomwise SMILES, 75% augmentation and a common random-validation split for checkpoint selection. Each YAML specifies its own batch and schedule. |

The historical single-node CuMAr jobs selected a cluster-specific NCCL transport setting. The public YAMLs leave transport selection to the installation. To reproduce that setting on the original infrastructure, export both `NCCL_IB_DISABLE=1` and `NCCL_P2P_DISABLE=1` in the job script before launching training.
