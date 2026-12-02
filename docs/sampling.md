# Sampling molecules

Use the checkpoint and tokenizer from the same trained model. A pretraining checkpoint and an exported RL agent use the same sampling command. For an RL agent, supply the tokenizer used by its starting prior.

```bash
uv run mango-sample --checkpoint artifacts/prior.ckpt \
  --tokenizer artifacts/tokenizer --device cuda \
  --num-mols 100 --batch-size 16 --temperature 1.0 \
  --max-new-tokens 128 --seed 42 --output outputs/samples.smi
```

For CPU sampling, change `--device` to `cpu`. To sample after running the [basic RL example](../examples/rl/basic.yaml), change `--checkpoint` to `outputs/rl-smoke/final_agent.ckpt`. The loader checks vocabulary size and padding-token ID. It still needs the original token-to-ID mapping and, for BPE, the original merges.

| Option | Effect |
| --- | --- |
| `--num-mols` | Number of draws written. |
| `--batch-size` | Number of sequences generated together. Reduce this if the batch does not fit in memory. |
| `--temperature` | Positive scaling factor for sampling logits. Values below 1 concentrate probability on likely tokens. |
| `--top-k` | Sample from the highest-scoring tokens. Omit for unrestricted sampling. |
| `--max-new-tokens` | Maximum generation steps per draw. Sequences can finish earlier on the end token. |
| `--seed` | Seed for PyTorch sampling. Keep the device, batch size and software environment fixed when comparing draws. |

The sampler decodes each draw to SMILES and writes one line per attempt. It retains duplicates, and a failed representation conversion can give an empty line. To calculate chemical validity, parse the output and include every attempted draw in the denominator.
