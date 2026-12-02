"""Sample molecules from a prior or exported RL-agent checkpoint."""
import argparse
import math
from pathlib import Path

import torch
from tqdm.auto import tqdm

from mango.mol_tokenizers.factory import TokenizerFactory
from mango.train.train_modded_gpt import ModdedGPTLightning


def load_model(checkpoint_path, tokenizer, device):
    # Agent-only exports omit Lightning training state, so load weights directly.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    params = dict(checkpoint["hyper_parameters"])
    vocab_size = params.get("vocab_size")
    if vocab_size != tokenizer.vocab_size:
        raise ValueError(
            f"Checkpoint vocabulary size {vocab_size} does not match "
            f"tokenizer vocabulary size {tokenizer.vocab_size}."
        )
    if "pad_token_id" in params and params["pad_token_id"] != tokenizer.pad_token_id:
        raise ValueError("Checkpoint and tokenizer have different padding token IDs.")
    params["compile"] = False
    params["use_fp8"] = False
    model = ModdedGPTLightning(**params)
    state = {}
    for key, value in checkpoint["state_dict"].items():
        normalized = key.replace("model._orig_mod.", "model.")
        if normalized in state:
            raise ValueError(f"Duplicate checkpoint key after normalization: {normalized}")
        state[normalized] = value
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        "--ckpt",
        required=True,
        help="Path to a pretrained prior or exported RL-agent checkpoint (.ckpt).",
    )
    parser.add_argument(
        "--tokenizer",
        required=True,
        help="Directory containing the matching tokenizer config.json and tokenizer.pkl.",
    )
    parser.add_argument(
        "--num-mols",
        type=int,
        default=100,
        help="Number of molecular draws to write (default: 100).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Number of sequences generated per batch (default: 64).",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Target PyTorch device, e.g. 'cuda' or 'cpu' (default: auto).",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output file path; writes one decoded SMILES line per draw.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for PyTorch sampling (default: 42).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Positive softmax sampling temperature (default: 1.0).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Restrict sampling to the top-k highest-scoring tokens (default: unrestricted).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,
        help="Maximum autoregressive generation steps per draw (default: 128).",
    )
    args = parser.parse_args()
    if min(args.num_mols, args.batch_size, args.max_new_tokens) < 1:
        parser.error("The sample, batch and token counts must be positive.")
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("--temperature must be finite and positive.")
    if args.top_k is not None and args.top_k < 1:
        parser.error("--top-k must be positive.")
    torch.manual_seed(args.seed)
    tokenizer = TokenizerFactory.from_pretrained(args.tokenizer)
    model = load_model(args.checkpoint, tokenizer, args.device)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle, torch.no_grad():
        for start in tqdm(range(0, args.num_mols, args.batch_size)):
            molecules = model.generate_batch(
                tokenizer=tokenizer,
                batch_size=min(args.batch_size, args.num_mols - start),
                temperature=args.temperature,
                top_k=args.top_k,
                max_new_tokens=args.max_new_tokens,
            )
            handle.writelines(f"{mol}\n" for mol in molecules)


if __name__ == "__main__":
    main()
