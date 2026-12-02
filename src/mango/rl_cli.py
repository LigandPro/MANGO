"""Run single-stage or curriculum REINVENT training from a YAML config."""
from argparse import ArgumentParser
from pathlib import Path


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="YAML configuration, e.g. examples/rl/basic.yaml")
    parser.add_argument("--overrides", nargs="*", default=[], help="OmegaConf dot-notation overrides")
    args = parser.parse_args()

    from mango.RL.config import load_config, save_config
    from mango.RL.reward_builder import RewardBuilder
    from mango.RL.reinvent_rl_train import train
    from mango.mol_tokenizers.factory import TokenizerFactory

    config = load_config(args.config, args.overrides)
    output_dir = Path(config.training.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_config(config, str(output_dir / "config.yaml"))
    tokenizer = TokenizerFactory.from_pretrained(
        path=config.tokenizer.tokenizer_path, modifiers_config=None
    )
    reward = RewardBuilder(config.reward).build()
    runtime = None
    if config.curriculum.enabled:
        from mango.RL.curriculum_train import build_curriculum_runtime
        runtime = build_curriculum_runtime(config, reward)
    train(config, tokenizer, reward, curriculum_runtime=runtime)


if __name__ == "__main__":
    main()
