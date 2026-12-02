"""One real RL update preserves the prior and produces a reloadable agent."""
from types import SimpleNamespace

import pytorch_lightning as pl
import torch

from mango.RL.reinvent_rl import MANGORL
from mango.RL.train_helpers import AgentCheckpointCallback, save_agent_checkpoint
from mango.train.train_modded_gpt import ModdedGPTLightning
from mango.sample_cli import load_model


def test_rl_update_freezes_prior_and_saves_agent(tmp_path):
    pl.seed_everything(21)
    prior = ModdedGPTLightning(vocab_size=8, num_heads=1, head_dim=16,
                               model_dim=16, max_seq_len=8, pad_token_id=0)
    assert len(prior.model.blocks) == 12
    prior_path = tmp_path / "prior.ckpt"
    save_agent_checkpoint(prior, prior_path)
    original = {name: value.detach().clone() for name, value in prior.state_dict().items()}

    tokenizer = SimpleNamespace(vocab_size=8, pad_token_id=0, bos_token_id=1,
                                eos_token_id=2, unk_token_id=3,
                                representation=SimpleNamespace(name="smiles"),
                                decode=lambda tokens: "C")
    def reward(smiles, return_detailed=False):
        scores = torch.ones(len(smiles))
        return (scores, {}) if return_detailed else scores

    model = MANGORL(prior_ckpt=str(prior_path), agent_ckpt=str(prior_path),
                   tokenizer=tokenizer, reward_fn=reward, sigma=10,
                   batch_size=2, max_length=4, learning_rate=0.01, n_steps=1,
                   kl_coef=0, entropy_coef=0)
    # Fix the sampled token IDs to make the nonzero reward and update reproducible;
    # the model forward, likelihood, backward and optimizer step remain real.
    model._sample_sequences_batched = lambda batch_size, max_length: [[1, 4, 2]] * batch_size
    checkpoint = AgentCheckpointCallback(str(tmp_path / "checkpoints"),
                                         str(tmp_path / "agent.ckpt"), every_n_steps=1)
    trainer = pl.Trainer(max_epochs=1, accelerator="cpu", devices=1, logger=False,
                         enable_checkpointing=False, enable_progress_bar=False,
                         callbacks=[checkpoint])
    trainer.fit(model)
    assert all(not parameter.requires_grad and parameter.grad is None
               for parameter in model.prior.parameters())
    assert all(torch.equal(value.cpu(), original[name])
               for name, value in model.prior.state_dict().items())
    assert any(not torch.equal(value.cpu(), original[name])
               for name, value in model.agent.state_dict().items())
    restored = load_model(str(tmp_path / "agent.ckpt"), tokenizer, "cpu")
    assert all(torch.equal(value.cpu(), restored.state_dict()[name].cpu())
               for name, value in model.agent.state_dict().items())

    resumed = MANGORL(prior_ckpt=str(prior_path), agent_ckpt=str(tmp_path / "agent.ckpt"),
                     tokenizer=tokenizer, reward_fn=reward, batch_size=2, max_length=4, n_steps=1)
    assert all(torch.equal(value.cpu(), resumed.agent.state_dict()[name].cpu())
               for name, value in model.agent.state_dict().items())
