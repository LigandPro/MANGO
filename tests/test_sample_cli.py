"""Sampling checkpoint compatibility and validation."""
from types import SimpleNamespace

import pytest
import torch

from mango import sample_cli


def test_sampler_loads_compiled_agent_checkpoint(tmp_path, monkeypatch):
    seen = {}

    class FakeModel:
        def __init__(self, **params):
            seen["params"] = params

        def load_state_dict(self, state, strict):
            seen["state"] = state
            assert strict

        def to(self, device):
            return self

        def eval(self):
            return self

    monkeypatch.setattr(sample_cli, "ModdedGPTLightning", FakeModel)
    path = tmp_path / "agent.ckpt"
    torch.save({"hyper_parameters": {"vocab_size": 7, "compile": True},
                "state_dict": {"model._orig_mod.embed.weight": torch.ones(1)}}, path)
    sample_cli.load_model(path, SimpleNamespace(vocab_size=7), "cpu")
    assert "model.embed.weight" in seen["state"]
    assert seen["params"]["compile"] is False
    with pytest.raises(ValueError, match="vocabulary size"):
        sample_cli.load_model(path, SimpleNamespace(vocab_size=8), "cpu")


def test_weights_only_resume_strips_orig_mod(tmp_path):
    from mango.train.train_modded_gpt import _load_weights_only_checkpoint

    seen = {}

    class FakeModel:
        def load_state_dict(self, state, strict):
            seen["state"] = state
            assert not strict
            return SimpleNamespace(missing_keys=[], unexpected_keys=[])

    path = tmp_path / "compiled.ckpt"
    torch.save({"state_dict": {"model._orig_mod.embed.weight": torch.ones(1)}}, path)
    _load_weights_only_checkpoint(FakeModel(), str(path), allow_partial_weights=False)
    assert "model.embed.weight" in seen["state"]
