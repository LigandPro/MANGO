"""CPU optimizer must not depend on Triton or torch.compile."""
import torch

from mango.optimizers import muon


def test_muon_cpu_uses_eager_polar(monkeypatch):
    seen = []
    eager = muon.polar_express_eager

    def record(tensor):
        seen.append(tensor.device.type)
        return eager(tensor)

    monkeypatch.setattr(muon, "polar_express_eager", record)
    parameter = torch.nn.Parameter(torch.ones(4, 4))
    parameter.grad = torch.eye(4)
    muon.SimplifiedNorMuon([parameter], use_compiled_polar=True).step()
    assert seen == ["cpu"]
    assert torch.isfinite(parameter).all()
    assert not torch.equal(parameter, torch.ones_like(parameter))
