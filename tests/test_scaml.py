import torch
from botorch.acquisition import LogExpectedImprovement
from botorch.fit import fit_gpytorch_mll
from botorch.utils.datasets import SupervisedDataset
from gpytorch.mlls import ExactMarginalLogLikelihood

from mtpfn.scaml import ScaMLGP, meta_fit_scamlgp


def test_scaml_fit_preserves_response_scale():
    torch.manual_seed(4)
    x = torch.linspace(0, 1, 6, dtype=torch.float64)[:, None]
    y = 2 + torch.sin(4 * x)
    sources = meta_fit_scamlgp({
        1: SupervisedDataset(x, y, feature_names=["x"], outcome_names=["y"]),
    }, num_restarts_log_likelihood=0)
    source = sources[1]
    assert not hasattr(source, "outcome_transform")
    assert torch.equal(source.train_targets, y.squeeze(-1))

    target_x, target_y = x[[0, 4]], y[[0, 4]] + 0.2
    model = ScaMLGP(target_x, target_y, sources)
    assert not hasattr(model, "outcome_transform")
    assert torch.equal(model.train_targets, target_y.squeeze(-1))
    fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
    model.eval()
    candidates = torch.tensor([[0.2], [0.5], [0.9]], dtype=x.dtype)
    with torch.no_grad():
        posterior = model.posterior(candidates)
        scores = LogExpectedImprovement(model, best_f=target_y.max())(candidates[:, None])
    assert posterior.mean.shape == (3, 1)
    assert torch.isfinite(posterior.mean).all()
    assert torch.isfinite(posterior.variance).all()
    assert (posterior.variance > 0).all()
    assert torch.isfinite(scores).all()
