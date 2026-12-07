import json
from pathlib import Path
import pytest
import torch
from mtpfn.prior import covariance, sample, normalize_context
from mtpfn.model import MTPFN, load_checkpoint
from mtpfn.train import train, seed_all
from mtpfn.evaluate import standardize, evaluate, acquisition


@pytest.fixture
def config():
    return json.loads(
        (Path(__file__).parents[1] / "configs/train/smoke.json").read_text()
    )


def test_independent_covariance():
    x = torch.rand(8, 2, dtype=torch.float64)
    ids = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    kt = torch.full((4, 4), 0.8, dtype=x.dtype)
    kt.fill_diagonal_(1)
    k = covariance(x, ids, kt, 0.4, [3], torch.ones(4) * 0.3)
    assert torch.equal(k[ids == 3][:, ids != 3], torch.zeros(2, 6, dtype=k.dtype))
    assert torch.allclose(k, k.T)
    assert torch.linalg.eigvalsh(k).min() > -1e-10


def test_prior_seed(config):
    seed_all(4)
    a = sample(config, 2)
    seed_all(4)
    b = sample(config, 2)
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    assert all(torch.isfinite(t).all() for t in a)


def test_context_normalization():
    tasks = torch.tensor([[0], [1], [0], [1]])
    y = torch.tensor([[1.0], [2.0], [100.0], [-100.0]])
    a = normalize_context(y, tasks, 2)
    y[2:] *= 1000
    b = normalize_context(y, tasks, 2)
    assert torch.equal(a[:2], b[:2])
    assert torch.isfinite(standardize(torch.ones(3), torch.tensor([0, 0, 1]))).all()


def test_layer_order_and_no_label_leak(config):
    from mtpfn.hierarchical import SingleTaskEncoderLayer, GlobalTaskEncoderLayer

    model = MTPFN(config, torch.linspace(-4, 4, 17)).eval()
    assert isinstance(model.encoder.layers[0], SingleTaskEncoderLayer)
    assert isinstance(model.encoder.layers[1], GlobalTaskEncoderLayer)
    x, y, tasks = sample(config, 2)
    with torch.no_grad():
        a = model(x, tasks, y, 12)
        y[12:] = 10000
        b = model(x, tasks, y, 12)
    assert torch.equal(a, b)
    # Query points cannot alter each other's predictions through the summaries.
    changed = x.clone()
    changed[-1] += 100
    with torch.no_grad():
        c = model(changed, tasks, y, 12)
    assert torch.allclose(a[:-1], c[:-1], atol=1e-6)


def test_task_relabeling(config):
    model = MTPFN(config, torch.linspace(-4, 4, 17)).eval()
    x, y, tasks = sample(config, 2)
    with torch.no_grad():
        a = model(x, tasks, y, 12)
        b = model(x, 3 - tasks, y, 12)
    assert torch.allclose(a, b, atol=1e-6)


def test_train_checkpoint_and_bo(config, tmp_path):
    path = train(config, tmp_path / "train")
    first = load_checkpoint(path)
    second = load_checkpoint(path)
    x, y, tasks = sample(config, 1)
    with torch.no_grad():
        assert torch.equal(first(x, tasks, y, 12), second(x, tasks, y, 12))
    saved = json.loads((tmp_path / "train/config.json").read_text())
    assert saved["steps"] == 4
    evaluation = json.loads(
        (Path(__file__).parents[1] / "tests/fixtures/eval-smoke.json").read_text()
    )
    evaluation["baselines"] = ["mtpfn", "random"]
    results = evaluate(evaluation, tmp_path / "eval", path)
    assert len(results) == 2
    for result in results:
        assert result["regret"][0] == 1.0
        assert len({tuple(x) for x in result["selected_x"]}) == 2
        assert all(a >= b for a, b in zip(result["regret"], result["regret"][1:]))
    assert (tmp_path / "eval/regret.png").exists()
    with pytest.raises(FileExistsError):
        evaluate(evaluation, tmp_path / "eval", path)


def test_invalid_checkpoint(tmp_path):
    path = tmp_path / "bad.pt"
    torch.save({"format_version": 0}, path)
    with pytest.raises(ValueError):
        load_checkpoint(path)


def test_config_errors(config):
    from mtpfn.config import validate

    with pytest.raises(ValueError):
        validate(dict(config, n_layers=0), "train")
    with pytest.raises(ValueError):
        validate(dict(config, steps=0), "train")


def test_default_preserves_raw_labels(config, monkeypatch):
    from mtpfn import evaluate as module

    class Criterion:
        def ei(self, logits, best_f):
            return logits[:, 0]

    class Probe(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.criterion = Criterion()
            self.labels = None

        def forward(self, x, tasks, labels, n):
            self.labels = labels.clone()
            return torch.ones(len(x) - n, 1, 2)

    model = Probe()
    x = torch.rand(2, 2)
    y = torch.tensor([100.0, 200.0])
    tasks = torch.zeros(2, dtype=torch.long)
    module.acquisition("mtpfn", x, y, tasks, torch.rand(3, 2), model)
    assert torch.equal(model.labels[:, 0], y)


def test_normalization_policy_is_explicit(config, tmp_path):
    assert config["normalization"] == "none"
    from mtpfn.config import validate

    with pytest.raises(ValueError):
        validate(dict(config, normalization="global"), "train")


def test_tail_expected_improvement_matches_samples():
    from mtpfn.bar_distribution import FullSupportBarDistribution

    dist = FullSupportBarDistribution(torch.tensor([-2.0, -1.0, 1.0, 2.0]))
    torch.manual_seed(1)
    for bucket in [0, 2]:
        logits = torch.full((1, 3), -100.0)
        logits[0, bucket] = 0
        scale = dist.halfnormal_with_p_weight_before(torch.tensor(1.0)).scale
        half = torch.randn(200000).abs() * scale
        draws = -1 - half if bucket == 0 else 1 + half
        for incumbent in [-3.0, 0.0, 3.0]:
            expected = (draws - incumbent).clamp_min(0).mean()
            actual = dist.ei(logits, incumbent)[0]
            assert torch.allclose(actual, expected, atol=0.008), (
                bucket,
                incumbent,
                actual,
                expected,
            )


def test_training_reproducibility(config, tmp_path):
    tiny = dict(config, steps=1, calibration_batches=1, num_bars=4)
    a = torch.load(train(tiny, tmp_path / "a"), weights_only=True)
    b = torch.load(train(tiny, tmp_path / "b"), weights_only=True)
    assert all(
        torch.equal(a["state_dict"][k], b["state_dict"][k]) for k in a["state_dict"]
    )


def test_query_chunk_invariance(config):
    model = MTPFN(config, torch.linspace(-4, 4, 17)).eval()
    x = torch.rand(8, 2)
    y = torch.randn(8)
    ids = torch.arange(4).repeat_interleave(2)
    candidates = torch.rand(7, 2)
    a = acquisition("mtpfn", x, y, ids, candidates, model, chunk_size=7)
    b = acquisition("mtpfn", x, y, ids, candidates, model, chunk_size=2)
    assert torch.allclose(a, b, atol=1e-6)


def test_variable_features(config):
    config = dict(config, sample_num_features=True, num_features=7)
    model = MTPFN(config, torch.linspace(-4, 4, 17))
    widths = set()
    for seed in range(8):
        seed_all(seed)
        x, y, tasks = sample(config, 1)
        widths.add(x.shape[-1])
        assert torch.isfinite(model(x, tasks, y, 12)).all()
    assert len(widths) > 1


@pytest.mark.parametrize("meta_tokens", [1, 2, 3])
@pytest.mark.parametrize("local,global_", [(False, False), (True, False), (False, True), (True, True)])
def test_encoder_options_preserve_batch_independence(meta_tokens, local, global_):
    from mtpfn.hierarchical import HierarchicalTaskEncoder

    torch.manual_seed(17)
    encoder = HierarchicalTaskEncoder(
        nlayers=3, meta_tokens=meta_tokens, d_model=8, nhead=2,
        dim_feedforward=16, dropout=0.0,
        local_with_target_points=local, global_with_target_points=global_,
    ).eval()
    src = torch.randn(8, 2, 8, requires_grad=True)
    tasks = torch.tensor([0, 1, 0, 1, 0, 1, 0, 0])[:, None, None].expand(-1, 2, -1)
    output = encoder(src, tasks, src_mask=6)
    separate = torch.cat([
        encoder(src[:, i:i+1], tasks[:, i:i+1], src_mask=6) for i in range(2)
    ], dim=1)
    assert output.shape == src.shape
    assert torch.allclose(output, separate, atol=1e-6)
    output.square().mean().backward()
    assert torch.isfinite(src.grad).all()


def test_even_layer_count(config):
    from mtpfn.config import validate

    config["n_layers"] = 2
    validate(config, "train")
    model = MTPFN(config, torch.linspace(-4, 4, 17)).eval()
    x, y, tasks = sample(config, 2)
    assert torch.isfinite(model(x, tasks, y, 12)).all()
