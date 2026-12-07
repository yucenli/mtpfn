"""Evaluate Bayesian optimization methods on paired finite-candidate trials."""

import hashlib, json, subprocess, os
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from .train import seed_all
from .model import load_checkpoint
from .prior import covariance
from .data import load_tasks


def standardize(y, tasks):
    out = y.clone()
    for task in tasks.unique():
        mask = tasks == task
        values = y[mask]
        scale = values.std(correction=0).clamp_min(1.0)
        out[mask] = (values - values.mean()) / scale
    return out


def synthetic(config, seed):
    seed_all(seed)
    t = config["num_tasks"]
    n = config["candidate_count"]
    d = config["num_features"]
    x = torch.rand(t * n, d, dtype=torch.float64)
    ids = torch.arange(t).repeat_interleave(n)
    corr = config.get("correlation", 0.9)
    kt = torch.full((t, t), corr, dtype=x.dtype)
    kt.fill_diagonal_(1)
    scales = torch.distributions.Gamma(3.0, 6.0).sample((t,)).double()
    unrelated = list(range(t - config.get("unrelated_tasks", 0), t))
    if 0 in unrelated:
        raise ValueError("Target cannot be unrelated to itself")
    k = covariance(x, ids, kt, scales[0], unrelated, scales)
    y = torch.linalg.cholesky(k + 1e-6 * torch.eye(len(x))) @ torch.randn(
        len(x), dtype=x.dtype
    )
    return [(x[ids == i], y[ids == i]) for i in range(t)]


def acquisition(
    method, x, y, tasks, candidates, model=None, chunk_size=256, normalization="none"
):
    if normalization == "context":
        y = standardize(y, tasks)
    if method == "random":
        return torch.rand(len(candidates), device=candidates.device)
    if method == "mtpfn":
        scores = []
        device = next(model.parameters()).device
        with torch.no_grad():
            for chunk in candidates.split(chunk_size):
                inputs = torch.cat([x, chunk]).float().to(device).unsqueeze(1)
                ids = torch.cat(
                    [
                        tasks,
                        torch.zeros(len(chunk), device=tasks.device, dtype=tasks.dtype),
                    ]
                ).to(device)[:, None]
                logits = model(inputs, ids, y.float().to(device)[:, None], len(x))[:, 0]
                scores.append(
                    model.criterion.ei(
                        logits, best_f=y[tasks == 0].max().to(device)
                    ).cpu()
                )
        return torch.cat(scores).to(candidates)
    from botorch.models import SingleTaskGP, MultiTaskGP
    from botorch.fit import fit_gpytorch_mll
    from botorch.acquisition import LogExpectedImprovement
    from gpytorch.mlls import ExactMarginalLogLikelihood
    from gpytorch.kernels import RBFKernel, ScaleKernel
    from gpytorch.priors import GammaPrior
    from gpytorch.likelihoods import FixedNoiseGaussianLikelihood

    if method == "gp":
        gp = SingleTaskGP(
            x[tasks == 0],
            y[tasks == 0, None],
            train_Yvar=torch.full_like(y[tasks == 0, None], 1e-5),
            outcome_transform=None,
            covar_module=ScaleKernel(RBFKernel(lengthscale_prior=GammaPrior(3.0, 6.0))),
        )
    elif method == "icm":
        gp = MultiTaskGP(
            torch.cat([x, tasks[:, None].to(x)], 1),
            y[:, None],
            task_feature=-1,
            train_Yvar=torch.full_like(y[:, None], 1e-5),
            outcome_transform=None,
            output_tasks=[0],
            covar_module=ScaleKernel(RBFKernel(lengthscale_prior=GammaPrior(3.0, 6.0))),
        )
    elif method == "scaml":
        from .scaml import ScaMLGP, meta_fit_scamlgp
        from botorch.utils.datasets import SupervisedDataset

        sources = {
            int(i): SupervisedDataset(
                x[tasks == i],
                y[tasks == i, None],
                Yvar=torch.full_like(y[tasks == i, None], 1e-2),
                feature_names=[f"x{j}" for j in range(x.shape[1])],
                outcome_names=["y"],
            )
            for i in tasks.unique()
            if i != 0
        }
        gps = meta_fit_scamlgp(sources)
        gp = ScaMLGP(
            x[tasks == 0],
            y[tasks == 0, None],
            source_gps=gps,
            likelihood=FixedNoiseGaussianLikelihood(
                torch.full_like(y[tasks == 0], 1e-2)
            ),
        )
    else:
        raise ValueError(f"Unknown baseline {method}")
    gp = gp.to(x)
    fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))
    gp.eval()
    ei = LogExpectedImprovement(gp, best_f=y[tasks == 0].max())
    with torch.no_grad():
        return torch.cat([ei(c.unsqueeze(1)) for c in candidates.split(chunk_size)])


def evaluate(config, output_dir, checkpoint=None, data_dir=None, device="cpu"):
    from .config import validate

    validate(config, "evaluate")
    out = Path(output_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {out}")
    methods = config["baselines"]
    if "mtpfn" in methods and checkpoint is None:
        raise ValueError("MTPFN requires --checkpoint")
    model = load_checkpoint(checkpoint, device) if "mtpfn" in methods else None
    tables, names = (
        load_tasks(data_dir) if config["benchmark"] != "synthetic" else (None, None)
    )
    out.mkdir(parents=True, exist_ok=True)
    provenance = {
        "config": config,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
        if checkpoint
        else None,
        "data_dir": str(data_dir),
        "device": device,
    }
    provenance["data_sha256"] = (
        {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(Path(data_dir).glob("*.npz"))
        }
        if data_dir
        else {}
    )
    try:
        provenance["revision"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        provenance["revision"] = None
    provenance["torch"] = str(torch.__version__)
    provenance["slurm_job_id"] = os.environ.get("SLURM_JOB_ID")
    provenance["started_utc"] = datetime.now(timezone.utc).isoformat()
    (out / "README.md").write_text(
        "# BO evaluation\n\nStatus: running. Settings and data/checkpoint hashes: config.json.\n"
    )
    (out / "config.json").write_text(json.dumps(provenance, indent=2) + "\n")
    records = []
    for trial in range(config["trials"]):
        seed = config["seed"] + trial
        seed_all(seed)
        available = synthetic(config, seed) if tables is None else tables
        if len(available) < config["num_tasks"]:
            raise ValueError("Insufficient benchmark tasks")
        target = config.get("target_task")
        if target is None:
            selected = torch.randperm(len(available))[: config["num_tasks"]].tolist()
        else:
            if not 0 <= target < len(available):
                raise ValueError("Invalid target task index")
            others = [i for i in range(len(available)) if i != target]
            selected = [target] + [
                others[i]
                for i in torch.randperm(len(others))[: config["num_tasks"] - 1].tolist()
            ]
        init_x = []
        init_y = []
        init_id = []
        for i, task in enumerate(selected):
            xx, yy = available[task]
            n = config["n_target"] if i == 0 else config["n_source"]
            if len(xx) < n + (config["bo_iters"] if i == 0 else 0):
                raise ValueError(
                    "Insufficient distinct candidates for requested budget"
                )
            perm = torch.randperm(len(xx))
            observed = perm[:n]
            init_x.append(xx[observed])
            init_y.append(yy[observed])
            init_id.append(torch.full((n,), i, dtype=torch.long))
            if i == 0:
                candidates = xx[perm[n:]]
                truth = yy[perm[n:]]
                optimum = yy.max()
        x0 = torch.cat(init_x)
        y0 = torch.cat(init_y)
        ids0 = torch.cat(init_id)
        initial = y0[ids0 == 0].max()
        denom = (optimum - initial).item()
        for method in methods:
            seed_all(seed)
            x = x0.clone()
            y = y0.clone()
            ids = ids0.clone()
            remaining = candidates.clone()
            labels = truth.clone()
            best = initial.item()
            curve = [0.0 if denom <= 1e-12 else 1.0]
            chosen = []
            for iteration in range(config["bo_iters"]):
                scores = acquisition(
                    method,
                    x,
                    y,
                    ids,
                    remaining,
                    model,
                    config.get("chunk_size", 256),
                    config.get("normalization", "none"),
                )
                if not torch.isfinite(scores).all():
                    raise FloatingPointError(f"Nonfinite acquisition: {method}")
                idx = int(scores.argmax())
                chosen.append(remaining[idx].tolist())
                x = torch.cat([x, remaining[idx : idx + 1]])
                y = torch.cat([y, labels[idx : idx + 1]])
                ids = torch.cat([ids, torch.zeros(1, dtype=ids.dtype)])
                best = max(best, labels[idx].item())
                curve.append(
                    0.0 if denom <= 1e-12 else max(0.0, (optimum.item() - best) / denom)
                )
                keep = torch.arange(len(remaining)) != idx
                remaining = remaining[keep]
                labels = labels[keep]
            records.append(
                {
                    "trial": trial,
                    "seed": seed,
                    "method": method,
                    "tasks": selected,
                    "regret": curve,
                    "selected_x": chosen,
                }
            )
            (out / "results.json").write_text(json.dumps(records, indent=2) + "\n")
    plot(out)
    (out / "README.md").write_text(
        "# BO evaluation\n\nStatus: complete. Settings: config.json. Trials: results.json. Means and standard errors: summary.json. Figure: regret.png.\n"
    )
    return records


def plot(directory):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory = Path(directory)
    records = json.loads((directory / "results.json").read_text())
    fig, ax = plt.subplots(figsize=(6, 4))
    summary = {}
    for method in sorted({r["method"] for r in records}):
        values = np.asarray([r["regret"] for r in records if r["method"] == method])
        mean = values.mean(0)
        sem = (
            values.std(0, ddof=1) / np.sqrt(len(values))
            if len(values) > 1
            else np.zeros_like(mean)
        )
        x = np.arange(len(mean))
        ax.plot(x, mean, label=method)
        ax.fill_between(x, mean - sem, mean + sem, alpha=0.15)
        summary[method] = {
            "trials": len(values),
            "mean": mean.tolist(),
            "sem": sem.tolist(),
        }
    ax.set(xlabel="BO iterations", ylabel="Normalized regret", ylim=(0, 1.05))
    ax.legend()
    fig.tight_layout()
    fig.savefig(directory / "regret.png", dpi=160)
    plt.close(fig)
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
