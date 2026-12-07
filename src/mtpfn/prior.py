"""Robust isotropic ICM prior (paper Algorithm A.1)."""

import torch


def covariance(
    x, tasks, task_covariance, lengthscale, unrelated=None, independent_scales=None
):
    """Construct the observed-point covariance; independent tasks form separate blocks."""
    d2 = torch.cdist(x / lengthscale, x / lengthscale).square()
    k = torch.exp(-0.5 * d2) * task_covariance[tasks[:, None], tasks[None, :]]
    for task in [] if unrelated is None else unrelated:
        mask = tasks == task
        k[mask, :] = 0
        k[:, mask] = 0
        block = torch.exp(
            -0.5
            * torch.cdist(
                x[mask] / independent_scales[task], x[mask] / independent_scales[task]
            ).square()
        )
        indices = mask.nonzero().flatten()
        k[indices[:, None], indices[None, :]] = block
    return k


def sample(config, batch_size, device="cpu"):
    """Return sequence-first x, y, task IDs. Shared task layout permits batched attention."""
    n, d, t = config["seq_len"], config["num_features"], config["num_tasks"]
    if config.get("sample_num_features", False):
        d = int(torch.randint(1, d + 1, ()).item())
    p = config["uncorr_prob"]
    if not 0 <= p <= 1 or t < 1 or n < 2:
        raise ValueError("Invalid prior dimensions or unrelated-task probability")
    alpha = torch.full((t,), float(config.get("task_alpha", 2.0)), device=device)
    proportions = torch.distributions.Dirichlet(alpha).sample()
    tasks = torch.multinomial(proportions, n, replacement=True)
    xs, ys = [], []
    for _ in range(batch_size):
        x = torch.rand(n, d, device=device)
        if t == 1:
            task_cov = torch.ones(1, 1, device=device)
        else:
            chol = torch.distributions.LKJCholesky(
                t, torch.tensor(1.0, device=device)
            ).sample()
            task_cov = chol @ chol.T
        scales = torch.distributions.Gamma(
            torch.tensor(3.0, device=device), torch.tensor(6.0, device=device)
        ).sample((t,))
        unrelated = (torch.rand(t - 1, device=device) < p).nonzero().flatten() + 1
        k = covariance(x, tasks, task_cov, scales[0], unrelated, scales)
        # Numerical jitter, not observation noise in Algorithm A.1.
        jitter = config.get("jitter", 1e-5)
        chol = torch.linalg.cholesky(k + jitter * torch.eye(n, device=device))
        y = chol @ torch.randn(n, device=device)
        xs.append(x)
        ys.append(y)
    return torch.stack(xs, 1), torch.stack(ys, 1), tasks[:, None].expand(n, batch_size)


def normalize_context(y, tasks, context_length):
    """Fit per-task statistics only on context; unseen tasks retain identity transform."""
    result = y.clone()
    for b in range(y.shape[1]):
        for task in tasks[:, b].unique():
            context = y[:context_length, b][tasks[:context_length, b] == task]
            if context.numel() == 0:
                continue
            mean = context.mean()
            scale = context.std(correction=0).clamp_min(1.0)
            mask = tasks[:, b] == task
            result[mask, b] = (y[mask, b] - mean) / scale
    return result
