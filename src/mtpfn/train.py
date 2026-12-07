"""Train MTPFN on samples from the multi-task prior."""

import json, math, random, subprocess, os
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from .model import MTPFN, load_checkpoint
from .prior import sample, normalize_context


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train(config, output_dir, device="cpu", initialize=None):
    from .config import validate

    validate(config, "train")
    config = dict(config)
    out = Path(output_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty run directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "README.md").write_text(
        "# Training run\n\nStatus: running. Settings: config.json. Runtime: provenance.json.\n"
    )
    seed_all(config["seed"])
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    (out / "provenance.json").write_text(
        json.dumps(
            {
                "revision": revision,
                "device": str(device),
                "torch": torch.__version__,
                "seed": config["seed"],
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "started_utc": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
        )
        + "\n"
    )
    # Calibrate the bar distribution in batches to bound memory use.
    calibration = []
    for _ in range(config["calibration_batches"]):
        x, y, tasks = sample(config, config["batch_size"], device)
        context = config["seq_len"] // 2
        calibrated = (
            normalize_context(y, tasks, context)
            if config.get("normalization", "none") == "context"
            else y
        )
        calibration.append(calibrated[context:].flatten())
    values = torch.cat(calibration)
    borders = torch.quantile(
        values, torch.linspace(0, 1, config["num_bars"] + 1, device=device)
    )
    if (borders.diff() <= 0).any():
        raise ValueError("Degenerate calibration; increase calibration_batches")
    model = MTPFN(config, borders).to(device)
    if initialize:
        pretrained = load_checkpoint(initialize, device)
        model.load_state_dict(pretrained.state_dict(), strict=True)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
    )
    steps = config["steps"]
    warmup = min(config["warmup_steps"], max(0, steps - 1))

    def schedule(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    with (out / "metrics.jsonl").open("w") as log:
        for step in range(steps):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            x, y, tasks = sample(config, config["batch_size"], device)
            split = int(torch.randint(1, config["seq_len"], ()).item())
            if config.get("normalization", "none") == "context":
                y = normalize_context(y, tasks, split)
            logits = model(x, tasks, y[:split], split)
            loss = model.criterion(logits, y[split:]).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            metric = {
                "step": step + 1,
                "datasets_seen": (step + 1) * config["batch_size"],
                "loss": loss.item(),
                "lr": optimizer.param_groups[0]["lr"],
            }
            log.write(json.dumps(metric) + "\n")
            log.flush()
            if (step + 1) % config["checkpoint_every"] == 0 or step + 1 == steps:
                payload = {
                    "format_version": 1,
                    "config": config,
                    "state_dict": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": step + 1,
                }
                torch.save(payload, out / "checkpoint.tmp")
                (out / "checkpoint.tmp").replace(out / "checkpoint.pt")
    (out / "README.md").write_text(
        "# Training run\n\nStatus: complete. Settings: config.json. Runtime: provenance.json. Losses: metrics.jsonl. Weights and optimizer: checkpoint.pt.\n"
    )
    return out / "checkpoint.pt"
