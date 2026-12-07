"""Validate executable settings before allocating models or creating run files."""

import math


def validate(config, kind):
    if config.get("normalization", "none") not in {"none", "context"}:
        raise ValueError("normalization must be none or context")
    positive = (
        [
            "num_features",
            "num_tasks",
            "seq_len",
            "emsize",
            "nhid",
            "n_layers",
            "nhead",
            "num_bars",
            "batch_size",
            "calibration_batches",
            "steps",
            "checkpoint_every",
        ]
        if kind == "train"
        else ["num_tasks", "n_target", "n_source", "trials", "bo_iters"]
    )
    for key in positive:
        if type(config.get(key)) is not int or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if type(config.get("seed")) is not int or config["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    if kind == "train":
        if config["emsize"] % config["nhead"]:
            raise ValueError("emsize must be divisible by nhead")
        if config["seq_len"] < 2 or config["num_bars"] < 2:
            raise ValueError("Sequence and bar counts must be at least two")
        if not 0 <= config["uncorr_prob"] <= 1:
            raise ValueError("uncorr_prob must be in [0,1]")
        if not math.isfinite(config["lr"]) or config["lr"] <= 0:
            raise ValueError("lr must be finite and positive")
    else:
        if not config["baselines"] or len(set(config["baselines"])) != len(
            config["baselines"]
        ):
            raise ValueError("Choose distinct baseline names")
        if set(config["baselines"]) - {"mtpfn", "gp", "icm", "scaml", "random"}:
            raise ValueError("Unknown baseline")
        if (
            config["benchmark"] == "synthetic"
            and not 0 <= config.get("unrelated_tasks", 0) < config["num_tasks"]
        ):
            raise ValueError("Invalid unrelated task count")
