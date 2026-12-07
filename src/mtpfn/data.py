"""Portable benchmark tables: one numeric NPZ per task, with x and maximized y."""

import json
from pathlib import Path
import numpy as np
import torch


def load_tasks(directory):
    files = sorted(Path(directory).glob("*.npz"))
    if not files:
        raise FileNotFoundError(
            f"No prepared task .npz files in {directory}; run mtpfn prepare"
        )
    tasks = []
    for file in files:
        with np.load(file, allow_pickle=False) as saved:
            x = torch.as_tensor(saved["x"], dtype=torch.float64)
            y = torch.as_tensor(saved["y"], dtype=torch.float64).reshape(-1)
        if (
            x.ndim != 2
            or len(x) != len(y)
            or len(x) < 2
            or not torch.isfinite(x).all()
            or not torch.isfinite(y).all()
        ):
            raise ValueError(f"Invalid finite x/y table: {file}")
        if not ((x >= 0) & (x <= 1)).all():
            raise ValueError(f"Inputs must lie in [0,1]: {file}")
        tasks.append((x, y))
    if len({x.shape[1] for x, y in tasks}) != 1:
        raise ValueError("All tasks must have the same feature space")
    return tasks, [f.stem for f in files]


def prepare(kind, source, destination):
    """Convert benchmark files to per-task arrays."""
    import pickle

    out = Path(destination)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    source = Path(source)
    prepared = []
    if kind == "fcnet":
        import h5py

        for file in sorted(source.glob("*.hdf5")):
            xs = []
            ys = []
            with h5py.File(file, "r") as data:
                for config_text, record in data.items():
                    cfg = json.loads(config_text)
                    if (
                        cfg["activation_fn_1"] != "relu"
                        or cfg["activation_fn_2"] != "relu"
                        or cfg["lr_schedule"] != "cosine"
                    ):
                        continue
                    xs.append(
                        [
                            cfg[k]
                            for k in [
                                "batch_size",
                                "dropout_1",
                                "dropout_2",
                                "init_lr",
                                "n_units_1",
                                "n_units_2",
                            ]
                        ]
                    )
                    ys.append(-float(np.mean(record["valid_loss"][()][:, -1])))
            x = np.asarray(xs, dtype=float)
            if not len(x):
                raise ValueError(f"No matching configurations: {file}")
            x[:, [0, 3, 4, 5]] = np.log(x[:, [0, 3, 4, 5]])
            prepared.append((file.stem, x, np.asarray(ys)))
    else:
        # The source repository's supplied task dictionaries use pandas dataframes.
        # Only load user-selected trusted pickle files.
        from .hpobench import get_torch_format_hpobench

        with source.open("rb") as stream:
            tables = pickle.load(stream)
        for key, table in tables.items():
            x, y, _, _ = get_torch_format_hpobench(
                table, [], 99, kind, normalize_x=False
            )
            prepared.append((str(key), x.numpy(), y.numpy().reshape(-1)))
    if not prepared:
        raise ValueError("No benchmark tasks found")
    # Fit a shared feature transform on the known candidate domain, never on labels.
    prepared, bounds = scale_inputs(prepared)
    out.mkdir(parents=True, exist_ok=True)
    (out / "input_transform.json").write_text(
        json.dumps(
            {
                "benchmark": kind,
                "stage": "after benchmark-specific log transforms",
                **bounds,
            },
            indent=2,
        )
        + "\n"
    )
    for name, x, y in prepared:
        if Path(name).name != name:
            raise ValueError("Invalid task identifier")
        np.savez_compressed(out / f"{name}.npz", x=x, y=y)
    (out / "provenance.json").write_text(
        json.dumps(
            {
                "kind": kind,
                "source": str(source.resolve()),
                "objective": "maximize (negative validation loss)",
                "tasks": len(prepared),
            },
            indent=2,
        )
        + "\n"
    )
    load_tasks(out)


def scale_inputs(tables):
    """Use shared bounds across tasks; constant features map to zero."""
    if not tables:
        raise ValueError("No input tables")
    xs = [np.asarray(x, dtype=np.float64) for _, x, _ in tables]
    if any(x.ndim != 2 or len(x) == 0 or not np.isfinite(x).all() for x in xs):
        raise ValueError(
            "Input transforms require finite nonempty matrices; check positive log-transform columns"
        )
    if len({x.shape[1] for x in xs}) != 1:
        raise ValueError("Inconsistent feature dimensions")
    lower = np.min(np.stack([x.min(0) for x in xs]), 0)
    upper = np.max(np.stack([x.max(0) for x in xs]), 0)
    width = upper - lower
    if not np.isfinite(width).all():
        raise ValueError(
            "Feature range overflows float64; apply a domain transform first"
        )
    width = np.where(width > 0, width, 1.0)
    return [(name, (x - lower) / width, y) for (name, _, y), x in zip(tables, xs)], {
        "lower": lower.tolist(),
        "upper": upper.tolist(),
        "constant_features": np.flatnonzero(upper == lower).tolist(),
    }
