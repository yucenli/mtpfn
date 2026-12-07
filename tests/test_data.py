import json
import numpy as np
import pytest
import torch
from mtpfn.data import prepare, load_tasks
from mtpfn.evaluate import acquisition


def test_fcnet_conversion(tmp_path):
    import h5py

    source = tmp_path / "raw"
    source.mkdir()
    with h5py.File(source / "naval.hdf5", "w") as f:
        for batch in [16, 32, 64]:
            config = dict(
                activation_fn_1="relu",
                activation_fn_2="relu",
                lr_schedule="cosine",
                batch_size=batch,
                dropout_1=0.0,
                dropout_2=0.2,
                init_lr=0.01,
                n_units_1=32,
                n_units_2=64,
            )
            f.create_group(json.dumps(config)).create_dataset(
                "valid_loss", data=np.array([[2.0, 1.0], [4.0, 3.0]])
            )
    prepare("fcnet", source, tmp_path / "prepared")
    tasks, names = load_tasks(tmp_path / "prepared")
    assert names == ["naval"]
    assert torch.equal(tasks[0][1], torch.full((3,), -2.0, dtype=torch.float64))
    assert tasks[0][0].shape == (3, 6)


def test_hpobench_conversion_no_label_normalization(tmp_path):
    import pandas as pd, pickle

    source = tmp_path / "lr.pkl"
    rows = pd.DataFrame(
        {
            "alpha": [0.1, 0.2, 0.3],
            "eta0": [0.01, 0.02, 0.03],
            "result": [{"function_value": v} for v in [1.0, 2.0, 3.0]],
        }
    )
    with source.open("wb") as f:
        pickle.dump({53: rows}, f)
    prepare("lr", source, tmp_path / "prepared")
    tasks, _ = load_tasks(tmp_path / "prepared")
    assert torch.equal(
        tasks[0][1], torch.tensor([-1.0, -2.0, -3.0], dtype=torch.float64)
    )


def test_invalid_data(tmp_path):
    np.savez(tmp_path / "bad.npz", x=np.array([[float("nan")], [0.0]]), y=np.ones(2))
    with pytest.raises(ValueError):
        load_tasks(tmp_path)


@pytest.mark.parametrize("baseline", ["gp", "icm", "scaml"])
def test_baseline_acquisition(baseline):
    torch.manual_seed(0)
    x = torch.rand(12, 2, dtype=torch.float64)
    tasks = torch.arange(3).repeat_interleave(4)
    y = torch.sin(x[:, 0] * 5)
    scores = acquisition(baseline, x, y, tasks, torch.rand(5, 2, dtype=torch.float64))
    assert scores.shape == (5,)
    assert torch.isfinite(scores).all()


def test_shared_input_bounds_preserve_cross_task_values():
    from mtpfn.data import scale_inputs

    tables = [
        ("a", np.array([[1e12, 3.0], [2e12, 3.0]]), np.array([100.0, 200.0])),
        ("b", np.array([[2e12, 3.0], [5e12, 3.0]]), np.array([-5.0, 7.0])),
    ]
    scaled, bounds = scale_inputs(tables)
    assert scaled[0][1][1, 0] == scaled[1][1][0, 0]
    assert scaled[0][1][1, 0] == 0.25
    assert np.array_equal(scaled[0][2], tables[0][2])
    assert bounds["constant_features"] == [1]
