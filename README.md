# MTPFN

Training code for **Robust Transfer for Bayesian Optimization with Prior-Data Fitted Networks** ([paper](https://openreview.net/forum?id=Ge3wbgb2Vi)).

## Install

Use a dedicated Python environment and run from the repository root. The pinned dependencies were tested with Python 3.14.2 and PyTorch 2.9.1 with CUDA 12.8:

```bash
python -m pip install -r requirements.txt -e .
```

## Train the main model

Training data are generated on the fly; no dataset download is needed.

```bash
mtpfn train --config configs/train/main.json \
  --device cuda --output-dir outputs/main
```

Use a fresh output directory for each run. Add `--seed 1` to change the training seed.

The [main configuration](configs/train/main.json) uses 23 attention layers, embedding width 512, four heads, and batch size 16. It trains on 50 million synthetic datasets over 3,125,000 optimizer steps with AdamW and a cosine learning-rate schedule. Feature counts are sampled from one through seven; the unrelated-source probability is 0.2. Inputs use unit-cube scaling, and output normalization is disabled.

For a short setup check:

```bash
mtpfn train --config configs/train/smoke.json \
  --device cuda --output-dir outputs/smoke
```

Use `--device cpu` for a CPU smoke run. On a cluster, run training in an allocated compute job.

## Saved outputs

- `checkpoint.pt`: model configuration, predictive-distribution borders, weights, optimizer state, and step count. Saved every 1,024 steps and at completion for the main configuration.
- `config.json`: resolved training settings.
- `metrics.jsonl`: step losses, learning rates, and dataset counts.
- `provenance.json`: code revision, environment, device, and seed.

## License

This distribution is licensed under [AGPL-3.0](licenses/AGPL-3.0.txt), including the adapted [ScaML-GP](https://github.com/boschresearch/Scalable-Meta-Learning-with-Gaussian-Processes) baseline. The PFNs bar-distribution code retains its [Apache 2.0 license and attribution](licenses/Apache-2.0-PFNs.txt).
