"""Command line entry points; --help does not import scientific dependencies."""

import argparse, json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="MTPFN training and main-result Bayesian optimization"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ["train", "evaluate"]:
        p = sub.add_parser(name)
        p.add_argument("--config", type=Path, required=True)
        p.add_argument("--output-dir", type=Path, required=True)
        p.add_argument("--device", default="cpu")
        p.add_argument("--seed", type=int)
        if name == "evaluate":
            p.add_argument("--checkpoint", type=Path)
            p.add_argument("--data-dir", type=Path)
    p = sub.add_parser("prepare")
    p.add_argument(
        "--benchmark", choices=["fcnet", "rf", "lr", "svm", "xgb", "nn"], required=True
    )
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p = sub.add_parser("plot")
    p.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.command in ["train", "evaluate"]:
        config = json.loads(args.config.read_text())
        if args.seed is not None:
            config["seed"] = args.seed
        if args.command == "train":
            from .train import train

            print(train(config, args.output_dir, args.device))
        else:
            from .evaluate import evaluate

            evaluate(
                config, args.output_dir, args.checkpoint, args.data_dir, args.device
            )
    elif args.command == "prepare":
        from .data import prepare

        prepare(args.benchmark, args.source, args.output_dir)
    else:
        from .evaluate import plot

        plot(args.run_dir)


if __name__ == "__main__":
    main()
