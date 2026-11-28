"""Command line: ``python -m hqcnn {train,pipeline} --config FILE [--out DIR] [--set key=value ...]``."""
import argparse
import warnings

import yaml

from .config import load_config, resolve_path


def _overrides(pairs) -> dict:
    out = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise SystemExit(f"--set expects key=value, got {pair!r}")
        key, value = pair.split("=", 1)
        out[key.strip()] = yaml.safe_load(value)
    return out


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m hqcnn", description="HQCNN-MNIST v0.1")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "pipeline"):
        p = sub.add_parser(name)
        p.add_argument("--config", default=None, help="YAML config (default: the full protocol)")
        p.add_argument("--out", default=None, help="output directory")
        p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override, e.g. train.epochs=3")
    sub.choices["train"].add_argument("--variant", default="hybrid", choices=["hybrid", "B0", "B1", "B2"])
    sub.choices["train"].add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)
    cfg = load_config(args.config, overrides=_overrides(args.set))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if args.command == "train":
            from .train import train_run

            seed = cfg["seed"] if args.seed is None else args.seed
            out = args.out or resolve_path(cfg["output_dir"]) / cfg["name"] / f"{args.variant}_seed{seed}"
            res = train_run(cfg, args.variant, seed, out)
            print(f"{args.variant} seed {seed}: test accuracy {res['test_accuracy']:.4f} ({res['run_dir']})")
        else:
            from .pipeline import run_pipeline

            out = args.out or resolve_path(cfg["output_dir"]) / cfg["name"]
            run_pipeline(cfg, out, config_path=args.config)


if __name__ == "__main__":
    main()
