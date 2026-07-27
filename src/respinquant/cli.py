"""Small inspection CLI; full calibration is the next implementation milestone."""

from __future__ import annotations

import argparse
import json

from .exaone import build_exaone_plan
from .export import export_w4_rtn_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(prog="respinquant")
    subparsers = parser.add_subparsers(dest="command", required=True)
    plan = subparsers.add_parser("exaone-plan", help="emit EXAONE residual-edge export metadata")
    plan.add_argument("--hidden-size", type=int, default=5120)
    plan.add_argument("--num-hidden-layers", type=int, default=64)
    plan.add_argument("--rank", type=int, default=32)
    quantize = subparsers.add_parser("quantize", help="streaming EXAONE W4 reference export")
    quantize.add_argument("source", help="local Hugging Face safetensors snapshot")
    quantize.add_argument("output", help="output directory for the packed W4 artifact")
    args = parser.parse_args()
    if args.command == "exaone-plan":
        result = build_exaone_plan(args.hidden_size, args.num_hidden_layers, args.rank)
        print(json.dumps(result.export_metadata(), indent=2))
    elif args.command == "quantize":
        print(export_w4_rtn_checkpoint(args.source, args.output))


if __name__ == "__main__":
    main()
