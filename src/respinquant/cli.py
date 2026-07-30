"""Small inspection CLI; full calibration is the next implementation milestone."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .exaone import build_exaone_plan
from .export import export_w4_rtn_checkpoint
from .paper_llama.benchmark import run_paper_llama_benchmark
from .paper_llama.calibrate import PaperCalibrationConfig


def _wikitext_batches(tokenizer, *, split: str, segments: int, sequence_length: int):
    from datasets import load_dataset

    rows = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    text = "\n".join(row for row in rows["text"] if row.strip())
    ids = tokenizer(text, return_tensors="pt").input_ids[0]
    available = min(segments, ids.numel() // sequence_length)
    return [ids[index * sequence_length:(index + 1) * sequence_length].unsqueeze(0) for index in range(available)]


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
    paper = subparsers.add_parser("paper-benchmark", help="run the LLaMA paper-path W4 reference ablations")
    paper.add_argument("model", help="Hugging Face model ID or local snapshot; requires approved model access")
    paper.add_argument("output", help="JSON report path")
    paper.add_argument("--segments", type=int, default=32)
    paper.add_argument("--calibration-segments", type=int, default=800)
    paper.add_argument("--sequence-length", type=int, default=2048)
    paper.add_argument("--steps", type=int, default=100)
    paper.add_argument("--learning-rate", type=float, default=15.0)
    paper.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.command == "exaone-plan":
        result = build_exaone_plan(args.hidden_size, args.num_hidden_layers, args.rank)
        print(json.dumps(result.export_metadata(), indent=2))
    elif args.command == "quantize":
        print(export_w4_rtn_checkpoint(args.source, args.output))
    elif args.command == "paper-benchmark":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype="auto").to(args.device).eval()
        batches = _wikitext_batches(
            tokenizer, split="test", segments=args.segments, sequence_length=args.sequence_length
        )
        calibration_batches = _wikitext_batches(
            tokenizer, split="train", segments=args.calibration_segments, sequence_length=args.sequence_length
        )
        report = run_paper_llama_benchmark(
            model,
            batches,
            calibration_batches=calibration_batches,
            calibration_config=PaperCalibrationConfig(steps=args.steps, learning_rate=args.learning_rate),
        )
        report["model"] = args.model
        report["split"] = "wikitext-2-raw-v1:test"
        Path(args.output).write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
