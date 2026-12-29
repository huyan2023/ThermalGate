"""Evaluate a trained S1 3D U-Net checkpoint on the fixed test sets."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from train_s1_3dunet import S1Dataset, UNet3D, evaluate


def run(args) -> None:
    root = args.data_root.resolve()
    meta = json.loads((root / "dataset_meta.json").read_text(encoding="utf-8"))
    cases = args.cases or list(meta["cases"])
    dataset = S1Dataset(root, cases, "test", args.size, args.depth,
                        not args.no_case_embedding, args.norm)
    in_channels = 5 + (len(cases) if not args.no_case_embedding else 0)
    model = UNet3D(in_channels=in_channels, base_channels=args.base_channels)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state.get("model", state))
    model.to(args.device).eval()
    stats = meta["global_stats"]
    result = {"checkpoint": str(args.checkpoint), "test": evaluate(
        model, dataset, torch.device(args.device), args.batch_size, stats), "per_case": {}}
    for case in cases:
        case_dataset = S1Dataset(root, cases, "test", args.size, args.depth,
                                 not args.no_case_embedding, args.norm, case_filter=case)
        if len(case_dataset):
            result["per_case"][case] = evaluate(
                model, case_dataset, torch.device(args.device), args.batch_size, stats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", nargs="*", default=None)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--norm", choices=["global", "case"], default="case")
    parser.add_argument("--no-case-embedding", action="store_true")
    run(parser.parse_args())
