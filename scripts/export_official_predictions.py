"""Export predictions using OpenTherm's official data provider and model layout."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from data_provider.data_factory import data_provider
from exp.exp_basic import build_model
from export_trained_predictions import extract_features, load_cases
from utils.tools import load_checkpoint


def load_models(root: Path, name: str, device: str):
    if name == "UNet":
        specs = [("seed", root / f"checkpoints_unet_s{s}/level4_UNet/model.pt") for s in (0, 1, 2)]
    else:
        checkpoint = root / "checkpoints_ufno_s0/level4_UFNO/model.pt"
        specs = [("power_scale", (checkpoint, scale)) for scale in (0.95, 1.0, 1.05)]
    loaded = []
    for kind, value in specs:
        model = build_model(name, 7, 1, 64)
        path = value if kind == "seed" else value[0]
        x_norm, model, y_norm = load_checkpoint(path, model)
        loaded.append((kind, value, x_norm, model.to(device).eval(), y_norm))
    return loaded


def predict(x: torch.Tensor, loaded: list, name: str, device: str, batch_size: int):
    means, stds = [], []
    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            xb = x[start:start + batch_size]
            outputs = []
            for kind, value, x_norm, model, y_norm in loaded:
                xin = xb.clone()
                if kind == "power_scale":
                    xin[..., 0] *= value[1]
                xn = x_norm(xin).to(device)
                if name == "UNet":
                    xn = xn.squeeze(-2).permute(0, 3, 1, 2)
                out = y_norm.inverse(model(xn).cpu())
                outputs.append((out[:, 0] if name == "UNet" else out[..., 0]).numpy())
            stack = np.stack(outputs)
            means.append(stack[1] if name == "UFNO" else stack.mean(axis=0))
            stds.append(stack.std(axis=0))
            print(f"{name}: {min(start + batch_size, len(x))}/{len(x)}", flush=True)
    return np.concatenate(means), np.concatenate(stds)


def run(args) -> None:
    root = args.project_root.resolve()
    device = args.device
    loaded = load_models(root, args.model, device)
    output = {"model": args.model}
    for level in ("level4", "level5"):
        provider_args = SimpleNamespace(
            data=level, root_path=str(root), num_trajectories=-1, verbose=True,
        )
        xtr, ytr, xva, yva, xte, yte = data_provider(provider_args)
        if level == "level4":
            specs = {
                "s4_calibration": (xva, yva, 10800),
                "s4_test": (xte, yte, 12000),
            }
        else:
            specs = {"s5": (xte, yte, 0)}
        for prefix, (xb, yb, start) in specs.items():
            print(f"Exporting {prefix}...", flush=True)
            mean, std = predict(xb, loaded, args.model, device, args.batch_size)
            output[f"{prefix}_mean"] = mean
            output[f"{prefix}_std"] = std
            output[f"{prefix}_truth"] = yb[..., 0].numpy()
            output[f"{prefix}_features"] = extract_features(xb.numpy())
            cases = load_cases(root, level, 15000 if level == "level4" else 5000)
            output[f"{prefix}_case"] = cases[start:start + len(xb)]
            output[f"{prefix}_sample_id"] = np.array(
                [f"{level}-{i}" for i in range(start, start + len(xb))])
        del xtr, ytr, xva, yva, xte, yte
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **output)
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["UNet", "UFNO"], required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=20)
    run(parser.parse_args())
