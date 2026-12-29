"""Export official OpenTherm UNet/UFNO predictions to a unified NPZ cache."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch


def to_model_layout(raw: np.ndarray) -> np.ndarray:
    if raw.ndim != 5:
        raise ValueError(f"expected 5D input, got {raw.shape}")
    if raw.shape[1] == 7:
        return raw.transpose(0, 4, 3, 2, 1)
    if raw.shape[-1] == 7:
        return raw.transpose(0, 3, 2, 1, 4)
    raise ValueError(f"unsupported input layout: {raw.shape}")


def extract_features(inputs: np.ndarray) -> np.ndarray:
    power = inputs[..., 0].mean(axis=3)
    occupied = power > 0
    count = occupied.sum(axis=(1, 2)).astype(np.float32) + 1.0
    yy, xx = np.mgrid[0:inputs.shape[1], 0:inputs.shape[2]]
    weight = power * occupied
    total = weight.sum(axis=(1, 2)) + 1e-6
    cx = (weight * xx).sum(axis=(1, 2)) / total
    cy = (weight * yy).sum(axis=(1, 2)) / total
    sx = np.sqrt((weight * (xx - cx[:, None, None]) ** 2).sum(axis=(1, 2)) / total)
    sy = np.sqrt((weight * (yy - cy[:, None, None]) ** 2).sum(axis=(1, 2)) / total)
    ambient = inputs[..., 4].mean(axis=(1, 2, 3))
    h = inputs[..., 5].mean(axis=(1, 2, 3))
    rconv = inputs[..., 6].mean(axis=(1, 2, 3))
    conductivity = inputs[..., 3].mean(axis=(1, 2, 3))
    return np.stack([
        power.max(axis=(1, 2)), np.log1p(count), np.log1p(total),
        cx, cy, sx, sy, conductivity, ambient, np.log(np.maximum(h, 1e-6)), rconv,
        inputs[..., 1].mean(axis=(1, 2, 3)), inputs[..., 2].mean(axis=(1, 2, 3)),
    ], axis=1).astype(np.float32)


def load_truth(path: Path, indices: np.ndarray) -> np.ndarray:
    with h5py.File(path, "r") as handle:
        return np.asarray(handle["data"][indices], dtype=np.float32).transpose(0, 2, 3, 1)[..., 0]


def load_features(path: Path, indices: np.ndarray, chunk_size: int = 500) -> np.ndarray:
    result = []
    with h5py.File(path, "r") as handle:
        data = handle["data"]
        for start in range(0, len(indices), chunk_size):
            idx = indices[start:start + chunk_size]
            xb = to_model_layout(np.asarray(data[idx], dtype=np.float32))
            result.append(extract_features(xb))
    return np.concatenate(result)


def load_cases(data_root: Path, level: str, count: int) -> np.ndarray:
    manifest = data_root / f"{level}_steady" / "manifest.json"
    if manifest.exists():
        records = json.loads(manifest.read_text(encoding="utf-8"))
        return np.array([str(r["case"]) for r in records])
    return np.array([f"case-{i % 10 + 1}" for i in range(count)])


def build_model(opentherm_root: Path, name: str):
    sys.path.insert(0, str(opentherm_root))
    if name == "UNet":
        from model.UNet import UNet
        return UNet(in_channels=7, out_channels=1)
    if name == "UFNO":
        from model.UFNO import Net3d
        return Net3d(10, 10, 1, 36, 7)
    raise ValueError(name)


def predict_indices(opentherm_root: Path, checkpoint_root: Path, model_name: str,
                    input_path: Path, indices: np.ndarray, device: str,
                    batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    from utils.tools import load_checkpoint
    if model_name == "UNet":
        paths = [checkpoint_root / f"checkpoints_unet_s{s}" / "level4_UNet" / "model.pt" for s in [0, 1, 2]]
        modes = [("seed", p) for p in paths]
    else:
        paths = [checkpoint_root / "checkpoints_ufno_s0" / "level4_UFNO" / "model.pt"]
        modes = [("power_scale", (p, scale)) for p in paths for scale in (0.95, 1.0, 1.05)]
    loaded = []
    for kind, value in modes:
        model = build_model(opentherm_root, model_name)
        path = value if kind == "seed" else value[0]
        x_norm, model, y_norm = load_checkpoint(path, model)
        loaded.append((kind, value, x_norm, model.to(device).eval(), y_norm))
    means = []
    with h5py.File(input_path, "r") as handle:
        data = handle["data"]
        for start in range(0, len(indices), batch_size):
            idx = indices[start:start + batch_size]
            xb = to_model_layout(np.asarray(data[idx], dtype=np.float32))
            outputs = []
            for kind, value, x_norm, model, y_norm in loaded:
                x = torch.from_numpy(xb.copy())
                if kind == "power_scale":
                    x[:, :, :, 0] *= value[1]
                x = x_norm(x)
                x = x.to(device)
                if model_name == "UNet":
                    x = x.squeeze(-2).permute(0, 3, 1, 2)
                with torch.inference_mode():
                    out = model(x).cpu()
                    out = y_norm.inverse(out)
                if model_name == "UNet":
                    out = out[:, 0]
                else:
                    out = out[..., 0]
                outputs.append(out.cpu().numpy())
            stack = np.stack(outputs)
            if model_name == "UFNO":
                means.append(stack[1])
            else:
                means.append(stack.mean(axis=0))
            if start == 0:
                stds = [stack.std(axis=0)]
            else:
                stds.append(stack.std(axis=0))
            print(f"{model_name}: {min(start + batch_size, len(indices))}/{len(indices)}", flush=True)
    return np.concatenate(means), np.concatenate(stds)


def run(args) -> None:
    opentherm_root = args.opentherm_root.resolve()
    checkpoint_root = args.checkpoints.resolve()
    data_root = args.data_root.resolve()
    output = {"model": args.model}
    specs = {
        "s4_calibration": ("level4", np.arange(10800, 12000)),
        "s4_test": ("level4", np.arange(12000, 15000)),
        "s5": ("level5", np.arange(5000)),
    }
    for prefix, (level, indices) in specs.items():
        print(f"Exporting {prefix}...", flush=True)
        input_path = data_root / f"{level}_steady" / "input.mat"
        truth_path = data_root / f"{level}_steady" / "output.mat"
        mean, std = predict_indices(opentherm_root, checkpoint_root, args.model, input_path,
                                    indices, args.device, args.batch_size)
        output[f"{prefix}_mean"] = mean
        output[f"{prefix}_std"] = std
        output[f"{prefix}_truth"] = load_truth(truth_path, indices)
        output[f"{prefix}_features"] = load_features(input_path, indices)
        output[f"{prefix}_case"] = load_cases(data_root, level, 15000 if level == "level4" else 5000)[indices]
        output[f"{prefix}_sample_id"] = np.array([f"{level}-{i}" for i in indices])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **output)
    print(f"Saved {args.output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["UNet", "UFNO"], required=True)
    parser.add_argument("--opentherm-root", type=Path, default=Path("OpenTherm"))
    parser.add_argument("--checkpoints", type=Path, default=Path("trained_checkpoints"))
    parser.add_argument("--data-root", type=Path, default=Path("OpenTherm/datasets"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
