"""Unify OpenTherm S1 steady-state datasets into a common 3D thermal schema."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F

CASES = [
    "HS_SC_refine1", "HS_SC_refine2", "HS_QC_refine1", "HS_QC_refine2",
    "HS_OC_refine1", "HS_OC_refine2", "IND_8C", "IND_32C",
]
SCHEMA_VERSION = "s1-3d-v1"


def resize_fields(array: np.ndarray, size: int) -> np.ndarray:
    tensor = torch.from_numpy(np.asarray(array, dtype=np.float32))
    b, layers, h, w = tensor.shape
    resized = F.interpolate(
        tensor.reshape(b * layers, 1, h, w), size=(size, size),
        mode="bilinear", align_corners=False,
    )
    return resized.reshape(b, layers, size, size).numpy()


def split_indices(n: int) -> np.ndarray:
    if n == 5000:
        return np.array(["train"] * 3600 + ["val"] * 400 + ["test"] * 1000)
    if n == 1000:
        return np.array(["train"] * 800 + ["val"] * 100 + ["test"] * 100)
    raise ValueError(f"unexpected sample count {n}")


def prepare_case(source: Path, output: Path, case: str, case_id: int,
                 size: int, depth: int, chunk_size: int) -> dict:
    input_path = source / case / "input.mat"
    output_path = source / case / "output.mat"
    if not input_path.exists() or not output_path.exists():
        raise FileNotFoundError(f"missing {input_path} or {output_path}")
    with h5py.File(input_path, "r") as handle:
        n = handle["data"].shape[0]
        raw_shape = tuple(handle["data"].shape)
    splits = split_indices(n)
    out_dir = output / case
    out_dir.mkdir(parents=True, exist_ok=True)
    power = np.lib.format.open_memmap(
        out_dir / "power.npy", mode="w+", dtype=np.float32, shape=(n, depth, size, size))
    temperature = np.lib.format.open_memmap(
        out_dir / "temperature.npy", mode="w+", dtype=np.float32, shape=(n, depth, size, size))
    layer_mask = np.zeros((n, depth), dtype=np.float16)
    z = np.zeros((n, depth), dtype=np.float16)
    with h5py.File(input_path, "r") as fin, h5py.File(output_path, "r") as fout:
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            xb = np.asarray(fin["data"][start:end], dtype=np.float32)
            yb = np.asarray(fout["data"][start:end], dtype=np.float32)
            if xb.ndim != 5 or yb.ndim != 4:
                raise ValueError(f"{case}: unexpected shapes {xb.shape}, {yb.shape}")
            b, channels, layers, h, w = xb.shape
            if channels < 1:
                raise ValueError(f"{case}: missing power channel")
            valid = min(layers, depth)
            power[start:end, :valid] = resize_fields(xb[:, 0:1, :, :, :][:, 0], size)[:, :valid]
            temperature[start:end, :valid] = resize_fields(yb, size)[:, :valid]
            layer_mask[start:end, :valid] = 1.0
            z[start:end, :valid] = (np.arange(valid, dtype=np.float32) + 0.5) / valid
            if start % (chunk_size * 10) == 0:
                print(f"{case}: {end}/{n}", flush=True)
    power.flush()
    temperature.flush()
    np.save(out_dir / "layer_mask.npy", layer_mask)
    np.save(out_dir / "z.npy", z)
    np.save(out_dir / "case_id.npy", np.full(n, case_id, dtype=np.int16))
    np.save(out_dir / "split.npy", splits)
    train_mask = splits == "train"
    train_power = power[train_mask]
    train_temperature = temperature[train_mask]
    valid = layer_mask[train_mask] > 0
    power_values = train_power[valid].astype(np.float32)
    temperature_values = train_temperature[valid].astype(np.float32)
    meta = {
        "case": case,
        "case_id": case_id,
        "raw_input_shape": list(raw_shape),
        "raw_output_shape": [n, raw_shape[2], raw_shape[3], raw_shape[4]],
        "samples": n,
        "canonical_shape": [size, size, depth],
        "splits": {name: int((splits == name).sum()) for name in ("train", "val", "test")},
        "power_train_mean": float(power_values.mean()),
        "power_train_std": float(power_values.std() + 1e-6),
        "temperature_train_mean": float(temperature_values.mean()),
        "temperature_train_std": float(temperature_values.std() + 1e-6),
        "schema_version": SCHEMA_VERSION,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def run(args) -> None:
    source = args.source.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    cases = args.cases or CASES
    metadata = {"schema_version": SCHEMA_VERSION, "target_size": args.size,
                "target_depth": args.depth, "cases": {}}
    for case_id, case in enumerate(CASES):
        if case not in cases:
            continue
        print(f"Preparing {case}...", flush=True)
        metadata["cases"][case] = prepare_case(
            source, output, case, case_id, args.size, args.depth, args.chunk_size)
    p_sum = p_sq = t_sum = t_sq = 0.0
    count = 0
    for case in metadata["cases"]:
        case_dir = output / case
        split = np.load(case_dir / "split.npy")
        train_idx = split == "train"
        power_array = np.load(case_dir / "power.npy", mmap_mode="r")
        temp_array = np.load(case_dir / "temperature.npy", mmap_mode="r")
        mask_array = np.load(case_dir / "layer_mask.npy")
        for start in range(0, len(power_array), 256):
            end = min(start + 256, len(power_array))
            selected = train_idx[start:end]
            if not selected.any():
                continue
            valid = (mask_array[start:end][selected] > 0)[:, :, None, None]
            p_raw = power_array[start:end][selected].astype(np.float32)
            t_raw = temp_array[start:end][selected].astype(np.float32)
            valid = np.broadcast_to(valid, p_raw.shape)
            p_chunk = p_raw[valid]
            t_chunk = t_raw[valid]
            p_sum += float(p_chunk.sum())
            p_sq += float((p_chunk ** 2).sum())
            t_sum += float(t_chunk.sum())
            t_sq += float((t_chunk ** 2).sum())
            count += p_chunk.size
    if count:
        p_mean = p_sum / count
        t_mean = t_sum / count
        metadata["global_stats"] = {
            "power_mean": p_mean,
            "power_std": float(np.sqrt(max(p_sq / count - p_mean ** 2, 0)) + 1e-6),
            "temperature_mean": t_mean,
            "temperature_std": float(np.sqrt(max(t_sq / count - t_mean ** 2, 0)) + 1e-6),
        }
    (output / "dataset_meta.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved unified dataset to {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--cases", nargs="*", default=None)
    run(parser.parse_args())
