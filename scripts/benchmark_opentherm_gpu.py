"""Benchmark OpenTherm UNet/UFNO training speed on a CUDA GPU.

Run inside the OpenTherm repository:
    python benchmark_opentherm_gpu.py --data-root datasets --models UNet UFNO
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import time
from pathlib import Path

import h5py
import numpy as np
import torch

from exp.exp_basic import MODEL_ZOO
from exp.exp_operator import _model_out_for_loss, _to_model, _to_model_y


def load_batch(root: Path, batch_size: int):
    with h5py.File(root / "level4_steady" / "input.mat", "r") as fi, \
            h5py.File(root / "level4_steady" / "output.mat", "r") as fo:
        x = np.asarray(fi["data"][:batch_size], dtype=np.float32)
        y = np.asarray(fo["data"][:batch_size], dtype=np.float32)
    x = x.transpose(0, 3, 4, 2, 1)  # B,Y,X,Z,P
    y = y.transpose(0, 2, 3, 1)  # B,Y,X,Z
    return torch.from_numpy(x), torch.from_numpy(y)


def build_model(name: str, p: int, z: int):
    module_name, kwargs = MODEL_ZOO[name]["build"](p, z, 64)
    module_name, class_name = module_name.split(":")
    module = importlib.import_module(module_name)
    return getattr(module, class_name)(**kwargs)


def benchmark(name: str, x: torch.Tensor, y: torch.Tensor, steps: int, epochs: int,
              train_samples: int = 10800) -> dict:
    device = torch.device("cuda")
    model = build_model(name, x.shape[-1], x.shape[-2]).to(device)
    model.train()
    x = _to_model(x.to(device), name)
    y = _to_model_y(y.to(device), name)
    recipe = MODEL_ZOO[name]
    optimizer = torch.optim.Adam(
        model.parameters(), lr=recipe["lr"], weight_decay=recipe["weight_decay"],
        **({"foreach": False} if "foreach" in recipe else {}))

    def step():
        optimizer.zero_grad(set_to_none=True)
        pred = model(x)
        loss = torch.nn.functional.mse_loss(_model_out_for_loss(pred, name), y)
        loss.backward()
        optimizer.step()
        return float(loss)

    for _ in range(2):
        step()
    torch.cuda.synchronize()
    started = time.perf_counter()
    losses = [step() for _ in range(steps)]
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    sec_per_step = elapsed / steps
    steps_per_epoch = math.ceil(train_samples / x.shape[0])
    epoch_seconds = sec_per_step * steps_per_epoch
    return {
        "model": name,
        "batch_size": int(x.shape[0]),
        "timed_steps": steps,
        "seconds_per_step": sec_per_step,
        "steps_per_epoch": steps_per_epoch,
        "estimated_epoch_seconds": epoch_seconds,
        "estimated_100_epoch_seconds": epoch_seconds * epochs,
        "estimated_100_epoch_hours": epoch_seconds * epochs / 3600,
        "estimated_3_seed_hours": epoch_seconds * epochs * 3 / 3600,
        "last_loss": losses[-1],
        "parameters": sum(p.numel() for p in model.parameters()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("datasets"))
    parser.add_argument("--models", nargs="+", default=["UNet", "UFNO"], choices=["UNet", "UFNO"])
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("gpu_benchmark.json"))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this benchmark.")
    torch.backends.cudnn.benchmark = True
    x, y = load_batch(args.data_root, args.batch_size)
    report = {
        "gpu": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "vram_gb": torch.cuda.get_device_properties(0).total_memory / 1024**3,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "results": [],
    }
    for name in args.models:
        print(f"Benchmarking {name}...", flush=True)
        result = benchmark(name, x, y, args.steps, args.epochs)
        report["results"].append(result)
        print(json.dumps(result, indent=2), flush=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
