"""Train and evaluate a 3D U-Net baseline on unified OpenTherm S1 data."""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, 3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(1, out_channels)
        self.conv2 = nn.Conv3d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(1, out_channels)
        self.skip = nn.Conv3d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        x = F.silu(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))
        return F.silu(x + residual)


class UNet3D(nn.Module):
    def __init__(self, in_channels: int = 13, out_channels: int = 1,
                 base_channels: int = 16):
        super().__init__()
        channels = [base_channels, base_channels * 2, base_channels * 4, base_channels * 8]
        self.encoders = nn.ModuleList()
        current = in_channels
        for channel in channels:
            self.encoders.append(ResBlock3D(current, channel))
            current = channel
        self.pool = nn.MaxPool3d(2, ceil_mode=True)
        self.bottleneck = ResBlock3D(current, current * 2)
        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        reverse = list(reversed(channels))
        current = current * 2
        for channel in reverse:
            self.upconvs.append(nn.ConvTranspose3d(current, channel, 2, stride=2))
            self.decoders.append(ResBlock3D(channel * 2, channel))
            current = channel
        self.head = nn.Conv3d(current, out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for index, encoder in enumerate(self.encoders):
            x = encoder(x)
            skips.append(x)
            if index < len(self.encoders) - 1:
                x = self.pool(x)
        x = self.bottleneck(x)
        for upconv, decoder, skip in zip(self.upconvs, self.decoders, reversed(skips)):
            x = upconv(x)
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
            x = decoder(torch.cat([x, skip], dim=1))
        return self.head(x)


class S1Dataset(torch.utils.data.Dataset):
    def __init__(self, root: Path, cases: list[str], split: str, size: int = 64,
                 depth: int = 4, use_case_embedding: bool = True,
                 norm: str = "global", case_filter: str | None = None):
        self.root = root
        self.cases = cases
        self.split = split
        self.size = size
        self.depth = depth
        self.use_case_embedding = use_case_embedding
        self.norm = norm
        self.meta = json.loads((root / "dataset_meta.json").read_text(encoding="utf-8"))
        self.records = []
        self.arrays = {}
        for case in cases:
            if case_filter is not None and case != case_filter:
                continue
            case_dir = root / case
            self.arrays[case] = {
                name: np.load(case_dir / f"{name}.npy", mmap_mode="r")
                for name in ("power", "temperature", "layer_mask", "z")
            }
            splits = np.load(case_dir / "split.npy")
            indices = np.flatnonzero(splits == split)
            case_meta = json.loads((case_dir / "meta.json").read_text(encoding="utf-8"))
            for index in indices:
                self.records.append((case, int(index), case_meta))
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        self.x = (xx / max(size - 1, 1) * 2 - 1).astype(np.float32)
        self.y = (yy / max(size - 1, 1) * 2 - 1).astype(np.float32)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        case, sample_index, case_meta = self.records[index]
        case_dir = self.root / case
        arrays = self.arrays[case]
        power = np.asarray(arrays["power"][sample_index], dtype=np.float32)
        temperature = np.asarray(arrays["temperature"][sample_index], dtype=np.float32)
        mask = np.asarray(arrays["layer_mask"][sample_index], dtype=np.float32)
        z = np.asarray(arrays["z"][sample_index], dtype=np.float32)
        power_stats = self.meta.get("global_stats", {}) if self.norm == "global" else case_meta
        temp_stats = self.meta.get("global_stats", {})
        power = (power - power_stats.get("power_mean", power_stats.get("power_train_mean", 0))) / power_stats.get(
            "power_std", power_stats.get("power_train_std", 1))
        target = (temperature - temp_stats.get("temperature_mean", temp_stats.get("temperature_train_mean", 0))) / temp_stats.get(
            "temperature_std", temp_stats.get("temperature_train_std", 1))
        channels = [power, np.broadcast_to(self.x, power.shape), np.broadcast_to(self.y, power.shape),
                    np.broadcast_to(z[:, None, None], power.shape), np.broadcast_to(mask[:, None, None], power.shape)]
        if self.use_case_embedding:
            case_vector = np.zeros(len(self.cases), dtype=np.float32)
            case_vector[self.cases.index(case)] = 1.0
            for value in case_vector:
                channels.append(np.broadcast_to(value, power.shape))
        return torch.from_numpy(np.stack(channels)).float(), torch.from_numpy(target[None]).float()


def temperature_metrics(pred: np.ndarray, truth: np.ndarray, mask: np.ndarray | None = None) -> dict:
    if mask is None:
        error = pred - truth
        mae = np.abs(error).mean(axis=(1, 2, 3))
        maxae = np.abs(error).max(axis=(1, 2, 3))
        etmax = np.abs(pred.max(axis=(1, 2, 3)) - truth.max(axis=(1, 2, 3)))
    else:
        mae, maxae, etmax = [], [], []
        for p, t, m in zip(pred, truth, mask):
            valid = m > 0
            pv, tv = p[valid], t[valid]
            mae.append(np.abs(pv - tv).mean())
            maxae.append(np.abs(pv - tv).max())
            etmax.append(abs(pv.max() - tv.max()))
        mae, maxae, etmax = np.array(mae), np.array(maxae), np.array(etmax)
    top50 = []
    for i, (p, t) in enumerate(zip(pred, truth)):
        values = p.ravel()
        reference = t.ravel()
        if mask is not None:
            valid = mask[i].ravel() > 0
            values, reference = values[valid], reference[valid]
        idx = np.argpartition(reference, -min(50, reference.size))[-min(50, reference.size):]
        top50.append(np.abs(values[idx] - reference[idx]).mean())
    if mask is None:
        rmse = float(np.sqrt((error ** 2).mean()))
    else:
        squared_sum = 0.0
        valid_count = 0
        for p, t, m in zip(pred, truth, mask):
            valid = m > 0
            squared_sum += float(np.sum((p[valid] - t[valid]) ** 2))
            valid_count += int(valid.sum())
        rmse = float(np.sqrt(squared_sum / max(valid_count, 1)))
    return {
        "MAE": float(mae.mean()), "RMSE": rmse,
        "MaxAE": float(maxae.max()), "P95_MAE": float(np.quantile(mae, 0.95)),
        "ETmax": float(etmax.mean()), "Top50": float(np.mean(top50)),
    }


def loss_function(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    if mask is None:
        mse = F.mse_loss(pred, target)
        l1 = F.l1_loss(pred, target)
        flat_target = target.flatten(1)
    else:
        weights = mask[:, None]
        mse = (((pred - target) ** 2) * weights).sum() / weights.sum().clamp_min(1)
        l1 = (torch.abs(pred - target) * weights).sum() / weights.sum().clamp_min(1)
        flat_target = target.flatten(1).masked_fill(~(mask.flatten(1) > 0), float("-inf"))
    flat_pred = pred.flatten(1)
    k = max(1, int(flat_target.shape[1] * 0.01))
    idx = torch.topk(flat_target, k, dim=1).indices
    hotspot = (flat_pred.gather(1, idx) - flat_target.gather(1, idx)).abs().mean()
    return mse + 0.2 * l1 + 0.5 * hotspot


def run_epoch(model, loader, device, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    total = 0.0
    count = 0
    for xb, yb in loader:
        xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                pred = model(xb)
                loss = loss_function(pred, yb, xb[:, 4:5])
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                pred = model(xb)
                loss = loss_function(pred, yb, xb[:, 4:5])
        total += float(loss.item()) * xb.shape[0]
        count += xb.shape[0]
    return total / max(count, 1)


def evaluate(model, dataset, device, batch_size: int, stats: dict):
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()
    predictions = []
    targets = []
    masks = []
    with torch.no_grad():
        for xb, yb in loader:
            masks.append(xb[:, 4].numpy())
            xb = xb.to(device)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                pred = model(xb)
            predictions.append(pred.float().cpu().numpy()[:, 0])
            targets.append(yb.float().cpu().numpy()[:, 0])
    pred = np.concatenate(predictions)
    target = np.concatenate(targets)
    mask = np.concatenate(masks)
    pred = pred * stats["temperature_std"] + stats["temperature_mean"]
    target = target * stats["temperature_std"] + stats["temperature_mean"]
    return temperature_metrics(pred, target, mask)


def run(args) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    root = args.data_root.resolve()
    cases = args.cases or list(json.loads((root / "dataset_meta.json").read_text())["cases"])
    train_dataset = S1Dataset(root, cases, "train", args.size, args.depth, not args.no_case_embedding, args.norm)
    val_dataset = S1Dataset(root, cases, "val", args.size, args.depth, not args.no_case_embedding, args.norm)
    test_dataset = S1Dataset(root, cases, "test", args.size, args.depth, not args.no_case_embedding, args.norm)
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
        pin_memory=True, drop_last=False)
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    device = torch.device(args.device)
    in_channels = 5 + (len(cases) if not args.no_case_embedding else 0)
    model = UNet3D(in_channels=in_channels, base_channels=args.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    args.output.mkdir(parents=True, exist_ok=True)
    start_epoch = 1
    best_val = math.inf
    history = []
    if args.resume and args.resume.exists():
        state = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch = state["epoch"] + 1
        best_val = state.get("best_val", best_val)
        history = state.get("history", [])
    stats = json.loads((root / "dataset_meta.json").read_text())["global_stats"]
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        train_loss = run_epoch(model, train_loader, device, optimizer, scaler)
        scheduler.step()
        val_loss = run_epoch(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "lr": optimizer.param_groups[0]["lr"], "seconds": time.time() - t0})
        print(f"epoch {epoch}/{args.epochs} train={train_loss:.6f} val={val_loss:.6f} "
              f"lr={optimizer.param_groups[0]['lr']:.2e}", flush=True)
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), args.output / "best_model.pt")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch, "best_val": best_val, "history": history,
                    "args": vars(args)}, args.output / "resume.pt")
        (args.output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    model.load_state_dict(torch.load(args.output / "best_model.pt", map_location=device))
    test_metrics = evaluate(model, test_dataset, device, args.batch_size, stats)
    per_case = {}
    for case in cases:
        case_test = S1Dataset(root, cases, "test", args.size, args.depth,
                              not args.no_case_embedding, args.norm, case_filter=case)
        if len(case_test):
            per_case[case] = evaluate(model, case_test, device, args.batch_size, stats)
    result = {"args": vars(args), "test": test_metrics, "per_case": per_case,
              "best_val_loss": best_val, "parameters": sum(p.numel() for p in model.parameters())}
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", nargs="*", default=None)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--norm", choices=["global", "case"], default="case")
    parser.add_argument("--no-case-embedding", action="store_true")
    parser.add_argument("--resume", type=Path, default=None)
    run(parser.parse_args())
