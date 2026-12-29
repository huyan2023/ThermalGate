"""Resource-efficient combined fine-tuning for the S1 3D U-Net baseline."""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from train_s1_3dunet import S1Dataset, UNet3D, evaluate


class FineTuneDataset(S1Dataset):
    def __init__(self, *args, hs_oc_top_weight: float = 2.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.hs_oc_top_weight = hs_oc_top_weight

    def __getitem__(self, index: int):
        x, y = super().__getitem__(index)
        case = self.records[index][0]
        layer_weight = np.ones(self.depth, dtype=np.float32)
        if case.startswith("HS_OC") and self.depth > 2:
            layer_weight[2] = self.hs_oc_top_weight
        return x, y, torch.from_numpy(layer_weight).float(), case


def per_sample_components(pred, target, mask, topk_ratio: float):
    pred, target, mask = pred[:, 0], target[:, 0], mask[:, 0]
    b, d, h, w = pred.shape
    valid = mask > 0
    mse_layer = (((pred - target) ** 2) * mask).sum(dim=(2, 3)) / mask.sum(dim=(2, 3)).clamp_min(1)
    l1_layer = (torch.abs(pred - target) * mask).sum(dim=(2, 3)) / mask.sum(dim=(2, 3)).clamp_min(1)
    base = mse_layer + 0.2 * l1_layer
    hotspot = torch.zeros(b, device=pred.device)
    for i in range(b):
        values = pred[i][valid[i]]
        reference = target[i][valid[i]]
        k = max(1, int(values.numel() * topk_ratio))
        idx = torch.topk(reference, k).indices
        hotspot[i] = (values[idx] - reference[idx]).abs().mean()
    grad = torch.zeros(b, device=pred.device)
    for dim in (1, 2, 3):
        if pred.shape[dim] <= 1:
            continue
        p_slice = [slice(None)] * 4
        t_slice = [slice(None)] * 4
        m_slice = [slice(None)] * 4
        p_slice[dim] = slice(1, None)
        t_slice[dim] = slice(1, None)
        m_slice[dim] = slice(1, None)
        p2_slice = [slice(None)] * 4
        t2_slice = [slice(None)] * 4
        m2_slice = [slice(None)] * 4
        p2_slice[dim] = slice(None, -1)
        t2_slice[dim] = slice(None, -1)
        m2_slice[dim] = slice(None, -1)
        pair_mask = mask[tuple(m_slice)] * mask[tuple(m2_slice)]
        diff = (pred[tuple(p_slice)] - pred[tuple(p2_slice)]) - (target[tuple(t_slice)] - target[tuple(t2_slice)])
        grad = grad + (diff ** 2 * pair_mask).sum(dim=(1, 2, 3)) / pair_mask.sum(dim=(1, 2, 3)).clamp_min(1)
    return base, hotspot, grad / 3.0


def combined_loss(pred, target, mask, layer_weight, topk_ratio, hotspot_weight,
                  gradient_weight, hard_ratio, hard_extra=2.0):
    base, hotspot, grad = per_sample_components(pred, target, mask, topk_ratio)
    valid_layers = (mask[:, 0].sum(dim=(2, 3)) > 0).sum(dim=1).clamp_min(1)
    per_sample = (base * layer_weight).sum(dim=1) / valid_layers
    per_sample = per_sample + hotspot_weight * hotspot + gradient_weight * grad
    if hard_ratio > 0:
        k = max(1, int(len(per_sample) * hard_ratio))
        hard_idx = torch.topk(per_sample.detach(), k).indices
        sample_weight = torch.ones_like(per_sample)
        sample_weight[hard_idx] = hard_extra
        per_sample = per_sample * sample_weight
    return per_sample.mean()


def run(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    root = args.data_root.resolve()
    all_cases = list(json.loads((root / "dataset_meta.json").read_text())["cases"])
    train_cases = args.cases or all_cases
    train_dataset = FineTuneDataset(root, all_cases, "train", 64, 4, True, "case",
                                    hs_oc_top_weight=args.hs_oc_top_weight)
    if args.cases:
        train_dataset.records = [r for r in train_dataset.records if r[0] in train_cases]
    if args.gentle:
        hsoc_records = [r for r in train_dataset.records if r[0].startswith("HS_OC")]
        train_dataset.records = train_dataset.records + hsoc_records * args.hsoc_repeat
    full_val = S1Dataset(root, all_cases, "val", 64, 4, True, "case")
    rng = np.random.default_rng(args.seed)
    val_idx = np.sort(rng.choice(len(full_val), size=min(args.val_limit, len(full_val)), replace=False))
    val_dataset = torch.utils.data.Subset(full_val, val_idx.tolist())
    test_dataset = S1Dataset(root, all_cases, "test", 64, 4, True, "case")
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                                               num_workers=args.workers, pin_memory=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                                             num_workers=args.workers)
    device = torch.device(args.device)
    model = UNet3D(in_channels=13, base_channels=args.base_channels)
    state = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state.get("model", state))
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    if args.gentle:
        stages = [("gentle_hsoc", 5, 8.0e-6, 1.0, 0.005, 0.05, 1.5, 0.0)]
    elif args.targeted:
        stages = [("hsoc_targeted", 20, 3.0e-5, 2.0, 0.001, 0.20, 3.0, 0.3)]
    else:
        stages = [
            ("recover", 10, 1.0e-5, 0.0, 0.01, 0.0, 1.0, 0.0),
            ("stabilize", 10, 5.0e-5, 0.5, 0.005, 0.02, 1.0, 0.0),
            ("hotspot", 10, 2.0e-5, 1.0, 0.005, 0.05, 1.5, 0.0),
            ("cooldown", 5, 1.0e-5, 1.0, 0.005, 0.05, 1.5, 0.0),
        ]
    args.output.mkdir(parents=True, exist_ok=True)
    start_epoch = 1
    best_score = math.inf
    history = []
    if args.resume and args.resume.exists():
        state = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start_epoch = state["epoch"] + 1
        best_score = state.get("best_score", best_score)
        history = state.get("history", [])
    stats = json.loads((root / "dataset_meta.json").read_text())["global_stats"]
    global_epoch = 0
    stop_training = False
    for stage_name, stage_epochs, lr, hotspot_weight, topk_ratio, grad_weight, layer_weight, hard_ratio in stages:
        if global_epoch >= start_epoch - 1:
            for _ in range(stage_epochs):
                if global_epoch < start_epoch - 1:
                    global_epoch += 1
                    continue
                epoch = global_epoch + 1
                for group in optimizer.param_groups:
                    group["lr"] = lr
                model.train()
                t0 = time.time()
                total = 0.0
                seen = 0
                for step, (xb, yb, lw, _) in enumerate(train_loader):
                    if args.max_steps and step >= args.max_steps:
                        break
                    xb, yb, lw = xb.to(device), yb.to(device), lw.to(device)
                    mask = xb[:, 4:5]
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                        pred = model(xb)
                        loss = combined_loss(pred, yb, mask, lw, topk_ratio, hotspot_weight,
                                             grad_weight, hard_ratio)
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    total += float(loss.item()) * xb.shape[0]
                    seen += xb.shape[0]
                train_loss = total / max(seen, 1)
                val_loss = run_epoch(model, val_loader, device)
                metrics = evaluate(model, val_dataset, device, args.batch_size, stats)
                score = metrics["MAE"] + 0.5 * metrics["ETmax"] + 0.2 * metrics["Top50"] + 0.1 * metrics["P95_MAE"]
                history.append({"epoch": epoch, "stage": stage_name, "train_loss": train_loss,
                                "val_loss": val_loss, "lr": lr, "metrics": metrics,
                                "composite_score": score, "seconds": time.time() - t0})
                print(f"epoch {epoch}/{sum(s[1] for s in stages)} stage={stage_name} train={train_loss:.6f} val={val_loss:.6f} "
                      f"MAE={metrics['MAE']:.4f} ETmax={metrics['ETmax']:.4f} score={score:.4f}", flush=True)
                if score < best_score:
                    best_score = score
                    torch.save(model.state_dict(), args.output / "best_model.pt")
                torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                            "scaler": scaler.state_dict(), "epoch": epoch, "best_score": best_score,
                            "history": history, "args": vars(args)}, args.output / "resume.pt")
                (args.output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
                global_epoch += 1
                if args.max_epochs and epoch >= args.max_epochs:
                    stop_training = True
                    break
        if stop_training:
            break
    if args.skip_final_eval:
        print("Skipped final evaluation", flush=True)
        return
    model.load_state_dict(torch.load(args.output / "best_model.pt", map_location=device, weights_only=False))
    test_metrics = evaluate(model, test_dataset, device, args.batch_size, stats)
    per_case = {}
    for case in all_cases:
        case_data = S1Dataset(root, all_cases, "test", 64, 4, True, "case", case_filter=case)
        if len(case_data):
            per_case[case] = evaluate(model, case_data, device, args.batch_size, stats)
    serializable_args = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    result = {"args": serializable_args, "best_score": best_score, "test": test_metrics, "per_case": per_case}
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


def run_epoch(model, loader, device):
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                pred = model(xb)
                loss = F.mse_loss(pred, yb)
            total += float(loss.item()) * xb.shape[0]
            count += xb.shape[0]
    return total / max(count, 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", nargs="*", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=800)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--max-epochs", type=int, default=0)
    parser.add_argument("--skip-final-eval", action="store_true")
    parser.add_argument("--targeted", action="store_true")
    parser.add_argument("--gentle", action="store_true")
    parser.add_argument("--hsoc-repeat", type=int, default=2)
    parser.add_argument("--hs-oc-top-weight", type=float, default=2.0)
    parser.add_argument("--resume", type=Path, default=None)
    run(parser.parse_args())
