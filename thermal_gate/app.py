"""Dependency-free web UI and API for the ThermalGate demo."""
from __future__ import annotations

import argparse
import copy
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from .core import (RFFEnsemble, ExperimentResult, ThermalSample, make_synthetic_dataset,
                   result_to_dict, run_experiment, save_report)

ROOT = Path(__file__).resolve().parent
INDEX = (ROOT / "index.html").read_bytes()


def execute_demo(budget_fraction: float = 0.15, feedback: bool = True) -> list[ExperimentResult]:
    if not 0 <= budget_fraction <= 0.8:
        raise ValueError("budget must be between 0 and 0.8")
    data = make_synthetic_dataset()
    base_model = RFFEnsemble().fit(data["train"])
    oracle = lambda samples: np.stack([s.truth for s in samples])
    results = []
    for strategy in ("none", "random", "risk"):
        model = copy.deepcopy(base_model)
        results.append(run_experiment(
            data["test"], model, oracle, strategy=strategy,
            budget_fraction=budget_fraction, feedback=feedback,
            train_samples=data["train"], calibration_samples=data["calibration"],
        ))
    save_report(ROOT / "last_report.json", results)
    return results


class Handler(BaseHTTPRequestHandler):
    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            self._send(200, INDEX, "text/html; charset=utf-8")
            return
        if parsed.path == "/api/health":
            self._send(200, b'{"status":"ok","mode":"synthetic-demo"}', "application/json")
            return
        if parsed.path == "/api/run":
            try:
                query = parse_qs(parsed.query)
                budget = float(query.get("budget", ["0.15"])[0])
                feedback = query.get("feedback", ["1"])[0] not in ("0", "false")
                results = execute_demo(budget, feedback)
                data = make_synthetic_dataset()
                payload = {
                    "budget_fraction": budget,
                    "feedback": feedback,
                    "results": [result_to_dict(r, data["test"]) for r in results],
                    "dataset": {"train": len(data["train"]), "calibration": len(data["calibration"]),
                                "test": len(data["test"]), "source_packages": 6, "target_packages": 2},
                }
                self._send(200, json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8")
            except (ValueError, RuntimeError) as exc:
                self._send(400, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
            return
        self._send(404, b"Not found", "text/plain; charset=utf-8")

    def log_message(self, fmt: str, *args) -> None:
        print(f"[ThermalGate] {self.address_string()} - {fmt % args}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the ThermalGate demo")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"ThermalGate demo: http://{args.host}:{args.port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
