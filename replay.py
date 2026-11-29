"""Rerun saved ONNX artifacts on a real target CPU without retraining."""
import argparse
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

from labcore import digest, pareto_flags, report, save_json

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment", help="Copied experiment folder containing ONNX models and test.npz")
    p.add_argument("--output", required=True)
    p.add_argument("--threads", type=int, default=1)
    args = p.parse_args()
    if not 1 <= args.threads <= 64:
        p.error("threads must be 1–64")
    source, out = Path(args.experiment).resolve(), Path(args.output).resolve()
    config = json.loads((source / "config.json").read_text())
    if digest(source / "manifest.json") != config["manifest_sha256"]:
        p.error("Manifest checksum mismatch")
    if digest(source / "test.npz") != config["test_data_sha256"]:
        p.error("Test array checksum mismatch")
    original = json.loads((source / "summary.json").read_text())
    for row in original:
        if digest(source / (row["name"] + ".onnx")) != row["model_sha256"]:
            p.error("Model checksum mismatch")
    out.mkdir(parents=True, exist_ok=False)
    for name in ("manifest.json", "test.npz", "source.json"):
        if (source / name).exists():
            shutil.copy2(source / name, out / name)
    from importlib.metadata import distributions
    (out / "environment.txt").write_text("\n".join(sorted(f"{d.metadata['Name']}=={d.version}" for d in distributions())), encoding="utf-8")
    config.update(platform=platform.platform(), cpu=platform.processor(), threads=args.threads,
                  replay_of=str(source), python=sys.version, output=str(out),
                  utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    save_json(out / "config.json", config)
    rows = []
    for original_row in original:
        name = original_row["name"]
        shutil.copy2(source / (name + ".onnx"), out / (name + ".onnx"))
        result = out / (name + "-measurements.json")
        subprocess.run([sys.executable, str(Path(__file__).with_name("worker.py")), "--model", str(out / (name + ".onnx")),
                        "--data", str(out / "test.npz"), "--output", str(result), "--rounds", str(config["rounds"]),
                        "--iterations", str(config["iterations"]), "--threads", str(args.threads)], check=True, timeout=600)
        row = json.loads(result.read_text())
        row["model_sha256"] = original_row["model_sha256"]
        row["within_budget"] = (row["p95_ms"] <= config["latency_budget_ms"] and row["peak_rss_mib"] <= config["memory_budget_mib"]
                                and row["model_bytes"] <= config["model_budget_kib"]*1024)
        rows.append(row)
    for row, flag in zip(rows, pareto_flags(rows)):
        row["pareto"] = flag
    if config["mode"] == "optimize":
        baseline = rows[0]
        for row in rows:
            row["accuracy_change_pp"] = (row["accuracy"]-baseline["accuracy"])*100
            row["latency_speedup"] = baseline["p50_ms"]/row["p50_ms"]
            row["size_reduction_percent"] = (1-row["model_bytes"]/baseline["model_bytes"])*100
    save_json(out / "summary.json", rows)
    report(out, rows)
    print(out / "report.html")
