"""Fresh-process ONNX CPU measurements. Training frameworks are not imported."""
import argparse
import json
from pathlib import Path
import threading
import time

import numpy as np
import onnxruntime as ort
import psutil
from sklearn.metrics import classification_report, confusion_matrix

from labcore import save_json, wilson


def rapl():
    root = Path("/sys/class/powercap")
    counters = sorted(root.glob("intel-rapl:[0-9]/energy_uj"))
    if not counters:
        return None
    try:
        return [(str(p), int(p.read_text()), int(p.with_name("max_energy_range_uj").read_text())) for p in counters]
    except (OSError, ValueError):
        return None


def energy_delta(before, after):
    if before is None or after is None or [r[0] for r in before] != [r[0] for r in after]:
        return None
    return sum((end[1]-start[1]) % start[2] for start, end in zip(before, after)) / 1e6


def measure(args):
    process = psutil.Process()
    peak = [process.memory_info().rss]
    stop = threading.Event()
    def sample():
        while not stop.wait(.002):
            peak[0] = max(peak[0], process.memory_info().rss)
    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    try:
        options = ort.SessionOptions()
        options.intra_op_num_threads = args.threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        session = ort.InferenceSession(args.model, options, providers=["CPUExecutionProvider"])
        data = np.load(args.data, allow_pickle=False)
        x, y = data["x"], data["y"]
        if not len(y):
            raise ValueError("Empty test set")
        predictions = np.array([session.run(None, {"image": im[None]})[0].argmax() for im in x])
        # Prebuild inputs so indexing/contiguity conversion is excluded from forward timings.
        inputs = [{"image": np.ascontiguousarray(im[None])} for im in x]
        for i in range(30):
            session.run(None, inputs[i % len(inputs)])
        records = []
        latencies = []
        for repeat in range(args.rounds):
            before = rapl()
            cpu_start = sum(process.cpu_times()[:2])
            start = time.perf_counter_ns()
            elapsed = []
            for i in range(args.iterations):
                begin = time.perf_counter_ns()
                session.run(None, inputs[i % len(inputs)])
                elapsed.append((time.perf_counter_ns()-begin)/1e6)
            duration = (time.perf_counter_ns()-start)/1e9
            cpu_seconds = sum(process.cpu_times()[:2])-cpu_start
            after = rapl()
            joules = energy_delta(before, after)
            records.append({"round": repeat, "wall_seconds": duration, "throughput_fps": args.iterations/duration,
                            "cpu_percent": cpu_seconds/duration*100, "package_energy_j": joules,
                            "package_j_per_inference": None if joules is None else joules/args.iterations})
            latencies.extend(elapsed)
        peak[0] = max(peak[0], process.memory_info().rss)
        correct = int((predictions == y).sum())
        result = {"name": Path(args.model).stem, "accuracy": correct/len(y), "correct": correct, "test_samples": len(y),
                  "accuracy_95ci": wilson(correct, len(y)), "p50_ms": float(np.median(latencies)),
                  "p95_ms": float(np.quantile(latencies, .95)), "p99_ms": float(np.quantile(latencies, .99)),
                  "throughput_fps": args.iterations*args.rounds/sum(r["wall_seconds"] for r in records),
                  "peak_rss_mib": peak[0]/1024**2, "model_bytes": Path(args.model).stat().st_size,
                  "runtime": ort.__version__, "provider": session.get_providers(), "threads": args.threads,
                  "raw_latency_ms": latencies, "rounds": records,
                  "confusion_matrix": confusion_matrix(y, predictions).tolist(),
                  "per_class": classification_report(y, predictions, output_dict=True, zero_division=0)}
        save_json(args.output, result)
    finally:
        stop.set()
        thread.join(timeout=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--iterations", type=int, default=300)
    p.add_argument("--threads", type=int, default=1)
    args = p.parse_args()
    if min(args.rounds, args.iterations, args.threads) < 1:
        p.error("Counts must be positive")
    measure(args)
