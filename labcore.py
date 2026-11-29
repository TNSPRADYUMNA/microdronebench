"""Reproducible CPU vision experiments. No drone performance is simulated."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def split_indices(labels, seed):
    from sklearn.model_selection import train_test_split
    indices = np.arange(len(labels))
    train, held = train_test_split(indices, test_size=.4, stratify=labels, random_state=seed)
    calibration, test = train_test_split(held, test_size=.5, stratify=labels[held], random_state=seed)
    return {"train": train, "calibration": calibration, "test": test}


def prepare_data(folder, seed, limit):
    import cv2
    if folder:
        root = Path(folder).resolve()
        classes = sorted(p.name for p in root.iterdir() if p.is_dir())
        if len(classes) < 2:
            raise ValueError("Expected at least two class folders immediately below --images")
        images, labels, records = [], [], []
        seen = {}
        rng = np.random.default_rng(seed)
        for label, name in enumerate(classes):
            files = sorted(p for p in (root / name).rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
            rng.shuffle(files)
            accepted = 0
            for path in files:
                sha = digest(path)
                if sha in seen:
                    if seen[sha] != label:
                        raise ValueError("Identical image has conflicting labels")
                    continue
                image = cv2.imread(str(path))
                if image is None:
                    raise ValueError(f"Unreadable image: {path}")
                image = cv2.cvtColor(cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                seen[sha] = label
                images.append(image.transpose(2, 0, 1).astype(np.float32) / 255)
                labels.append(label)
                records.append({"path": path.relative_to(root).as_posix(), "sha256": sha})
                accepted += 1
                if limit and accepted >= limit:
                    break
            if accepted < 10:
                raise ValueError(f"Need at least 10 unique images per class: {name}")
        x, y = np.stack(images), np.array(labels, dtype=np.int64)
        metadata = root.parent / "source.json"
        source = "User-supplied ImageFolder"
        if metadata.exists():
            provenance = json.loads(metadata.read_text(encoding="utf-8"))
            source = f"Kaggle {provenance['dataset']} v{provenance['version']}; real EuroSAT RGB satellite imagery"
    else:
        from sklearn.datasets import load_digits
        data = load_digits()
        x = np.stack([cv2.resize(im.astype(np.float32) / 16, (32, 32)) for im in data.images])[:, None]
        y = data.target.astype(np.int64)
        classes = [str(i) for i in data.target_names]
        records = [{"path": f"digits:{i}", "sha256": hashlib.sha256(im.tobytes()).hexdigest()} for i, im in enumerate(x)]
        source = "UCI optical digits via scikit-learn; smoke test only, not aerial imagery"
    split_file = Path(folder).resolve().parent / "split_zhou_EuroSAT.json" if folder else None
    if split_file and split_file.exists():
        # Preserve the train/validation/test membership shipped by this Kaggle mirror.
        supplied = json.loads(split_file.read_text(encoding="utf-8"))
        membership_by_path = {}
        for supplied_name, members in supplied.items():
            mapped = {"train": "train", "val": "calibration", "test": "test"}[supplied_name]
            for relative, _, _ in members:
                if relative in membership_by_path:
                    raise ValueError("Overlapping supplied split")
                membership_by_path[relative] = mapped
        splits = {name: np.array([i for i, record in enumerate(records) if membership_by_path[record['path']] == name], dtype=np.int64)
                  for name in ("train", "calibration", "test")}
        source += "; honors supplied Zhou split (validation used only for calibration)"
    else:
        splits = split_indices(y, seed)
        source += "; seeded stratified 60/20/20 image split"
    if any(set(y[ids]) != set(range(len(classes))) for ids in splits.values()):
        raise ValueError("Every split must contain every class; increase --limit-per-class")
    membership = {int(i): split for split, ids in splits.items() for i in ids}
    manifest = [{**record, "class": classes[int(y[i])], "split": membership[i]} for i, record in enumerate(records)]
    return x, y, splits, classes, manifest, source


def build_model(kind, channels, classes):
    import torch.nn as nn
    if kind == "depthwise":
        layers = [nn.Conv2d(channels, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                  nn.Conv2d(16, 16, 3, padding=1, groups=16), nn.ReLU(),
                  nn.Conv2d(16, 32, 1), nn.ReLU(), nn.MaxPool2d(2)]
        features = 32
    else:
        width = {"tiny": 8, "wide": 24}[kind]
        layers = [nn.Conv2d(channels, width, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                  nn.Conv2d(width, width * 2, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)]
        features = width * 2
    return nn.Sequential(*layers, nn.AvgPool2d(2), nn.Flatten(), nn.Linear(features * 4 * 4, classes))


def train_export(kind, x, y, splits, classes, out, epochs, seed):
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    model = build_model(kind, x.shape[1], len(classes))
    optimizer = torch.optim.Adam(model.parameters(), lr=.002)
    train_x = torch.from_numpy(x[splits["train"]])
    train_y = torch.from_numpy(y[splits["train"]])
    rng = torch.Generator().manual_seed(seed)
    history = []
    for epoch in range(epochs):
        model.train()
        total = 0.
        for ids in torch.randperm(len(train_y), generator=rng).split(64):
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(train_x[ids]), train_y[ids])
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(ids)
        history.append({"epoch": epoch + 1, "train_loss": total / len(train_y)})
    model.eval()
    path = out / f"{kind}-fp32.onnx"
    torch.onnx.export(model, torch.from_numpy(x[:1]), str(path), dynamo=False, opset_version=17,
                      input_names=["image"], output_names=["logits"], dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}})
    import onnx
    onnx.checker.check_model(onnx.load(str(path)))
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    parity = x[splits["calibration"][:16]]
    with torch.inference_mode():
        expected = model(torch.from_numpy(parity)).numpy()
    actual = session.run(None, {"image": parity})[0]
    np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-4)
    save_json(out / f"{kind}-training.json", {"parameters": sum(p.numel() for p in model.parameters()), "history": history,
                                              "export_max_abs_error": float(np.max(np.abs(actual - expected)))})
    return path


def quantize(path, calibration):
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process
    class Reader(CalibrationDataReader):
        def __init__(self):
            self.items = iter({"image": np.ascontiguousarray(im[None])} for im in calibration)
        def get_next(self):
            return next(self.items, None)
    prepared = path.with_name(path.stem + "-prepared.onnx")
    quant_pre_process(str(path), str(prepared))
    target = path.with_name(path.name.replace("fp32", "int8"))
    quantize_static(str(prepared), str(target), Reader(), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8, per_channel=True)
    import onnx
    onnx.checker.check_model(onnx.load(str(target)))
    return target


def wilson(correct, total):
    if total <= 0 or not 0 <= correct <= total:
        raise ValueError("Invalid classification counts")
    z = 1.96
    p = correct / total
    center = (p + z*z/(2*total)) / (1+z*z/total)
    radius = z*np.sqrt(p*(1-p)/total+z*z/(4*total*total)) / (1+z*z/total)
    return [max(0., float(center-radius)), min(1., float(center+radius))]


def pareto_flags(rows):
    return [not any(other["accuracy"] >= row["accuracy"] and other["p95_ms"] <= row["p95_ms"]
                    and other["model_bytes"] <= row["model_bytes"] and
                    (other["accuracy"] > row["accuracy"] or other["p95_ms"] < row["p95_ms"] or other["model_bytes"] < row["model_bytes"])
                    for other in rows) for row in rows]


def run_experiment(mode, args):
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    x, y, splits, classes, manifest, source = prepare_data(args.images, args.seed, args.limit_per_class)
    save_json(out / "manifest.json", manifest)
    save_json(out / "config.json", {**vars(args), "mode": mode, "source": source, "classes": classes,
                                     "split_counts": {k: len(v) for k, v in splits.items()},
                                     "manifest_sha256": digest(out / "manifest.json"), "python": sys.version,
                                     "platform": platform.platform(), "cpu": platform.processor(),
                                     "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                     "scope": "CPU host measurements; no flight, battery, or drone validation"})
    if args.images:
        provenance = Path(args.images).resolve().parent / "source.json"
        if provenance.exists():
            import shutil
            shutil.copy2(provenance, out / "source.json")
    from importlib.metadata import distributions
    versions = "\n".join(sorted(f"{d.metadata['Name']}=={d.version}" for d in distributions()))
    (out / "environment.txt").write_text(versions, encoding="utf-8")
    np.savez(out / "test.npz", x=x[splits["test"]], y=y[splits["test"]])
    config = json.loads((out / "config.json").read_text())
    config["test_data_sha256"] = digest(out / "test.npz")
    save_json(out / "config.json", config)
    kinds = ["tiny", "wide", "depthwise"] if mode == "benchmark" else ["wide"]
    paths = []
    for kind in kinds:
        print(f"Training {kind} on {len(splits['train'])} images", flush=True)
        fp32 = train_export(kind, x, y, splits, classes, out, args.epochs, args.seed)
        paths.append(fp32)
        if mode == "optimize":
            paths.append(quantize(fp32, x[splits["calibration"]]))
            from onnxconverter_common import float16
            import onnx
            half = fp32.with_name(fp32.name.replace("fp32", "fp16"))
            onnx.save(float16.convert_float_to_float16(onnx.load(str(fp32)), keep_io_types=True), str(half))
            paths.append(half)
    rows = []
    for path in paths:
        result = out / (path.stem + "-measurements.json")
        subprocess.run([sys.executable, str(Path(__file__).with_name("worker.py")), "--model", str(path),
                        "--data", str(out / "test.npz"), "--output", str(result), "--rounds", str(args.rounds),
                        "--iterations", str(args.iterations), "--threads", str(args.threads)], check=True, timeout=600)
        row = json.loads(result.read_text())
        row["within_budget"] = (row["p95_ms"] <= args.latency_budget_ms and row["peak_rss_mib"] <= args.memory_budget_mib
                                and row["model_bytes"] <= args.model_budget_kib*1024)
        row["model_sha256"] = digest(path)
        rows.append(row)
    for row, flag in zip(rows, pareto_flags(rows)):
        row["pareto"] = flag
    if mode == "optimize":
        baseline = rows[0]
        for row in rows:
            row["accuracy_change_pp"] = (row["accuracy"]-baseline["accuracy"]) * 100
            row["latency_speedup"] = baseline["p50_ms"] / row["p50_ms"]
            row["size_reduction_percent"] = (1-row["model_bytes"]/baseline["model_bytes"])*100
    save_json(out / "summary.json", rows)
    report(out, rows)
    print(json.dumps([{k: v for k, v in row.items() if k in {"name", "accuracy", "p95_ms", "model_bytes", "within_budget", "latency_speedup"}} for row in rows], indent=2), flush=True)
    print(f"Open {out / 'report.html'}", flush=True)


def report(out, rows):
    import html
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    config = json.loads((out / "config.json").read_text())
    table = pd.DataFrame([{k: v for k, v in row.items() if k not in {"raw_latency_ms", "rounds", "confusion_matrix", "per_class"}} for row in rows])
    table.to_csv(out / "summary.csv", index=False)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    names = [r["name"] for r in rows]
    for ax, key, label in zip(axes, ["accuracy", "p95_ms", "model_bytes"], ["Held-out accuracy", "p95 inference latency (ms)", "ONNX file size (KiB)"]):
        values = [r[key] / (1024 if key == "model_bytes" else 1) for r in rows]
        ax.bar(names, values, color=["#176b78", "#c87430", "#5971ae"][:len(rows)])
        ax.set_ylabel(label)
        ax.tick_params(axis="x", rotation=25)
        if key == "accuracy":
            ax.set_ylim(0, 1)
    fig.suptitle("CPU host experiment — not a drone hardware benchmark")
    fig.savefig(out / "comparison.png", dpi=150)
    plt.close(fig)
    document = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Vision experiment report</title>
    <style>body{{font:16px system-ui;max-width:1250px;margin:40px auto;padding:20px;background:#f5f7f8;color:#152c38}}h1{{font-size:38px}}img{{width:100%}}.scroll{{overflow:auto}}table{{border-collapse:collapse;background:white}}td,th{{padding:12px;border:1px solid #d4dee1;white-space:nowrap}}code{{background:#e6eef0}}a{{color:#176b78}}</style>
    <h1>{'MicroDroneBench' if config['mode']=='benchmark' else 'EdgeFlight'} experiment report</h1>
    <p>{html.escape(config['source'])}</p><p><strong>CPU host measurements. No drone hardware, flight, or battery lifetime claims.</strong></p>
    <p>Train/calibration/test: {html.escape(str(config['split_counts']))}. Seed {config['seed']}. Input preprocessing: resize to 32×32, RGB/255 or digits grayscale/16, NCHW.</p>
    <img src="comparison.png" alt="Comparison of accuracy, latency and file size"><div class="scroll">{table.to_html(index=False, float_format=lambda v: f'{v:.4f}')}</div>
    <p>Timing: batch size 1, CPUExecutionProvider, {config['threads']} intra-op threads, 30 warm-ups, {config['rounds']} rounds × {config['iterations']} timed forwards. Includes Python-to-runtime call overhead; excludes decoding, resizing and network time. Throughput uses measured loop wall time.</p>
    <p>RSS is sampled every 2 ms in each fresh worker and includes Python, runtime, model, test arrays and native libraries. Very short peaks may be missed. CPU utilization is process CPU time divided by timing wall time ×100 (100% = one full core).</p>
    <p>Accuracy Wilson intervals describe test-set sampling uncertainty, not geographic generalization. Image-level splits may share nearby locations. Pareto uses accuracy, p95 latency and file size. Budgets filter measured results; they do not emulate constrained hardware or enforce memory caps.</p>
    <p>Energy is null unless an accessible Linux package RAPL counter is present. RAPL readings include other package activity; they are not total board or drone energy. FP16 CPU execution may promote operations and can be slower.</p>
    <p><a href="summary.json">Raw summary</a> · <a href="manifest.json">Split manifest</a> · <a href="config.json">Configuration</a> · <a href="environment.txt">Package versions</a></p></html>'''
    (out / "report.html").write_text(document, encoding="utf-8")


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--images", help="Directory containing class-name/image.jpg folders; omit for digits smoke test")
    p.add_argument("--output", default="runs/experiment")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--limit-per-class", type=int, default=300)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--iterations", type=int, default=300)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--latency-budget-ms", type=float, default=5)
    p.add_argument("--memory-budget-mib", type=float, default=512)
    p.add_argument("--model-budget-kib", type=float, default=256)
    return p


def validate(args):
    if not 1 <= args.epochs <= 500 or not 1 <= args.rounds <= 100 or not 1 <= args.iterations <= 100000:
        raise ValueError("epochs, rounds and iterations outside supported bounds")
    if not 1 <= args.threads <= 64 or args.limit_per_class < 0:
        raise ValueError("Invalid threads or per-class limit")
    for value in (args.latency_budget_ms, args.memory_budget_mib, args.model_budget_kib):
        if not np.isfinite(value) or value <= 0:
            raise ValueError("Budgets must be positive and finite")
