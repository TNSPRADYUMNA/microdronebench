"""Check the consistency and completeness of a finished experiment."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx

from labcore import digest


def audit(folder, minimum_accuracy=0.):
    root = Path(folder)
    config = json.loads((root / "config.json").read_text())
    manifest = json.loads((root / "manifest.json").read_text())
    assert digest(root / "manifest.json") == config["manifest_sha256"], "Manifest fingerprint changed"
    if (root / "test.npz").exists():
        assert digest(root / "test.npz") == config["test_data_sha256"], "Test data changed"
    assert len({r["path"] for r in manifest}) == len(manifest), "Repeated image identifier"
    hashes = {}
    for entry in manifest:
        previous = hashes.setdefault(entry["sha256"], entry["split"])
        assert previous == entry["split"], "Identical bytes crossed split boundaries"
    test_count = sum(r["split"] == "test" for r in manifest)
    rows = json.loads((root / "summary.json").read_text())
    assert len(rows) == 3, "Expected three candidates"
    for row in rows:
        assert row["test_samples"] == test_count
        assert minimum_accuracy <= row["accuracy"] <= 1
        assert row["accuracy"] == row["correct"]/test_count
        assert sum(map(sum, row["confusion_matrix"])) == test_count
        assert sum(np.diag(row["confusion_matrix"])) == row["correct"]
        raw = np.array(row["raw_latency_ms"])
        assert len(raw) == config["rounds"]*config["iterations"]
        assert np.isfinite(raw).all() and (raw > 0).all()
        assert np.isclose(row["p95_ms"], np.quantile(raw, .95))
        model_path = root / (row["name"] + ".onnx")
        if model_path.exists():
            assert digest(model_path) == row["model_sha256"]
            model = onnx.load(str(model_path))
            onnx.checker.check_model(model)
            if row["name"].endswith("int8"):
                assert any(node.op_type == "QuantizeLinear" for node in model.graph.node)
            if row["name"].endswith("fp16"):
                assert any(t.data_type == onnx.TensorProto.FLOAT16 for t in model.graph.initializer)
    print(f"Audit passed: {len(rows)} candidates, {test_count} held-out images; consistent measured outputs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment")
    p.add_argument("--minimum-accuracy", type=float, default=0.)
    args = p.parse_args()
    audit(args.experiment, args.minimum_accuracy)
