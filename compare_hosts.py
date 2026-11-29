"""Join same-artifact measurements across two physical hosts."""
import argparse
import json
from pathlib import Path

import pandas as pd

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference")
    p.add_argument("target")
    p.add_argument("--output", default="host-comparison.csv")
    args = p.parse_args()
    left, right = Path(args.reference), Path(args.target)
    configs = [json.loads((folder / "config.json").read_text()) for folder in (left, right)]
    if configs[0]["manifest_sha256"] != configs[1]["manifest_sha256"]:
        p.error("Test manifests differ; comparisons must use the same data")
    if configs[0]["test_data_sha256"] != configs[1]["test_data_sha256"]:
        p.error("Test arrays differ")
    a, b = (pd.read_json(folder / "summary.json") for folder in (left, right))
    merged = a.merge(b, on=["name", "model_sha256"], suffixes=("_reference", "_target"))
    if len(merged) != len(a) or len(merged) != len(b):
        p.error("Model artifacts differ; copy trained ONNX artifacts to the target host")
    merged["target_p95_ratio"] = merged.p95_ms_target / merged.p95_ms_reference
    merged[["name", "target_p95_ratio", "accuracy_reference", "accuracy_target", "peak_rss_mib_reference", "peak_rss_mib_target"]].to_csv(args.output, index=False)
    print(args.output)
