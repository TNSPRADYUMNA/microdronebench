# MicroDroneBench

**Repeatable CPU benchmarking for compact vision models intended for later edge-device evaluation.** Train three architectures on the same real-image split, export ONNX artifacts, and compare accuracy, latency, throughput, process memory and model size against explicit deployment budgets.

This repository is a working experimental framework, not a drone autopilot. The included measured study uses real **EuroSAT RGB satellite imagery from Kaggle**. Satellite land-cover classification is a vision workload for comparing inference implementations; it does not validate obstacle avoidance, drone navigation or flight safety.

## Workflow

```mermaid
flowchart LR
    A[Kaggle EuroSAT RGB] --> B[Checksum and duplicate checks]
    B --> C[Preserved train / validation / test split]
    C --> D[Train tiny, wide and depthwise CNNs]
    D --> E[Export and check ONNX parity]
    E --> F[Fresh CPU worker per model]
    F --> G[Raw timings, accuracy and memory]
    G --> H[Budget screening and Pareto report]
```

## Run on Windows without Docker

Install Python 3.11 or use `uv` as below. Run every command inside this repository folder. Initial installation needs internet access; CPU PyTorch is the largest dependency. No API keys are required by the public Kaggle download tested here.

```powershell
uv python install 3.11
uv venv --python 3.11 .venv
$env:UV_HTTP_TIMEOUT = "600"
uv pip install --python .venv/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
```

Download real images, then run the study:

```powershell
.\.venv\Scripts\python.exe fetch_data.py
.\.venv\Scripts\python.exe run.py --images data/eurosat/2750 --limit-per-class 600 --epochs 30 --output runs/eurosat
Start-Process runs/eurosat/report.html
```

`fetch_data.py` prints the image root. If a mirror changes its layout, use that printed directory. The downloader checks a pinned version-1 archive SHA-256, validates ZIP paths and retains source metadata. If Kaggle requires browser sign-in, download version 1 from [the dataset page](https://www.kaggle.com/datasets/lmnhnht125/eurosat) and run `python fetch_data.py --archive path/to/download.zip`.

For a fast, download-free data smoke test, omit `--images`:

```powershell
.\.venv\Scripts\python.exe run.py --epochs 5 --output runs/smoke
```

That uses real UCI optical digit images bundled with scikit-learn. It only tests the pipeline and is never reported as aerial-image performance. Output folders must be new, preventing accidental replacement of results.

Linux/macOS: `python3.11 -m venv .venv`, activate it, install CPU PyTorch and `requirements.txt`, then use `python` for the same commands. Optional container: `docker build -t microdronebench .` then `docker run --rm -v "${PWD}/runs:/lab/runs" microdronebench`. The container command runs the digits smoke workload by default. Docker is not required for normal use.

## What is compared

| Candidate | Architecture | Purpose |
| --- | --- | --- |
| tiny-fp32 | Two convolutions, widths 8 and 16 | Small conventional baseline |
| wide-fp32 | Two convolutions, widths 24 and 48 | Higher-capacity baseline |
| depthwise-fp32 | Stem convolution, depthwise + pointwise block | Parameter-efficient alternative |

All use 32×32 inputs, pooling and a linear classifier. Training uses Adam, fixed epoch counts, seed 17 and one CPU thread. Models are trained from scratch. No checkpoint is chosen on the test set. Calibration images are used for export parity checks, while reported accuracy uses the held-out test set.

Screen a deployment envelope with `--latency-budget-ms 5 --memory-budget-mib 512 --model-budget-kib 256`. `within_budget` is a filter on measured values. It does not enforce OS resource limits, simulate a slower processor or claim feasibility on a drone. Pareto candidates are non-dominated in accuracy, p95 latency and ONNX file size.

## Reports and measurement definitions

- `report.html` and `comparison.png`: readable comparison, methodology and scope.
- `summary.csv` / `summary.json`: accuracy, Wilson 95% intervals, latency quantiles, throughput, RSS, artifact hashes and budget decisions.
- `*-measurements.json`: all timed samples, per-round wall time/CPU utilization, confusion matrix and per-class precision/recall/F1.
- `manifest.json`: selected relative filenames, image SHA-256, class and split. It permits overlap audits without redistributing images.
- `config.json`, `environment.txt`, `source.json`: exact invocation, host, dependency versions and dataset provenance.
- ONNX files and `test.npz`: local artifacts for replay on another CPU. They remain in ignored `runs/`, not the Git repository.

Inference timing is batch-one ONNX Runtime CPU forward execution after 30 warm-ups, three rounds of 300 calls by default. It excludes image decoding, resizing, camera capture and network transport. Throughput is completed calls / measured loop wall time. RSS is sampled every 2 ms in each fresh worker and includes interpreter, runtime, data and libraries; short peaks may be missed. All candidates receive the same data and thread configuration.

Energy is read only when Linux package RAPL counters are accessible. Otherwise fields are JSON `null`. Package energy includes unrelated CPU package activity, may miss multiple wraps in very long rounds, and is not battery, total-board, or per-drone energy. No watts are invented from CPU utilization.

## Real target-device validation

Copy a complete local experiment folder, including `test.npz` and ONNX models, to the target CPU. Install compatible dependencies and run:

```sh
python replay.py runs/eurosat --output runs/target --threads 1
python compare_hosts.py runs/eurosat runs/target --output host-comparison.csv
```

Replay validates artifact and manifest hashes, reruns the same held-out images without training, and regenerates the report. Host comparison refuses mismatched artifacts or manifests. This completes a host-to-hardware *workflow*, but an actual drone/ARM run has not been performed for the published study.

## Data and limitations

Source: [Kaggle lmnhnht125/eurosat, version 1](https://www.kaggle.com/datasets/lmnhnht125/eurosat). Original: Patrick Helber, Benjamin Bischke, Andreas Dengel and Damian Borth, [EuroSAT](https://github.com/phelber/EuroSAT), Sentinel-2 imagery. Retained license: [DATASET_LICENSE](DATASET_LICENSE). The original EuroSAT paper is [EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification](https://arxiv.org/abs/1709.00029). Images are downloaded separately and are not committed.

The study selects up to 600 unique files per class using a fixed seed and preserves the supplied Zhou train/val/test membership. Validation is reserved for calibration. Exact byte duplicates are removed; near duplicates and geographic proximity are not resolved. Results therefore do not establish geographic generalization. Inputs are resized from 64×64 to 32×32 to model a small visual workload. The optional generic ImageFolder path uses a seeded stratified 60/20/20 split when the supplied split file is absent.

Training variation across seeds, flight recordings, hardware thermal throttling, accelerator execution and true board energy require further measurements. Do not treat the included accuracy as a navigation score or a production readiness guarantee.

## Verification

```sh
python -m pytest -q
```

Tests cover disjoint repeatable splits, Pareto trade-offs, confidence interval boundaries, RAPL wrap/missing data and unsafe archives. GitHub Actions also trains and measures all three models on the digits smoke dataset. The real Kaggle study is recorded separately in `results/`. See [EXPERIMENTS.md](EXPERIMENTS.md) for measured results.

Tech stack: Python 3.11, PyTorch, ONNX, ONNX Runtime, OpenCV, NumPy, pandas, scikit-learn, psutil, Matplotlib, pytest, optional Docker.

## Measured Kaggle study

| Candidate | Test accuracy | p50 ms | p95 ms | ONNX KiB | Peak RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| tiny-fp32 | 62.16% | 0.0266 | 0.0305 | 16.80 | 186.89 |
| wide-fp32 | 70.74% | 0.1678 | 0.2234 | 74.68 | 187.51 |
| depthwise-fp32 | 65.13% | 0.0848 | 0.1952 | 26.13 | 186.85 |

![Measured CPU comparison](results/comparison.png)

See [the experiment report](EXPERIMENTS.md) for the fixed protocol, raw evidence and limitations.
