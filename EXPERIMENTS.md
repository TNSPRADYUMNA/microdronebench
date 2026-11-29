# Measured Kaggle EuroSAT study

Measured on 2026-11-29T17:39:35Z using Python 3.11, ONNX Runtime 1.32.0, CPUExecutionProvider, one intra-op thread.

Host: `Windows-10-10.0.26200-SP0`, `Intel64 Family 6 Model 186 Stepping 3, GenuineIntel`. Results describe this computer, not a drone compute board.

## Protocol

- Kaggle `lmnhnht125/eurosat`, version 1. Real satellite RGB images, ten land-cover classes.
- Archive SHA-256: `ae26c96220519003f8439b8a897d31397813a1f4b9847c8ae773743c171e5b17`.
- 6,000 selected images, up to 600 per class, seed 17, preserving supplied Zhou partitions.
- Training: 2965 images, 30 fixed epochs, Adam learning rate 0.002, batch 64, one thread.
- Calibration: 1217 images. No test images are used for quantization or export parity checks.
- Held-out evaluation: 1818 images, RGB/255, resized to 32×32 NCHW.
- Timing: 30 warm-ups, 3 rounds × 300 calls, batch one. Inference was replayed sequentially after all training finished. Original overlapping-training timings are excluded from the published results.

## Results

| Candidate | Test accuracy | p50 ms | p95 ms | ONNX KiB | Peak RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| tiny-fp32 | 62.16% | 0.0266 | 0.0305 | 16.80 | 186.89 |
| wide-fp32 | 70.74% | 0.1678 | 0.2234 | 74.68 | 187.51 |
| depthwise-fp32 | 65.13% | 0.0848 | 0.1952 | 26.13 | 186.85 |


![Measured comparison](results/comparison.png)

Every candidate meets the illustrative 5 ms p95 / 512 MiB RSS / 256 KiB file budgets on this host. This screens measurements; it does not enforce resource caps or emulate drone hardware.

The wide CNN had the highest observed accuracy. The tiny CNN minimized latency and model size; the depthwise model occupied an intermediate trade-off. All three were non-dominated on accuracy / p95 latency / file size. No model is presented as universally best.

## Evidence and reproduction

- [Raw summary and all latency samples](results/summary.json)
- [CSV comparison](results/summary.csv)
- [Image/split manifest](results/manifest.json)
- [Configuration and data fingerprints](results/config.json)
- [Kaggle provenance](results/source.json)
- [Dependency versions](results/environment.txt)
- [Standalone HTML report](results/report.html) — download the results folder and open locally.

The committed `results/` directory contains aggregate reports, timing records, per-class metrics and split metadata. Raw images, `test.npz` and binary models remain local in ignored `runs/`. Regenerate them using the README commands before hardware replay. Training records contain loss curves and PyTorch/ONNX parity errors. `python audit_run.py results` checks report consistency without requiring image redistribution.

## Interpretation limits

These are compact from-scratch baselines on a bounded subset, not state-of-the-art EuroSAT accuracy claims. Accuracy intervals are Wilson binomial intervals and do not quantify geographic, training-seed or hardware variation. The supplied image-level partition is preserved, but near duplicates and nearby locations can still inflate generalization estimates. No flight, navigation, hardware-accelerator, whole-board power or battery lifetime tests were performed. Energy fields are null because no accessible package energy counter was available on this Windows host. Timing excludes camera capture, preprocessing and transport.

Source: [Kaggle dataset](https://www.kaggle.com/datasets/lmnhnht125/eurosat), [original EuroSAT project](https://github.com/phelber/EuroSAT). See retained [dataset license](DATASET_LICENSE).
