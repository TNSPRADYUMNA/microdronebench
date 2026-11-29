# Experiment protocol

The real-image study uses Kaggle `lmnhnht125/eurosat`, version 1, archive SHA-256 `ae26c96220519003f8439b8a897d31397813a1f4b9847c8ae773743c171e5b17`.

Command: `python run.py --images data/eurosat/2750 --epochs 30 --limit-per-class 600 --output runs/eurosat`.

The selected 6,000 images retain the supplied Zhou train/validation/test membership. Training is fixed at 30 epochs and seed 17. Timings must be replayed sequentially after training has finished so competing training jobs do not distort inference comparisons. Only those final replay measurements are included in the published findings.

No measurements from digits smoke tests are used to claim aerial-image accuracy. No drone hardware or battery energy study has been performed. See README for the complete reproduction procedure and scope.
