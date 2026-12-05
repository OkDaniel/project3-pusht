# Action Chunking with MSE Regression and Conditional Flow Matching

**Daniel Jimenez** · Project 3

I trained two small state-based imitation-learning policies for PushT that predict chunks of eight pusher target positions: one by direct MSE regression and one by conditional flow matching with ten Euler sampling steps. Both were trained on the CPU with the same data split, network size, and update budget, then compared on 30 paired final test resets.

- **Report website:** https://okdaniel.github.io/project3-pusht/
- **Academic report (PDF):** [output/pdf/action_chunking_report.pdf](output/pdf/action_chunking_report.pdf)
- **Executed notebook:** [notebooks/project3.ipynb](notebooks/project3.ipynb)
- **Repository:** https://github.com/OkDaniel/project3-pusht

## Final results

| Policy | Mean episodic maximum reward ± population SD | Successes |
| --- | --- | --- |
| MSE | 0.379454 ± 0.319211 | 0/30 |
| Flow matching | 0.277301 ± 0.175553 | 0/30 |

All episodes ran to the 300-action limit on reset seeds 1000-1029. MSE had the higher mean score, but neither policy completed a successful test episode. The standard deviations describe variation across resets, not confidence intervals.

## Setup and notebook

Use Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/):

```bash
uv sync --frozen
uv run --frozen python scripts/verify_submission.py --restore-readonly
```

The verifier is read-only: it checks the frozen model hashes, final results, evidence files, notebook, and report, then restores the read-only bits on the frozen models. No GPU or dataset download is needed to review the results.

Open `notebooks/project3.ipynb` with the project's `.venv` interpreter. All outputs are saved, and Run All only reads saved results and performs small tensor checks; it does not train or run simulator episodes.

## Reproduction

Both policies trained for 20,000 Adam updates (learning rate 0.0003, batch size 128, seed 42, one CPU thread), with simulator validation on resets 0-49 every 2,000 updates. The exact commands and configurations are in `evidence/training_commands.json` and `frozen_models/*/config.json`. The Berkeley loader downloads the demonstration data when needed:

```bash
uv run --frozen python -m hw1_imitation.train --help
```

Write any reproduction run to a **new output directory**, keep `frozen_models/` unchanged, and do not reuse the final test resets for tuning.

## Repository structure

- `src/hw1_imitation/`: data utilities, policies, training, selection, and evaluation code.
- `notebooks/`: executed notebook.
- `docs/`: GitHub Pages report.
- `report/`, `output/pdf/`: report source and PDF.
- `frozen_models/`: selected checkpoints, shared normalizer, split, and configurations.
- `exp/`: training logs and validation results (`exp/mse/log.csv`, `exp/flow/log.csv`).
- `artifacts/`: final episode records, metrics, figures, and rollout recordings.
- `evidence/`: training commands and integrity records.
- `tests/`, `scripts/`: tests, report builder, and read-only verification.

## Attribution

This project is adapted from the [Berkeley CS 185/285 Spring 2026 Assignment 1: Imitation Learning](https://github.com/berkeleydeeprlcourse/homework_spring2026/tree/main/hw1) starter code (commit `59e40fc035374fd9b29195a4c3bef02690b515b5`, MIT license; the original notice is in [LICENSE.berkeley](LICENSE.berkeley)).

- **Unchanged:** the dataset loader and normalizer in `src/hw1_imitation/data.py`. Policy interfaces and simulator setup follow the starter.
- **My changes:** the direct MSE and conditional flow-matching policies, losses, and sampler; the complete-episode split; training-only shared normalization; local logging; checkpoint selection; and separate validation and final evaluation.

Conditional flow matching follows Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, and Matt Le, *Flow Matching for Generative Modeling*, ICLR 2023. Full references are in the report.
