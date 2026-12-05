# Project 3: Action Chunking in PushT

**Daniel Jimenez**

This project compares direct MSE regression with conditional flow matching for imitation learning in PushT. Both policies use five-dimensional state observations and predict chunks of eight two-dimensional pusher target positions.

- **Report website:** https://okdaniel.github.io/project3-pusht/
- **Academic report (PDF):** [docs/action_chunking_report.pdf](docs/action_chunking_report.pdf)
- **Executed notebook:** [notebooks/project3.ipynb](notebooks/project3.ipynb)

## Methods

The MSE network predicts the 16 normalized action coordinates directly. The flow network predicts velocities from the observation, a noisy chunk, and a flow time; sampling uses fresh Gaussian noise and ten forward Euler steps. Both networks have three width-128 ReLU hidden layers.

The demonstration split uses complete episodes: 164 training and 42 validation episodes, producing 19,571 and 4,637 valid chunks. Chunks stay within episode boundaries. Both policies share normalization statistics fitted on training frames only.

## Final results

| Policy | Mean episodic maximum reward ± population SD | Successes |
| --- | --- | --- |
| MSE | 0.379454 ± 0.319211 | 0/30 |
| Flow matching | 0.277301 ± 0.175553 | 0/30 |

Both policies used all 30 paired reset seeds 1000-1029, with policy RNG seed `42 + reset_seed`. All episodes reached the 300-action limit. MSE achieved the higher mean score here, but neither policy completed a successful test episode. The standard deviations describe variation across resets, not confidence intervals.

## Setup

Use Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/). From the repository root:

```bash
uv sync --frozen
uv run --frozen python scripts/verify_publication.py --restore-readonly
```

The lockfile specifies the CPU environment, including PyTorch 2.9.1, gym-pusht 0.1.6, Gymnasium 1.4.0, and Pymunk 6.11.1. No GPU, paid service, or online logging account is needed. Git does not keep read-only permissions, so `--restore-readonly` checks the frozen hashes and then restores the read-only bits. It never changes checkpoint contents.

## Reviewing or running the notebook

GitHub renders `notebooks/project3.ipynb` with all retained figures and tables. To run it locally, open the notebook and select the project's `.venv` Python interpreter. All 11 code cells and 33 outputs are retained. Run All reads saved results and performs small tensor checks; it does not train or run simulator episodes. No dataset download is needed.

An optional command checks all notebook cells in memory while blocking training and environment creation:

```bash
uv run --frozen python scripts/replay_notebook_readonly.py
```

## Reproducing the experiment

Both policies trained for 20,000 Adam updates with learning rate 0.0003, batch size 128, seed 42, and one CPU thread. Validation used resets 0-49 every 2,000 updates. Selection by validation mean episode-maximum reward chose MSE update 14,000 and flow update 16,000. The exact configurations and training commands are included.

The raw demonstration dataset is not included. The unchanged Berkeley loader downloads it when needed:

```bash
uv run --frozen python -c "from pathlib import Path; from hw1_imitation.protocol import prepare_data; print(prepare_data(Path('data')).manifest)"
uv run --frozen python -m hw1_imitation.train --help
```

For an independent training reproduction, use the recorded command in `evidence/training_commands.json` with a **new output directory**. Keep the frozen models and completed results unchanged. Final testing is already complete and must not be repeated or used for tuning. Validation and final reset seeds remain separate.

To check the repository without training or real simulator episodes:

```bash
uv run --frozen python scripts/verify_publication.py
uv run --frozen pytest tests -q -k 'not training and not real_dataset and not real_environment and not stochastic_rollouts'
```

The verifier checks frozen-model hashes, all final episode records, saved evidence hashes, notebook integrity, figures, the report PDF, and local links. The selected tests cover numerical invariants, chunk execution in a synthetic environment, and checkpoint selection. Unrestricted `pytest` also contains small training and validation-environment integration tests.

To rebuild the PDF after editing `report/academic_report_source.json`, run `uv run --frozen python scripts/build_academic_report.py`. It writes `output/pdf/action_chunking_report.pdf`; copy the result to `docs/` to update the website. The builder expects DejaVu fonts under `/usr/share/fonts/truetype/dejavu`.

## Repository structure

- `src/hw1_imitation/`: dataset utilities, policies, training, selection, and rollout code.
- `notebooks/`: completed, executed notebook.
- `docs/`: GitHub Pages report viewer and the academic report PDF.
- `report/`: editable report source and Markdown export. `output/pdf/` holds the same PDF at the path the notebook links to.
- `frozen_models/`: selected checkpoints, shared normalizer, split, and configurations.
- `exp/full_20000_mse/` and `exp/full_20000_flow/`: training logs and validation results. Only the selected weights are included. `exp/mse/log.csv` and `exp/flow/log.csv` mirror the part-specific logs.
- `artifacts/final_evaluation/`: final episode records, summary metrics, figures, and representative MP4/GIF recordings.
- `artifacts/full_training/`: runtime records and the saved action-chunk samples used by the notebook.
- `evidence/`: training commands, source and figure hashes, and notebook integrity records.
- `tests/` and `scripts/`: numerical tests, report building, and read-only verification tools.

`artifacts/final_evaluation/completion.json` records final-test completion. The frozen manifest keeps its original pre-test status.

## References and attribution

Adapted from [Berkeley CS 185/285 Spring 2026, Assignment 1: Imitation Learning](https://github.com/berkeleydeeprlcourse/homework_spring2026/tree/main/hw1), commit `59e40fc035374fd9b29195a4c3bef02690b515b5`. The dataset loader and normalizer are unchanged; the policies, split, training, logging, and evaluation were adapted. The MIT notice is kept in [LICENSE.berkeley](LICENSE.berkeley).

Conditional flow matching follows Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, and Matt Le, *Flow Matching for Generative Modeling*, ICLR 2023. See [ATTRIBUTION.md](ATTRIBUTION.md) and the report references.
