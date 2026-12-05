"""Reproducible CPU training with local CSV logs and validation-only selection."""

from __future__ import annotations

import csv
import importlib.metadata
import platform
import random
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import tyro
from torch.utils.data import DataLoader

from hw1_imitation.data import Normalizer
from hw1_imitation.evaluation import evaluate_policy
from hw1_imitation.model import PolicyType, build_policy
from hw1_imitation.protocol import check_validation_seeds, prepare_data, save_normalizer, write_json
from hw1_imitation.selection import SELECTION_RULE, is_better_checkpoint, sha256_file


@dataclass
class TrainConfig:
    data_dir: Path = Path("data")
    output_dir: Path = Path("exp/revised_smoke_mse")
    policy_type: PolicyType = "mse"
    num_steps: int = 1000
    batch_size: int = 128
    lr: float = 3e-4
    hidden_dims: tuple[int, ...] = (128, 128, 128)
    chunk_size: int = 8
    flow_num_steps: int = 10
    seed: int = 42
    split_seed: int = 42
    validation_noise_seed: int = 1729
    policy_seed: int = 42
    num_threads: int = 1
    log_interval: int = 100
    eval_interval: int = 500
    # A small smoke-test default. Full commands must explicitly pass every seed 0-49.
    eval_seeds: tuple[int, ...] = (0, 1, 2)


def set_seed(seed: int, num_threads: int = 1) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(num_threads)
    torch.use_deterministic_algorithms(True)


def config_to_dict(config: TrainConfig) -> dict:
    return {key: str(value) if isinstance(value, Path) else value
            for key, value in asdict(config).items()}


def environment_info() -> dict:
    packages = ("torch", "numpy", "gym-pusht", "gymnasium", "pymunk", "zarr",
                "matplotlib", "pytest", "tyro", "imageio", "imageio-ffmpeg")
    return {"python": platform.python_version(), "platform": platform.platform(),
            "device": "cpu", "torch_threads": torch.get_num_threads(),
            "packages": {name: importlib.metadata.version(name) for name in packages}}


@torch.no_grad()
def validation_loss(model, loader, noise_seed: int) -> float:
    """Use the same held-out examples and fixed noise/time draws at every check."""
    previous_mode = model.training
    model.eval()
    generator = torch.Generator().manual_seed(noise_seed)
    total, count = 0.0, 0
    try:
        for states, actions in loader:
            total += model.compute_loss(states, actions, generator=generator).item() * len(states)
            count += len(states)
    finally:
        model.train(previous_mode)
    return total / count


def save_checkpoint(path, model, normalizer, config, *, step, val_loss, optimizer,
                    evaluation=None):
    torch.save({
        "format_version": 2, "config": config_to_dict(config), "step": step,
        "validation_loss": val_loss, "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "evaluation": evaluation, "selection_rule": SELECTION_RULE,
        "normalizer": {name: torch.from_numpy(getattr(normalizer, name).copy())
                       for name in ("state_mean", "state_std", "action_mean", "action_std")},
    }, path)


def load_checkpoint(path: Path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    model = build_policy(config["policy_type"], chunk_size=config["chunk_size"],
                         hidden_dims=tuple(config["hidden_dims"]))
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    normalizer = Normalizer(**{key: value.numpy() for key, value in checkpoint["normalizer"].items()})
    return model, normalizer, checkpoint


def run_training(config: TrainConfig) -> dict:
    check_validation_seeds(config.eval_seeds)
    if min(config.num_steps, config.batch_size, config.log_interval, config.num_threads,
           config.flow_num_steps) < 1 or config.eval_interval < 0 or config.lr <= 0:
        raise ValueError("Invalid training configuration.")
    # Fail early on existing output: avoid overwriting another experiment.
    config.output_dir.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    set_seed(config.seed, config.num_threads)
    data = prepare_data(config.data_dir, chunk_size=config.chunk_size, split_seed=config.split_seed)
    out = config.output_dir
    write_json(out / "config.json", config_to_dict(config))
    write_json(out / "split.json", data.manifest)
    write_json(out / "environment.json", environment_info())
    save_normalizer(out / "normalizer.npz", data.normalizer)
    data_generator = torch.Generator().manual_seed(config.seed)
    # No workers: simple deterministic order and no multiprocessing overhead.
    loader = DataLoader(data.train, batch_size=config.batch_size, shuffle=True,
                        drop_last=False, num_workers=0, generator=data_generator)
    val_loader = DataLoader(data.validation, batch_size=config.batch_size, shuffle=False,
                            generator=torch.Generator().manual_seed(0))
    model = build_policy(config.policy_type, chunk_size=config.chunk_size,
                         hidden_dims=config.hidden_dims).cpu()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    noise_generator = torch.Generator().manual_seed(config.seed + 1)
    iterator = iter(loader)
    best_loss, best_step = float("inf"), 0
    selected = None
    evaluated_checkpoints = []
    (out / "checkpoints").mkdir()
    train_seconds, val_seconds, eval_seconds = 0.0, 0.0, 0.0
    loss_sum, loss_count, examples_seen = 0.0, 0, 0
    rows = []
    fields = ["step", "epoch_fraction", "train_loss", "validation_loss", "training_seconds",
              "validation_seconds", "evaluation_seconds", "elapsed_seconds",
              "score_mean", "score_std", "success_rate"]
    with (out / "metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for step in range(config.num_steps + 1):
            if step:
                tick = perf_counter()
                try:
                    states, actions = next(iterator)
                except StopIteration:
                    iterator = iter(loader)
                    states, actions = next(iterator)
                model.train()
                optimizer.zero_grad(set_to_none=True)
                loss = model.compute_loss(states, actions, generator=noise_generator)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss.")
                loss.backward()
                optimizer.step()
                train_seconds += perf_counter() - tick
                loss_sum += loss.item() * len(states)
                loss_count += len(states)
                examples_seen += len(states)
            log_now = step % config.log_interval == 0 or step == config.num_steps
            eval_now = step > 0 and config.eval_interval > 0 and (
                step % config.eval_interval == 0 or step == config.num_steps)
            if not (log_now or eval_now):
                continue
            tick = perf_counter()
            val_loss = validation_loss(model, val_loader, config.validation_noise_seed)
            val_seconds += perf_counter() - tick
            if val_loss < best_loss:
                best_loss, best_step = val_loss, step
                save_checkpoint(out / "best_val_loss.pt", model, data.normalizer, config,
                                step=step, val_loss=val_loss, optimizer=optimizer)
            metrics = {}
            if eval_now:
                metrics = evaluate_policy(model, data.normalizer, seeds=config.eval_seeds,
                                          policy_seed=config.policy_seed,
                                          flow_num_steps=config.flow_num_steps)
                eval_seconds += metrics["runtime_seconds"]
                # The model is unchanged between evaluation and this save. Keep every
                # evaluated state, then copy its exact bytes if it becomes selected.
                metrics.update({"step": step, "validation_loss": val_loss,
                                "validation_noise_seed": config.validation_noise_seed,
                                "validation_reset_seeds": list(config.eval_seeds)})
                checkpoint_path = out / "checkpoints" / f"step_{step:06d}.pt"
                save_checkpoint(checkpoint_path, model, data.normalizer, config,
                                step=step, val_loss=val_loss, optimizer=optimizer,
                                evaluation=metrics)
                metrics["checkpoint_path"] = str(checkpoint_path)
                metrics["checkpoint_sha256"] = sha256_file(checkpoint_path)
                write_json(out / f"evaluation_step_{step}.json", metrics)
                candidate = {key: metrics[key] for key in (
                    "step", "validation_loss", "score_mean", "score_std", "success_rate",
                    "checkpoint_path", "checkpoint_sha256", "validation_reset_seeds",
                    "validation_noise_seed", "policy_seed_base", "flow_num_steps")}
                evaluated_checkpoints.append(candidate)
                if is_better_checkpoint(candidate, selected):
                    selected = candidate
                    shutil.copyfile(checkpoint_path, out / "selected.pt")
                    write_json(out / "selected.json", {
                        **selected, "selection_rule": SELECTION_RULE,
                        "selected_checkpoint_path": str(out / "selected.pt"),
                        "selected_checkpoint_sha256": sha256_file(out / "selected.pt"),
                    })
                write_json(out / "checkpoint_index.json", {
                    "selection_rule": SELECTION_RULE, "evaluated": evaluated_checkpoints,
                    "selected_step": selected["step"],
                })
            row = {
                "step": step, "epoch_fraction": examples_seen / len(data.train),
                "train_loss": loss_sum / loss_count if loss_count else "",
                "validation_loss": val_loss, "training_seconds": train_seconds,
                "validation_seconds": val_seconds, "evaluation_seconds": eval_seconds,
                "elapsed_seconds": perf_counter() - started,
                **{key: metrics.get(key, "") for key in ("score_mean", "score_std", "success_rate")},
            }
            writer.writerow(row)
            file.flush()
            rows.append(row)
            loss_sum, loss_count = 0.0, 0
            print(f"{config.policy_type} step={step} val_loss={val_loss:.5f} "
                  f"score={metrics.get('score_mean', 'not evaluated')}", flush=True)
    final_candidate = out / "checkpoints" / f"step_{config.num_steps:06d}.pt"
    if final_candidate.exists():
        shutil.copyfile(final_candidate, out / "last.pt")
    else:
        save_checkpoint(out / "last.pt", model, data.normalizer, config,
                        step=config.num_steps, val_loss=val_loss, optimizer=optimizer)
    summary = {
        "policy_type": config.policy_type, "num_steps": config.num_steps,
        "examples_seen": examples_seen, "epoch_fraction": examples_seen / len(data.train),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "best_val_loss_step": best_step, "best_validation_loss": best_loss,
        "selected_step": selected["step"] if selected is not None else None,
        "selected_score_mean": selected["score_mean"] if selected is not None else None,
        "simulator_checkpoint_count": len(evaluated_checkpoints),
        "initial_validation_loss": rows[0]["validation_loss"],
        "last_validation_loss": val_loss, "training_seconds": train_seconds,
        "validation_seconds": val_seconds, "evaluation_seconds": eval_seconds,
        "total_seconds": perf_counter() - started,
        "selection_rule": SELECTION_RULE,
        "simulator_selection": selected is not None, "final_test_evaluated": False,
    }
    write_json(out / "summary.json", summary)
    return summary


def main():
    run_training(tyro.cli(TrainConfig))


if __name__ == "__main__":
    main()
