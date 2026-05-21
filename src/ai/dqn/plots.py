from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from ai.dqn.evaluator import load_config, project_path


def _read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []

    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _float_column(rows: list[dict[str, str]], column: str) -> np.ndarray:
    values: list[float] = []
    for row in rows:
        raw = row.get(column, "")
        if raw == "":
            values.append(np.nan)
        else:
            values.append(float(raw))
    return np.array(values, dtype=np.float32)


def _moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if len(values) == 0:
        return values
    window = max(1, min(window, len(values)))
    kernel = np.ones(window, dtype=np.float32) / window
    return np.convolve(values, kernel, mode="valid")


def _resolve_output_path(
    *,
    output_path: str | None,
    plot_name: str | None,
    plot_dir: Path,
    episode_count: int,
) -> Path:
    if output_path:
        output = project_path(output_path)
    elif plot_name:
        custom = Path(plot_name)
        if custom.suffix.lower() != ".png":
            custom = custom.with_suffix(".png")
        output = project_path(custom) if custom.parent != Path(".") else plot_dir / custom
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output = plot_dir / f"{timestamp}_{episode_count}eps.png"

    output.parent.mkdir(parents=True, exist_ok=True)
    return output


def plot_training(
    metrics_path: str | None = None,
    eval_scores_path: str | None = None,
    random_scores_path: str | None = None,
    output_path: str | None = None,
    plot_name: str | None = None,
) -> Path:
    parser = load_config()
    train_path = project_path(metrics_path or parser.get("logging", "metrics_path"))
    eval_path = project_path(eval_scores_path or parser.get("logging", "evaluation_scores_path"))
    random_path = project_path(random_scores_path or parser.get("logging", "random_baseline_scores_path"))
    plot_dir = project_path(parser.get("logging", "plot_dir", fallback="plots"))

    train_rows = _read_rows(train_path)
    eval_rows = _read_rows(eval_path)
    random_rows = _read_rows(random_path)

    if not train_rows and not eval_rows and not random_rows:
        raise FileNotFoundError("Nenhum log encontrado. Rode o treino antes de gerar graficos.")

    episode_count = 0
    if train_rows:
        episode_count = int(max(_float_column(train_rows, "episode")))
    elif eval_rows:
        episode_count = int(max(_float_column(eval_rows, "episode")))

    output = _resolve_output_path(
        output_path=output_path,
        plot_name=plot_name,
        plot_dir=plot_dir,
        episode_count=episode_count,
    )

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle("Atari Breakout DQN - estatisticas de aprendizado", fontsize=16)

    if train_rows:
        episodes = _float_column(train_rows, "episode")
        scores = _float_column(train_rows, "score")
        axes[0, 0].plot(episodes, scores, alpha=0.25, label="score por episodio")
        avg = _moving_average(scores, window=25)
        if len(avg):
            axes[0, 0].plot(episodes[-len(avg) :], avg, label="media movel 25 ep")
        axes[0, 0].set_title("Treino")
        axes[0, 0].set_xlabel("Episodio")
        axes[0, 0].set_ylabel("Score")

        losses = _float_column(train_rows, "loss")
        loss_mask = ~np.isnan(losses)
        if loss_mask.any():
            axes[1, 0].plot(episodes[loss_mask], losses[loss_mask], color="#CA423E", alpha=0.8)
        axes[1, 0].set_title("Loss")
        axes[1, 0].set_xlabel("Episodio")
        axes[1, 0].set_ylabel("Huber loss")

        epsilons = _float_column(train_rows, "epsilon")
        axes[1, 1].plot(episodes, epsilons, color="#5784E6")
        axes[1, 1].set_title("Exploracao")
        axes[1, 1].set_xlabel("Episodio")
        axes[1, 1].set_ylabel("Epsilon")
    else:
        axes[0, 0].set_axis_off()
        axes[1, 0].set_axis_off()
        axes[1, 1].set_axis_off()

    if random_rows and train_rows:
        random_scores = _float_column(random_rows, "score")
        random_mean = float(np.nanmean(random_scores))
        axes[0, 0].axhline(
            random_mean,
            color="#1B181E",
            linestyle="--",
            linewidth=1.4,
            label=f"baseline aleatorio ({random_mean:.1f})",
        )

    if eval_rows:
        eval_episodes = _float_column(eval_rows, "episode")
        eval_scores = _float_column(eval_rows, "score")
        bins = min(16, max(4, len(eval_scores) // 2))
        axes[0, 1].hist(
            eval_scores,
            bins=bins,
            color="#ECC444",
            edgecolor="#967D2B",
            alpha=0.85,
            label="DQN",
        )
        if random_rows:
            random_scores = _float_column(random_rows, "score")
            axes[0, 1].hist(
                random_scores,
                bins=bins,
                color="#1B181E",
                alpha=0.28,
                label="aleatorio",
            )
            axes[0, 1].axvline(float(np.nanmean(random_scores)), color="#1B181E", linestyle="--", linewidth=1.2)
        axes[0, 1].axvline(float(np.nanmean(eval_scores)), color="#3B8449", linestyle="-", linewidth=1.4)
        axes[0, 1].set_title("Distribuicao dos scores de avaliacao")
        axes[0, 1].set_xlabel("Score")
        axes[0, 1].set_ylabel("Frequencia")
        axes[0, 1].legend()

        unique_episodes = sorted(set(eval_episodes.tolist()))
        means = []
        stds = []
        for episode in unique_episodes:
            values = eval_scores[eval_episodes == episode]
            means.append(float(values.mean()))
            stds.append(float(values.std(ddof=0)))

        ax_eval = axes[0, 0].twinx() if train_rows else axes[0, 0]
        ax_eval.plot(unique_episodes, means, color="#3B8449", marker="o", label="avaliacao media")
        if unique_episodes:
            lower = np.array(means) - np.array(stds)
            upper = np.array(means) + np.array(stds)
            ax_eval.fill_between(unique_episodes, lower, upper, color="#3B8449", alpha=0.15)
        ax_eval.set_ylabel("Score avaliacao")
        if train_rows:
            axes[0, 0].legend(loc="upper left")
            ax_eval.legend(loc="upper right")
    else:
        if random_rows:
            random_scores = _float_column(random_rows, "score")
            axes[0, 1].hist(
                random_scores,
                bins=min(12, max(4, len(random_scores) // 2)),
                color="#1B181E",
                alpha=0.35,
                label="aleatorio",
            )
            axes[0, 1].axvline(float(np.nanmean(random_scores)), color="#1B181E", linestyle="--", linewidth=1.2)
            axes[0, 1].set_title("Distribuicao do baseline aleatorio")
            axes[0, 1].set_xlabel("Score")
            axes[0, 1].set_ylabel("Frequencia")
            axes[0, 1].legend()
        else:
            axes[0, 1].set_axis_off()

    for ax in axes.flat:
        ax.grid(alpha=0.18)

    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(f"Grafico salvo em: {output}")
    return output
