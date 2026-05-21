from __future__ import annotations

import configparser
import os
import random
from pathlib import Path
from typing import Any

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import pygame
import torch

from ai.dqn.metrics import CSVLogger
from ai.dqn.network import DQN
from engine import config
from engine.env import BreakoutEnv


def load_config() -> configparser.ConfigParser:
    parser = configparser.ConfigParser()
    parser.read(config.CONFIG_PATH)
    return parser


def project_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return config.BASE_DIR / path


def latest_checkpoint(prefix: str | None = None) -> Path:
    parser = load_config()
    checkpoint_dir = project_path(parser.get("training", "checkpoint_dir", fallback="models"))
    checkpoint_prefix = prefix or parser.get("training", "best_checkpoint_prefix", fallback="best_dqn")
    candidates = list(checkpoint_dir.glob(f"{checkpoint_prefix}_*.pth"))
    legacy_path = checkpoint_dir / f"{checkpoint_prefix}.pth"
    if legacy_path.exists():
        candidates.append(legacy_path)

    if not candidates:
        raise FileNotFoundError(
            f"Nenhum checkpoint {checkpoint_prefix} encontrado em {checkpoint_dir}. "
            "Rode primeiro: python src/main.py --mode train"
        )

    return max(candidates, key=lambda path: path.stat().st_mtime)


def greedy_action(policy_net: DQN, state: np.ndarray, device: torch.device) -> int:
    with torch.no_grad():
        state_tensor = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        return int(policy_net(state_tensor).argmax(dim=1).item())


def evaluate_policy(
    policy_net: DQN | None,
    *,
    episodes: int,
    max_steps: int,
    device: torch.device,
    seed: int,
    epsilon: float = 0.0,
    random_policy: bool = False,
    render: bool = False,
    fps: int = config.FPS,
) -> list[dict[str, Any]]:
    env = BreakoutEnv(seed=seed)
    rng = random.Random(seed)
    results: list[dict[str, Any]] = []

    try:
        for episode in range(1, episodes + 1):
            state = env.reset()
            total_reward = 0.0
            info: dict[str, Any] = {"score": 0, "steps": 0, "bricks_remaining": len(env.bricks)}

            for _ in range(max_steps):
                if random_policy or rng.random() < epsilon:
                    action = rng.randrange(env.action_size)
                else:
                    assert policy_net is not None
                    action = greedy_action(policy_net, state, device)

                state, reward, done, info = env.step(action)
                total_reward += reward

                if render:
                    env.render({"mode": "EVAL", "episode": episode, "epsilon": epsilon})
                    env.tick(fps)
                    for event in pygame.event.get():
                        if event.type == pygame.QUIT:
                            return results
                        if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                            return results

                if done:
                    break

            results.append(
                {
                    "eval_episode": episode,
                    "score": int(info["score"]),
                    "reward": round(total_reward, 6),
                    "steps": int(info["steps"]),
                    "bricks_remaining": int(info["bricks_remaining"]),
                    "lives": int(info["lives"]),
                }
            )
    finally:
        env.close()

    return results


def summarize_scores(results: list[dict[str, Any]]) -> dict[str, float]:
    if not results:
        return {
            "score_mean": 0.0,
            "score_std": 0.0,
            "score_min": 0.0,
            "score_max": 0.0,
            "reward_mean": 0.0,
            "steps_mean": 0.0,
        }

    scores = np.array([row["score"] for row in results], dtype=np.float32)
    rewards = np.array([row["reward"] for row in results], dtype=np.float32)
    steps = np.array([row["steps"] for row in results], dtype=np.float32)
    return {
        "score_mean": float(scores.mean()),
        "score_std": float(scores.std(ddof=0)),
        "score_min": float(scores.min()),
        "score_max": float(scores.max()),
        "reward_mean": float(rewards.mean()),
        "steps_mean": float(steps.mean()),
    }


def load_checkpoint_model(model_path: str | None = None) -> tuple[DQN, torch.device, Path, dict[str, Any]]:
    parser = load_config()
    checkpoint_path = project_path(model_path) if model_path else latest_checkpoint()
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Modelo nao encontrado em {checkpoint_path}. Rode primeiro: python src/main.py --mode train"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = BreakoutEnv(seed=parser.getint("training", "seed"))
    checkpoint = torch.load(checkpoint_path, map_location=device)
    hidden_size = int(checkpoint.get("hidden_size", parser.getint("dqn", "hidden_size")))
    dueling = bool(checkpoint.get("dueling", parser.getboolean("dqn", "dueling", fallback=False)))

    policy_net = DQN(env.state_size, env.action_size, hidden_size, dueling=dueling).to(device)
    policy_net.load_state_dict(checkpoint["model_state_dict"])
    policy_net.eval()
    env.close()
    return policy_net, device, checkpoint_path, checkpoint


def evaluate_checkpoint(
    model_path: str | None = None,
    *,
    episodes_override: int | None = None,
    random_policy: bool = False,
    render: bool = False,
) -> list[dict[str, Any]]:
    parser = load_config()
    episodes = episodes_override or parser.getint("evaluation", "episodes")
    max_steps = parser.getint("training", "max_steps_per_episode")
    seed = parser.getint("training", "seed") + 9000

    if random_policy:
        results = evaluate_policy(
            None,
            episodes=episodes,
            max_steps=max_steps,
            device=torch.device("cpu"),
            seed=seed,
            random_policy=True,
            render=render,
        )
        label = "Baseline aleatorio"
        baseline_path = project_path(parser.get("logging", "random_baseline_scores_path"))
        fields = ["episode", "global_step", "eval_episode", "score", "reward", "steps", "bricks_remaining", "lives"]
        with CSVLogger(baseline_path, fields) as logger:
            for result in results:
                logger.write({"episode": 0, "global_step": 0, **result})
    else:
        policy_net, device, checkpoint_path, _ = load_checkpoint_model(model_path)
        results = evaluate_policy(
            policy_net,
            episodes=episodes,
            max_steps=max_steps,
            device=device,
            seed=seed,
            epsilon=parser.getfloat("evaluation", "epsilon"),
            render=render,
        )
        label = f"Modelo {checkpoint_path}"

    summary = summarize_scores(results)
    print(
        f"{label} | episodios={episodes} | score medio={summary['score_mean']:.2f} "
        f"+/- {summary['score_std']:.2f} | min={summary['score_min']:.0f} | max={summary['score_max']:.0f}"
    )
    return results
