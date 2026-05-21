from __future__ import annotations

import configparser
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import pygame
import torch
from torch import nn

from ai.dqn.evaluator import evaluate_policy, project_path, summarize_scores
from ai.dqn.metrics import CSVLogger
from ai.dqn.network import DQN
from ai.dqn.replay_memory import ReplayMemory, Transition
from engine import config
from engine.env import BreakoutEnv


def _load_config() -> configparser.ConfigParser:
    parser = configparser.ConfigParser()
    parser.read(config.CONFIG_PATH)
    return parser


def _select_action(policy_net: DQN, state: np.ndarray, epsilon: float, action_size: int, device: torch.device) -> int:
    if random.random() < epsilon:
        return random.randrange(action_size)

    with torch.no_grad():
        state_tensor = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        q_values = policy_net(state_tensor)
        return int(q_values.argmax(dim=1).item())


def _optimize_model(
    policy_net: DQN,
    target_net: DQN,
    memory: ReplayMemory,
    optimizer: torch.optim.Optimizer,
    batch_size: int,
    gamma: float,
    device: torch.device,
    double_dqn: bool,
) -> float | None:
    if len(memory) < batch_size:
        return None

    transitions = memory.sample(batch_size)
    batch = Transition(*zip(*transitions))

    states = torch.tensor(np.array(batch.state), dtype=torch.float32, device=device)
    actions = torch.tensor(batch.action, dtype=torch.int64, device=device).unsqueeze(1)
    next_states = torch.tensor(np.array(batch.next_state), dtype=torch.float32, device=device)
    rewards = torch.tensor(batch.reward, dtype=torch.float32, device=device).unsqueeze(1)
    dones = torch.tensor(batch.done, dtype=torch.float32, device=device).unsqueeze(1)

    q_values = policy_net(states).gather(1, actions)
    with torch.no_grad():
        if double_dqn:
            next_actions = policy_net(next_states).argmax(dim=1, keepdim=True)
            next_q_values = target_net(next_states).gather(1, next_actions)
        else:
            next_q_values = target_net(next_states).max(dim=1, keepdim=True)[0]
        target_q_values = rewards + gamma * next_q_values * (1.0 - dones)

    loss = nn.SmoothL1Loss()(q_values, target_q_values)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy_net.parameters(), max_norm=10.0)
    optimizer.step()
    return float(loss.item())


def _save_checkpoint(
    path: Path,
    policy_net: DQN,
    episode: int,
    score: int,
    epsilon: float,
    hidden_size: int,
    dueling: bool,
    double_dqn: bool,
    global_step: int,
    eval_mean_score: float | None = None,
    run_id: str | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": policy_net.state_dict(),
            "episode": episode,
            "score": score,
            "epsilon": epsilon,
            "hidden_size": hidden_size,
            "dueling": dueling,
            "double_dqn": double_dqn,
            "global_step": global_step,
            "eval_mean_score": eval_mean_score,
            "run_id": run_id,
        },
        path,
    )


def _handle_training_events() -> tuple[bool, bool | None, bool]:
    running = True
    turbo: bool | None = None
    save_now = False

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                running = False
            elif event.key == pygame.K_UP:
                turbo = True
            elif event.key == pygame.K_DOWN:
                turbo = False
            elif event.key == pygame.K_s:
                save_now = True

    return running, turbo, save_now


def _epsilon_by_step(global_step: int, epsilon_start: float, epsilon_min: float, decay_steps: int) -> float:
    if decay_steps <= 0:
        return epsilon_min

    progress = min(1.0, global_step / decay_steps)
    return epsilon_start + progress * (epsilon_min - epsilon_start)


def _should_stop_from_file(stop_file_path: Path) -> bool:
    if not stop_file_path.exists():
        return False

    try:
        stop_file_path.unlink()
    except OSError:
        pass
    print(f"Arquivo de parada detectado: {stop_file_path}")
    return True


def _score_slug(score: float | None) -> str:
    if score is None:
        return "na"
    return f"{score:.2f}".replace(".", "_")


def _unique_path(path: Path) -> Path:
    if not path.exists():
        return path

    for index in range(2, 1000):
        candidate = path.with_name(f"{path.stem}_{index}{path.suffix}")
        if not candidate.exists():
            return candidate

    raise FileExistsError(f"Nao foi possivel gerar nome unico para {path}")


def _checkpoint_path(
    checkpoint_dir: Path,
    prefix: str,
    run_id: str,
    episode: int,
    *,
    global_step: int | None = None,
    eval_score: float | None = None,
) -> Path:
    parts = [prefix, run_id, f"ep{episode:04d}"]
    if eval_score is not None:
        parts.append(f"eval{_score_slug(eval_score)}")
    if global_step is not None:
        parts.append(f"step{global_step}")
    return _unique_path(checkpoint_dir / ("_".join(parts) + ".pth"))


def train(
    episodes_override: int | None = None,
    render_override: bool | None = None,
    resume_model_path: str | None = None,
) -> Path:
    parser = _load_config()

    episodes = episodes_override or parser.getint("training", "episodes")
    max_steps = parser.getint("training", "max_steps_per_episode")
    render_training = parser.getboolean("training", "render_training") if render_override is None else render_override
    visual_fps = parser.getint("training", "visual_fps")
    turbo_fps = parser.getint("training", "turbo_fps")
    checkpoint_dir = project_path(parser.get("training", "checkpoint_dir", fallback="models"))
    best_checkpoint_prefix = parser.get("training", "best_checkpoint_prefix", fallback="best_dqn")
    final_checkpoint_prefix = parser.get("training", "final_checkpoint_prefix", fallback="final_dqn")
    manual_checkpoint_prefix = parser.get("training", "manual_checkpoint_prefix", fallback="manual_checkpoint")
    stop_file_path = project_path(parser.get("training", "stop_file_path"))
    seed = parser.getint("training", "seed")
    learning_starts = parser.getint("training", "learning_starts")
    train_frequency = parser.getint("training", "train_frequency")
    clip_rewards = parser.getboolean("training", "clip_rewards")

    gamma = parser.getfloat("dqn", "gamma")
    learning_rate = parser.getfloat("dqn", "learning_rate")
    batch_size = parser.getint("dqn", "batch_size")
    memory_size = parser.getint("dqn", "memory_size")
    hidden_size = parser.getint("dqn", "hidden_size")
    target_update_freq = parser.getint("dqn", "target_update_freq")
    epsilon_start = parser.getfloat("dqn", "epsilon_start")
    epsilon_min = parser.getfloat("dqn", "epsilon_min")
    epsilon_decay_steps = parser.getint("dqn", "epsilon_decay_steps")
    double_dqn = parser.getboolean("dqn", "double_dqn")
    dueling = parser.getboolean("dqn", "dueling")

    evaluate_every = parser.getint("evaluation", "evaluate_every")
    evaluation_episodes = parser.getint("evaluation", "episodes")
    final_evaluation_episodes = parser.getint("evaluation", "final_episodes")
    random_baseline_episodes = parser.getint("evaluation", "random_baseline_episodes")
    evaluation_epsilon = parser.getfloat("evaluation", "epsilon")

    metrics_path = project_path(parser.get("logging", "metrics_path"))
    evaluation_scores_path = project_path(parser.get("logging", "evaluation_scores_path"))
    random_baseline_scores_path = project_path(parser.get("logging", "random_baseline_scores_path"))
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = BreakoutEnv(seed=seed)
    policy_net = DQN(env.state_size, env.action_size, hidden_size, dueling=dueling).to(device)
    target_net = DQN(env.state_size, env.action_size, hidden_size, dueling=dueling).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = torch.optim.AdamW(policy_net.parameters(), lr=learning_rate, amsgrad=True)
    memory = ReplayMemory(memory_size)

    best_train_score = -1
    best_eval_score = float("-inf")
    best_checkpoint_path: Path | None = None
    global_step = 0
    epsilon = epsilon_start
    turbo = False
    running = True

    print(f"Treinando em {device}. Run id: {run_id}")
    print(f"Checkpoints serao salvos em: {checkpoint_dir}")
    print(f"Algoritmo: {'Double ' if double_dqn else ''}{'Dueling ' if dueling else ''}DQN")
    print("Controles: UP turbo, DOWN visual, S salva checkpoint manual, ESC fecha.")
    print(f"Sem render: pressione Ctrl+C ou crie o arquivo {stop_file_path.name} para parar com seguranca.")

    if resume_model_path:
        resume_path = project_path(resume_model_path)
        checkpoint = torch.load(resume_path, map_location=device)
        policy_net.load_state_dict(checkpoint["model_state_dict"])
        target_net.load_state_dict(policy_net.state_dict())
        global_step = int(checkpoint.get("global_step", 0))
        epsilon = _epsilon_by_step(global_step, epsilon_start, epsilon_min, epsilon_decay_steps)
        best_train_score = int(checkpoint.get("score", -1))
        loaded_eval_score = checkpoint.get("eval_mean_score")
        if loaded_eval_score is not None:
            best_eval_score = float(loaded_eval_score)
            best_checkpoint_path = resume_path
        print(f"Retomando pesos de: {resume_path}")
        print(f"Step inicial={global_step} | epsilon inicial={epsilon:.3f}")

    last_episode = 0
    metrics_fields = [
        "episode",
        "global_step",
        "score",
        "reward",
        "steps",
        "bricks_remaining",
        "lives",
        "epsilon",
        "loss",
        "memory_size",
        "eval_mean_score",
        "eval_std_score",
        "eval_min_score",
        "eval_max_score",
        "best_train_score",
        "best_eval_score",
    ]
    eval_fields = [
        "episode",
        "global_step",
        "eval_episode",
        "score",
        "reward",
        "steps",
        "bricks_remaining",
        "lives",
    ]

    try:
        with CSVLogger(metrics_path, metrics_fields) as metrics_logger, CSVLogger(
            evaluation_scores_path, eval_fields
        ) as eval_logger, CSVLogger(random_baseline_scores_path, eval_fields) as random_logger:
            if random_baseline_episodes > 0:
                random_results = evaluate_policy(
                    None,
                    episodes=random_baseline_episodes,
                    max_steps=max_steps,
                    device=torch.device("cpu"),
                    seed=seed + 777,
                    random_policy=True,
                )
                random_summary = summarize_scores(random_results)
                for result in random_results:
                    random_logger.write({"episode": 0, "global_step": 0, **result})
                print(
                    f"Baseline aleatorio | episodios={random_baseline_episodes} "
                    f"| score medio={random_summary['score_mean']:.1f}+/-{random_summary['score_std']:.1f}"
                )

            for episode in range(1, episodes + 1):
                last_episode = episode
                state = env.reset()
                total_reward = 0.0
                last_loss: float | None = None
                info: dict[str, Any] = {"score": 0, "steps": 0, "bricks_remaining": len(env.bricks), "lives": env.lives}

                for _ in range(max_steps):
                    epsilon = _epsilon_by_step(global_step, epsilon_start, epsilon_min, epsilon_decay_steps)
                    action = _select_action(policy_net, state, epsilon, env.action_size, device)
                    next_state, reward, done, info = env.step(action)
                    train_reward = float(np.clip(reward, -1.0, 1.0)) if clip_rewards else reward
                    memory.push(state, action, next_state, train_reward, done)

                    state = next_state
                    total_reward += reward
                    global_step += 1

                    should_train = global_step >= learning_starts and global_step % train_frequency == 0
                    if should_train:
                        loss = _optimize_model(
                            policy_net,
                            target_net,
                            memory,
                            optimizer,
                            batch_size,
                            gamma,
                            device,
                            double_dqn,
                        )
                        if loss is not None:
                            last_loss = loss

                    if global_step % target_update_freq == 0:
                        target_net.load_state_dict(policy_net.state_dict())

                    if render_training:
                        env.render(
                            {
                                "mode": "TRAIN",
                                "episode": episode,
                                "epsilon": epsilon,
                                "loss": last_loss,
                            }
                        )
                        env.tick(turbo_fps if turbo else visual_fps)
                        running, turbo_change, save_now = _handle_training_events()
                        if turbo_change is not None:
                            turbo = turbo_change
                        if save_now:
                            manual_save_path = _checkpoint_path(
                                checkpoint_dir,
                                manual_checkpoint_prefix,
                                run_id,
                                episode,
                                global_step=global_step,
                            )
                            _save_checkpoint(
                                manual_save_path,
                                policy_net,
                                episode,
                                info["score"],
                                epsilon,
                                hidden_size,
                                dueling,
                                double_dqn,
                                global_step,
                                run_id=run_id,
                            )
                            print(f"Checkpoint manual salvo: {manual_save_path}")
                        if not running:
                            break

                    if not render_training and _should_stop_from_file(stop_file_path):
                        running = False
                        break

                    if done:
                        break

                score = int(info["score"])
                best_train_score = max(best_train_score, score)

                eval_summary: dict[str, float] | None = None
                should_evaluate = evaluate_every > 0 and (episode % evaluate_every == 0 or episode == episodes)
                if should_evaluate:
                    current_eval_episodes = final_evaluation_episodes if episode == episodes else evaluation_episodes
                    policy_net.eval()
                    eval_results = evaluate_policy(
                        policy_net,
                        episodes=current_eval_episodes,
                        max_steps=max_steps,
                        device=device,
                        seed=seed + episode * 1000,
                        epsilon=evaluation_epsilon,
                    )
                    policy_net.train()
                    eval_summary = summarize_scores(eval_results)

                    for result in eval_results:
                        eval_logger.write({"episode": episode, "global_step": global_step, **result})

                    if eval_summary["score_mean"] >= best_eval_score:
                        best_eval_score = eval_summary["score_mean"]
                        best_checkpoint_path = _checkpoint_path(
                            checkpoint_dir,
                            best_checkpoint_prefix,
                            run_id,
                            episode,
                            eval_score=best_eval_score,
                        )
                        _save_checkpoint(
                            best_checkpoint_path,
                            policy_net,
                            episode,
                            score,
                            epsilon,
                            hidden_size,
                            dueling,
                            double_dqn,
                            global_step,
                            eval_mean_score=best_eval_score,
                            run_id=run_id,
                        )
                        print(f"Novo melhor checkpoint salvo: {best_checkpoint_path}")

                elif evaluate_every <= 0 and score >= best_train_score:
                    best_checkpoint_path = _checkpoint_path(
                        checkpoint_dir,
                        best_checkpoint_prefix,
                        run_id,
                        episode,
                        eval_score=float(score),
                    )
                    _save_checkpoint(
                        best_checkpoint_path,
                        policy_net,
                        episode,
                        score,
                        epsilon,
                        hidden_size,
                        dueling,
                        double_dqn,
                        global_step,
                        eval_mean_score=float(score),
                        run_id=run_id,
                    )

                metrics_logger.write(
                    {
                        "episode": episode,
                        "global_step": global_step,
                        "score": score,
                        "reward": round(total_reward, 6),
                        "steps": int(info["steps"]),
                        "bricks_remaining": int(info["bricks_remaining"]),
                        "lives": int(info["lives"]),
                        "epsilon": round(epsilon, 6),
                        "loss": "" if last_loss is None else round(last_loss, 8),
                        "memory_size": len(memory),
                        "eval_mean_score": "" if eval_summary is None else round(eval_summary["score_mean"], 6),
                        "eval_std_score": "" if eval_summary is None else round(eval_summary["score_std"], 6),
                        "eval_min_score": "" if eval_summary is None else round(eval_summary["score_min"], 6),
                        "eval_max_score": "" if eval_summary is None else round(eval_summary["score_max"], 6),
                        "best_train_score": best_train_score,
                        "best_eval_score": "" if best_eval_score == float("-inf") else round(best_eval_score, 6),
                    }
                )

                eval_text = ""
                if eval_summary is not None:
                    eval_text = (
                        f" | eval={eval_summary['score_mean']:.1f}"
                        f"+/-{eval_summary['score_std']:.1f}"
                    )

                print(
                    f"Ep {episode:04d} | score={score:04d} | reward={total_reward:7.2f} "
                    f"| eps={epsilon:.3f} | memory={len(memory)} | best_train={best_train_score:04d}{eval_text}"
                )

                if not running:
                    break

    except KeyboardInterrupt:
        print("\nInterrupcao recebida. Salvando checkpoint final antes de sair...")

    finally:
        final_save_path = _checkpoint_path(
            checkpoint_dir,
            final_checkpoint_prefix,
            run_id,
            last_episode,
            global_step=global_step,
        )
        _save_checkpoint(
            final_save_path,
            policy_net,
            last_episode,
            best_train_score,
            epsilon,
            hidden_size,
            dueling,
            double_dqn,
            global_step,
            eval_mean_score=None if best_eval_score == float("-inf") else best_eval_score,
            run_id=run_id,
        )
        if best_checkpoint_path is None:
            best_checkpoint_path = _checkpoint_path(
                checkpoint_dir,
                best_checkpoint_prefix,
                run_id,
                last_episode,
                eval_score=None if best_train_score < 0 else float(best_train_score),
            )
            _save_checkpoint(
                best_checkpoint_path,
                policy_net,
                last_episode,
                best_train_score,
                epsilon,
                hidden_size,
                dueling,
                double_dqn,
                global_step,
                eval_mean_score=None if best_train_score < 0 else float(best_train_score),
                run_id=run_id,
            )
        env.close()

    print(f"Treino encerrado. Melhor checkpoint desta run: {best_checkpoint_path}")
    print(f"Checkpoint final desta run: {final_save_path}")
    return best_checkpoint_path
