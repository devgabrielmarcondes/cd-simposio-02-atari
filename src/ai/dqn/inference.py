from __future__ import annotations

import os

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pygame

from ai.dqn.evaluator import greedy_action, load_checkpoint_model, load_config
from engine import config
from engine.env import BreakoutEnv


def play(model_path: str | None = None) -> None:
    parser = load_config()
    policy_net, device, checkpoint_path, _ = load_checkpoint_model(model_path)
    env = BreakoutEnv(seed=parser.getint("training", "seed"))

    state = env.reset()
    running = True
    print(f"Rodando modelo: {checkpoint_path}")

    while running:
        action = greedy_action(policy_net, state, device)
        state, _, done, _ = env.step(action)
        env.render({"mode": "PLAY"})
        env.tick(config.FPS)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False

        if done:
            pygame.time.wait(700)
            state = env.reset()

    env.close()
