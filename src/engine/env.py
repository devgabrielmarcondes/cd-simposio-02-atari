from __future__ import annotations

import os
import random
from typing import Any

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import pygame

from engine import config
from engine.entities import Ball, Paddle, create_bricks, load_font


class BreakoutEnv:
    def __init__(self, seed: int | None = None) -> None:
        self.random = random.Random(seed)
        self.screen: pygame.Surface | None = None
        self.clock: pygame.time.Clock | None = None
        self.font_big: pygame.font.Font | None = None
        self.font_small: pygame.font.Font | None = None
        self.paddle = Paddle((config.SCREEN_WIDTH - config.PADDLE_WIDTH) / 2)
        self.ball = Ball(0, 0, 0, 0)
        self.bricks = create_bricks()
        self.score = 0
        self.lives = config.MAX_LIVES
        self.steps = 0
        self.action_size = config.ACTION_SIZE
        self.state_size = 8 + config.BRICK_ROWS * config.BRICK_COLS
        self.reset()

    def reset(self) -> np.ndarray:
        self.paddle.reset()
        self.bricks = create_bricks()
        self.score = 0
        self.lives = config.MAX_LIVES
        self.steps = 0
        self._reset_ball()
        return self._get_state()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        self.steps += 1
        reward = config.STEP_REWARD
        done = False

        self.paddle.move(action)
        previous_ball_rect = self.ball.move()
        reward += self._handle_wall_collisions()
        reward += self._handle_paddle_collision()
        reward += self._handle_brick_collisions(previous_ball_rect)

        if self.ball.y > config.SCREEN_HEIGHT:
            self.lives -= 1
            reward += config.MISS_REWARD
            if self.lives <= 0:
                done = True
            else:
                self._reset_ball()

        alive_bricks = sum(1 for brick in self.bricks if brick.alive)
        if alive_bricks == 0:
            reward += config.CLEAR_REWARD
            done = True

        if self.ball.vy > 0:
            distance = abs(self.ball.centerx - self.paddle.centerx) / config.SCREEN_WIDTH
            reward += max(0.0, config.ALIGNMENT_REWARD - distance * config.ALIGNMENT_DISTANCE_PENALTY)

        info = {
            "score": self.score,
            "lives": self.lives,
            "bricks_remaining": alive_bricks,
            "steps": self.steps,
        }
        return self._get_state(), reward, done, info

    def render(self, metrics: dict[str, Any] | None = None) -> None:
        self._ensure_pygame()
        assert self.screen is not None

        self.screen.fill(config.COLORS["black"])
        self._draw_hud(metrics or {})

        for brick in self.bricks:
            brick.draw(self.screen)

        self.ball.draw(self.screen)
        self.paddle.draw(self.screen)
        pygame.display.flip()

    def close(self) -> None:
        if self.screen is not None:
            pygame.quit()
        self.screen = None
        self.clock = None
        self.font_big = None
        self.font_small = None

    def tick(self, fps: int) -> None:
        if self.clock is not None:
            self.clock.tick(fps)

    def _ensure_pygame(self) -> None:
        if self.screen is not None:
            return

        pygame.init()
        pygame.display.set_caption("Atari Breakout DQN")
        self.screen = pygame.display.set_mode((config.SCREEN_WIDTH, config.SCREEN_HEIGHT))
        self.clock = pygame.time.Clock()
        self.font_big = load_font(36)
        self.font_small = load_font(24)

    def _draw_hud(self, metrics: dict[str, Any]) -> None:
        assert self.screen is not None
        assert self.font_big is not None
        assert self.font_small is not None

        score_text = self.font_big.render(f"{self.score:05d}", False, config.COLORS["white"])
        score_rect = score_text.get_rect(center=(config.SCREEN_WIDTH // 2, 28))
        self.screen.blit(score_text, score_rect)

        for life in range(config.MAX_LIVES):
            x = 18 + life * 24
            y = 20
            if life < self.lives:
                pygame.draw.rect(self.screen, config.COLORS["white"], pygame.Rect(x, y, 14, 14))
                pygame.draw.rect(self.screen, config.COLORS["black"], pygame.Rect(x + 10, y, 4, 4))
                pygame.draw.rect(self.screen, config.COLORS["black"], pygame.Rect(x, y + 10, 4, 4))
            else:
                pygame.draw.rect(self.screen, config.COLORS["white"], pygame.Rect(x, y, 14, 14), 2)

        if metrics:
            label = metrics.get("mode", "")
            episode = metrics.get("episode")
            epsilon = metrics.get("epsilon")
            loss = metrics.get("loss")
            parts = [str(label)] if label else []
            if episode is not None:
                parts.append(f"EP {episode}")
            if epsilon is not None:
                parts.append(f"EPS {epsilon:.3f}")
            if loss is not None:
                parts.append(f"LOSS {loss:.4f}")

            if parts:
                text = self.font_small.render("  ".join(parts), False, config.COLORS["white"])
                self.screen.blit(text, (12, config.SCREEN_HEIGHT - 28))

    def _reset_ball(self) -> None:
        direction = self.random.choice((-1.0, 1.0))
        self.ball.reset(direction)

    def _handle_wall_collisions(self) -> float:
        reward = 0.0
        if self.ball.x <= 0:
            self.ball.x = 0
            self.ball.vx = abs(self.ball.vx)
        elif self.ball.x + self.ball.size >= config.SCREEN_WIDTH:
            self.ball.x = config.SCREEN_WIDTH - self.ball.size
            self.ball.vx = -abs(self.ball.vx)

        if self.ball.y <= config.HUD_HEIGHT:
            self.ball.y = config.HUD_HEIGHT
            self.ball.vy = abs(self.ball.vy)
        return reward

    def _handle_paddle_collision(self) -> float:
        if self.ball.vy <= 0 or not self.ball.rect.colliderect(self.paddle.rect):
            return 0.0

        relative = (self.ball.centerx - self.paddle.centerx) / (self.paddle.width / 2)
        relative = max(-1.0, min(1.0, relative))
        self.ball.vx = relative * config.BALL_MAX_X_SPEED
        if abs(self.ball.vx) < 1.5:
            self.ball.vx = 1.5 if relative >= 0 else -1.5
        self.ball.vy = -abs(self.ball.vy)
        self.ball.y = self.paddle.y - self.ball.size
        return config.PADDLE_HIT_REWARD

    def _handle_brick_collisions(self, previous_ball_rect: pygame.Rect) -> float:
        for brick in self.bricks:
            if not brick.alive or not self.ball.rect.colliderect(brick.rect):
                continue

            brick.alive = False
            self.score += brick.points

            if previous_ball_rect.bottom <= brick.rect.top or previous_ball_rect.top >= brick.rect.bottom:
                self.ball.vy *= -1
            else:
                self.ball.vx *= -1

            return 1.0 + brick.points * 0.05

        return 0.0

    def _get_state(self) -> np.ndarray:
        brick_flags = [1.0 if brick.alive else 0.0 for brick in self.bricks]
        bricks_remaining = sum(brick_flags) / len(self.bricks)
        ball_speed = max(config.BALL_START_SPEED, abs(self.ball.vx), abs(self.ball.vy))

        state = [
            self.ball.centerx / config.SCREEN_WIDTH,
            self.ball.centery / config.SCREEN_HEIGHT,
            self.ball.vx / ball_speed,
            self.ball.vy / ball_speed,
            self.paddle.centerx / config.SCREEN_WIDTH,
            abs(self.ball.centerx - self.paddle.centerx) / config.SCREEN_WIDTH,
            1.0 if self.ball.vy > 0 else 0.0,
            bricks_remaining,
            *brick_flags,
        ]
        return np.array(state, dtype=np.float32)
