from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterable

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pygame

from engine import config


def _cut_rect(surface: pygame.Surface, rect: pygame.Rect, color: tuple[int, int, int], cut: int) -> None:
    cut = max(0, min(cut, rect.width // 2, rect.height // 2))
    if cut == 0:
        pygame.draw.rect(surface, color, rect)
        return

    pygame.draw.rect(surface, color, pygame.Rect(rect.x + cut, rect.y, rect.width - 2 * cut, rect.height))
    pygame.draw.rect(surface, color, pygame.Rect(rect.x, rect.y + cut, rect.width, rect.height - 2 * cut))


def draw_pixel_rect(
    surface: pygame.Surface,
    rect: pygame.Rect,
    fill: tuple[int, int, int],
    border: tuple[int, int, int],
    *,
    shadow: tuple[int, int, int] | None = None,
    pixel: int = 4,
) -> None:
    rect = pygame.Rect(round(rect.x), round(rect.y), round(rect.width), round(rect.height))
    if shadow is not None:
        _cut_rect(surface, rect.move(0, pixel), shadow, pixel)

    _cut_rect(surface, rect, border, pixel)
    inner = rect.inflate(-pixel * 2, -pixel * 2)
    if inner.width > 0 and inner.height > 0:
        _cut_rect(surface, inner, fill, max(0, pixel - 1))


def load_font(size: int) -> pygame.font.Font:
    if config.FONT_PATH.exists():
        return pygame.font.Font(str(config.FONT_PATH), size)
    return pygame.font.SysFont("consolas", size, bold=True)


@dataclass
class Paddle:
    x: float
    y: int = config.PADDLE_Y
    width: int = config.PADDLE_WIDTH
    height: int = config.PADDLE_HEIGHT
    speed: int = config.PADDLE_SPEED

    @property
    def rect(self) -> pygame.Rect:
        return pygame.Rect(round(self.x), self.y, self.width, self.height)

    @property
    def centerx(self) -> float:
        return self.x + self.width / 2

    def reset(self) -> None:
        self.x = (config.SCREEN_WIDTH - self.width) / 2

    def move(self, action: int) -> None:
        if action == config.ACTION_LEFT:
            self.x -= self.speed
        elif action == config.ACTION_RIGHT:
            self.x += self.speed

        self.x = max(0, min(config.SCREEN_WIDTH - self.width, self.x))

    def draw(self, surface: pygame.Surface) -> None:
        draw_pixel_rect(
            surface,
            self.rect,
            config.COLORS["white"],
            config.COLORS["white"],
            shadow=config.COLORS["black"],
            pixel=3,
        )


@dataclass
class Ball:
    x: float
    y: float
    vx: float
    vy: float
    size: int = config.BALL_SIZE

    @property
    def rect(self) -> pygame.Rect:
        return pygame.Rect(round(self.x), round(self.y), self.size, self.size)

    @property
    def centerx(self) -> float:
        return self.x + self.size / 2

    @property
    def centery(self) -> float:
        return self.y + self.size / 2

    def move(self) -> pygame.Rect:
        previous = self.rect.copy()
        self.x += self.vx
        self.y += self.vy
        return previous

    def reset(self, direction: float = 1.0) -> None:
        self.x = (config.SCREEN_WIDTH - self.size) / 2
        self.y = config.SCREEN_HEIGHT * 0.68
        self.vx = config.BALL_START_SPEED * direction
        self.vy = -config.BALL_START_SPEED

    def draw(self, surface: pygame.Surface) -> None:
        pixel = max(2, self.size // 4)
        x = round(self.centerx - pixel * 2)
        y = round(self.centery - pixel * 2)
        pattern = (
            "0110",
            "1111",
            "1111",
            "0110",
        )

        for row, values in enumerate(pattern):
            for col, value in enumerate(values):
                if value == "1":
                    pygame.draw.rect(
                        surface,
                        config.COLORS["white"],
                        pygame.Rect(x + col * pixel, y + row * pixel, pixel, pixel),
                    )


@dataclass
class Brick:
    rect: pygame.Rect
    fill: tuple[int, int, int]
    border: tuple[int, int, int]
    points: int
    alive: bool = True

    def draw(self, surface: pygame.Surface) -> None:
        if not self.alive:
            return

        draw_pixel_rect(
            surface,
            self.rect,
            self.fill,
            self.border,
            shadow=self.border,
            pixel=5,
        )


def create_bricks() -> list[Brick]:
    rows: Iterable[tuple[str, str, int]] = (
        ("blue", "dark_blue", 7),
        ("red", "dark_red", 5),
        ("yellow", "dark_yellow", 3),
        ("green", "dark_green", 1),
    )
    bricks: list[Brick] = []

    for row_index, (fill_name, border_name, points) in enumerate(rows):
        for col in range(config.BRICK_COLS):
            x = config.BRICK_LEFT + col * (config.BRICK_WIDTH + config.BRICK_GAP)
            y = config.BRICK_TOP + row_index * (config.BRICK_HEIGHT + config.BRICK_GAP)
            bricks.append(
                Brick(
                    pygame.Rect(x, y, config.BRICK_WIDTH, config.BRICK_HEIGHT),
                    config.COLORS[fill_name],
                    config.COLORS[border_name],
                    points,
                )
            )

    return bricks
