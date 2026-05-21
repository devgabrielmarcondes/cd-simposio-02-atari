from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]
CONFIG_PATH = BASE_DIR / "config" / "config-dqn.ini"
FONT_PATH = BASE_DIR / "assets" / "fonts" / "Jersey10-Regular.ttf"

SCREEN_WIDTH = 600
SCREEN_HEIGHT = 600
FPS = 60
TURBO_FPS = 240

COLORS = {
    "black": (27, 24, 30),
    "white": (255, 254, 255),
    "blue": (87, 132, 230),
    "dark_blue": (75, 112, 195),
    "darker_blue": (55, 84, 145),
    "red": (202, 66, 62),
    "dark_red": (171, 57, 52),
    "darker_red": (129, 53, 47),
    "yellow": (236, 196, 68),
    "dark_yellow": (199, 166, 58),
    "darker_yellow": (150, 125, 43),
    "green": (59, 132, 73),
    "dark_green": (50, 111, 63),
    "darker_green": (37, 83, 46),
}

HUD_HEIGHT = 54
BRICK_ROWS = 4
BRICK_COLS = 7
BRICK_WIDTH = 64
BRICK_HEIGHT = 28
BRICK_GAP = 8
BRICK_TOP = 62
BRICK_LEFT = (SCREEN_WIDTH - (BRICK_COLS * BRICK_WIDTH + (BRICK_COLS - 1) * BRICK_GAP)) // 2

PADDLE_WIDTH = 120
PADDLE_HEIGHT = 12
PADDLE_Y = SCREEN_HEIGHT - 42
PADDLE_SPEED = 9

BALL_SIZE = 16
BALL_START_SPEED = 5.0
BALL_MAX_X_SPEED = 6.5

ACTION_STAY = 0
ACTION_LEFT = 1
ACTION_RIGHT = 2
ACTION_SIZE = 3

MAX_LIVES = 3

STEP_REWARD = -0.002
PADDLE_HIT_REWARD = 0.25
MISS_REWARD = -2.0
CLEAR_REWARD = 10.0
ALIGNMENT_REWARD = 0.002
ALIGNMENT_DISTANCE_PENALTY = 0.004
