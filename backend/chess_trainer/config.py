"""Paths and constants shared across the package."""

import os
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("CHESS_TRAINER_DATA", REPO_ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CACHE_DIR = DATA_DIR / "cache"
CHECKPOINT_DIR = DATA_DIR / "checkpoints"
RESULTS_DIR = REPO_ROOT / "results"

STOCKFISH_PATH = Path(
    os.environ.get(
        "STOCKFISH_PATH",
        "C:/Users/aswin/Desktop/Chess_Engines/stockfish/stockfish-windows-x86-64-avx2.exe",
    )
)
ENGINE_DEPTH = 14
ENGINE_WORKERS = max(1, (os.cpu_count() or 4) - 4)  # one single-threaded engine each

# Engine guard on the agent's moves (chess_trainer.agents.guard). When it fires, the agent
# proposes up to GUARD_TRIES moves; each is rejected if it loses more than GUARD_MAX_CP_LOSS
# centipawns against Stockfish's best, and Stockfish's best is played if all are rejected.
# GUARD_TRIGGER: never | blunder | mistake | inaccuracy | always (after which user moves).
GUARD_TRIGGER = os.environ.get("CHESS_TRAINER_GUARD", "mistake")
GUARD_TRIES = int(os.environ.get("CHESS_TRAINER_GUARD_TRIES", "3"))
GUARD_MAX_CP_LOSS = int(os.environ.get("CHESS_TRAINER_GUARD_MAX_LOSS", "50"))

MAX_PLY = 40  # opening phase ends at move 20
ROOT_WINDOW = 12  # a game must reach its opening's root position within this many plies
SEED = 0


def git_sha() -> str:
    """Short sha of HEAD, recorded with every data build and eval run."""
    try:
        done = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return done.stdout.strip()
