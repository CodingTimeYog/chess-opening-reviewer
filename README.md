# Chess Opening Reviewer

An opening trainer that plays against you, tells you why each move was good or bad, and backs its feedback with real master games.

You pick a side (**White in the Ruy Lopez** or **Black in the Sicilian Taimanov**), play the opening against an AI opponent trained on grandmaster games, and get feedback from three sources on every move:

- **Stockfish:** was the move accurate, how much did it cost, and what was better?
- **Master practice:** how often did 2400+ players reach this position, and what did they play?
- **Your prep:** is the move in your opening repertoire, and what do the prep notes say about it?

At the end of the opening (move 20) you get a full game review: an overall grade, key moments, Stockfish's final evaluation, and a move-by-move table you can click through.

Built for CS4710 at UVA, Fall 2026.

---

## Why this exists

Opening study tools are usually one of two things:

- **Opening books** tell you how often a move was played, but go silent the moment you leave known theory.
- **Engines** tell you the best move, but not why, and not what humans actually play.

This project combines both. The opponent is a neural network that **learned** a policy from master games, so it plays varied, human-like lines and keeps playing sensibly after the book runs out. The feedback **cites real master games** that reached the exact position you're in (retrieval-augmented feedback).

---

## Features

**Play mode**
- Play White (Ruy Lopez: 1.e4 e5 2.Nf3 Nc6 3.Bb5) or Black (Sicilian Taimanov: 1.e4 c5 2.Nf3 e6 3.d4 cxd4 4.Nxd4 Nc6).
- Choose your opponent:
  - **Hybrid** (default): book moves where masters have been, then the prep repertoire, then the neural network.
  - **Network only**: the trained network on every move.
  - **Book only**: samples master moves by frequency, plays randomly once out of book.
- Choose how much variety the opponent plays with, or play the other opening against your own repertoire.

**Two feedback modes**
- **Live coaching:** after every move you see a verdict (Good / Inaccuracy / Mistake / Blunder), a "Why" section with one line each from Stockfish, master games, and your prep, a bar chart of what masters played, prep notes, and cited master games.
- **Review at the end:** just the board while you play. All feedback is held back until the review.

**End-of-game review**
- An overall grade, plus counts of good moves, inaccuracies, mistakes, and blunders for you and the opponent.
- Key moments: where you left your repertoire, where you left master practice, and your costliest move.
- Stockfish's evaluation of the final position, with an eval bar.
- A table of every move by both sides. Click any move to see it on the board and read why it was good or bad.

**Engine guard:** the network imitates masters, who rarely blunder, so it can miss the punishment for an amateur mistake. When you make a mistake, the opponent's candidate replies are checked by Stockfish, and a reply that wastes your error is rejected.

---

## How it works

```
               ┌──────────────────────────── backend (Python, FastAPI) ────────────────────────────┐
  React UI ───▶│  Agents: book / ResNet policy / hybrid ──▶ engine guard (Stockfish)               │
 (web/, Vite)  │  Feedback: triggers ──▶ facts (Stockfish + master stats + repertoire) ──▶ text    │
               │  Retrieval: exact position lookup + policy-embedding nearest neighbours           │
               └───────────────────────────────────────────────────────────────────────────────────┘
```

| Part | What it does |
|---|---|
| **Data** (`chess_trainer.data`) | Parses OTB master PGNs and opening-prep PGNs, keeps games that reach a repertoire root position, filters by rating (2500+ Ruy Lopez, 2400+ Taimanov), and splits 80/10/10 **by game** so the test set has positions the model has never seen. |
| **Book baseline** (`agents.book`) | Frequency lookup over training positions. The control. |
| **Learned policy** (`agents.policy`) | 6-block, 64-channel ResNet (~465k params) mapping a 19-plane board encoding to a distribution over moves, with an auxiliary value head. Trained with cross-entropy against the master's move, weighting winners' moves higher. |
| **Hybrid** (`agents.hybrid`) | Book if the position is known, else the prep repertoire, else the network. |
| **Retrieval** (`chess_trainer.rag`) | Finds master games that reached the exact position; falls back to nearest neighbours by policy embedding. |
| **Engine** (`chess_trainer.engine`) | Stockfish at depth 14, with every score cached in SQLite. |
| **Feedback** (`chess_trainer.feedback`) | Fires on events (left repertoire/book, eval swings, pawn-structure changes, trades, castling). Builds structured facts and renders deterministic text. An optional local LLM (Ollama) can rewrite it as prose. |
| **API** (`chess_trainer.api`) | FastAPI server with in-memory game sessions. Contract in `docs/API.md`. |
| **Web** (`web/`) | React + Vite + TypeScript UI. It never calls Stockfish or the model directly. |

### Results (strict test positions, never seen in training)

| | Book | Network | Hybrid |
|---|---:|---:|---:|
| Coverage (has a real move) | 0% | 100% | 100% |
| Top-1 agreement with the master's move, Ruy Lopez | 3.3% | 30.6% | 30.9% |
| Top-3 agreement, Ruy Lopez | 9.6% | 54.0% | 54.1% |
| Mean centipawn loss of top move, Ruy Lopez | 248.5 | 89.8 | 89.0 |

The book has nothing to say about unseen positions; the learned policy generalizes to them. Full tables are in `results/`.

---

## Running it

You need two terminals: one for the **backend** and one for the **web app**.

### Prerequisites

| Tool | Version | Used for |
|---|---|---|
| [uv](https://docs.astral.sh/uv/) | 0.11+ | Python 3.13 environment and packages for the backend |
| [Node.js](https://nodejs.org/) | 22+ | The web app |
| [pnpm](https://pnpm.io/) | 10+ | Web app packages (`npm install -g pnpm`) |
| [Stockfish](https://stockfishchess.org/download/) | 17+ | Grading moves and the engine guard |
| [Ollama](https://ollama.com/) | optional | LLM-written feedback (off by default) |

### Option A: just try the UI (no data, no Stockfish)

`scripts/mock_backend.py` serves the same API with a random-move opponent and fake feedback. It's the quickest way to see the interface, but the grades mean nothing.

```bash
# Terminal 1, from the repo root
uv run scripts/mock_backend.py
```

```bash
# Terminal 2
cd web
pnpm install
pnpm dev
```

Open http://localhost:5173.

### Option B: the full system

#### 1. Install the backend

```bash
cd backend
uv sync
```

#### 2. Point it at Stockfish

```bash
# macOS / Linux
export STOCKFISH_PATH="/path/to/stockfish"

# Windows PowerShell
$env:STOCKFISH_PATH="C:\path\to\stockfish.exe"
```

Set this in every terminal you run backend commands from.

#### 3. Add the raw data

The PGNs are not in the repo. Put them here (create the folders at the repo root):

```
data/
  raw/
    prep/      opening-prep PGNs (the repertoire)
    masters/   OTB master game PGNs
```

ChessBase `.cbh`/`.cbv` databases must be exported to PGN first.

#### 4. Build the dataset

```bash
cd backend
uv run python -m chess_trainer.data
```

This writes `data/processed/` (`games.parquet`, `positions.parquet`, `repertoire.json`) and a filter report to `results/data_stats.md`.

#### 5. Train the policy network

```bash
uv run python -m chess_trainer.agents.train --name resnet_main --resume
```

This runs on CPU and saves the best checkpoint to `data/checkpoints/resnet_main.pt`. `--resume` continues an interrupted run. Without a checkpoint the server still runs, but only the book opponent is available.

#### 6. Build the retrieval index (optional)

```bash
uv run python -m chess_trainer.rag --checkpoint resnet_main
```

The server builds this on first start if it's missing, so this step only saves startup time.

#### 7. Start the backend

```bash
uv run uvicorn chess_trainer.api.app:create_app --factory --port 8000
```

It takes about 10 seconds to load. Interactive API docs are at http://localhost:8000/docs.

#### 8. Start the web app

```bash
cd web
pnpm install
pnpm dev
```

Open http://localhost:5173. The main menu shows whether the backend is connected.

### Configuration

| Variable | Default | What it does |
|---|---|---|
| `STOCKFISH_PATH` | a Windows path on the original dev box | Path to the Stockfish binary. Set this. |
| `CHESS_TRAINER_DATA` | `<repo>/data` | Where raw, processed, cache, and checkpoint data live |
| `CHESS_TRAINER_CHECKPOINT` | `resnet_main` | Which checkpoint the server loads |
| `CHESS_TRAINER_GUARD` | `mistake` | When the engine guard checks the opponent's reply: `never`, `blunder`, `mistake`, `inaccuracy`, `always` |
| `CHESS_TRAINER_GUARD_TRIES` | `3` | Candidate replies tried before falling back to Stockfish's move |
| `CHESS_TRAINER_GUARD_MAX_LOSS` | `50` | Max centipawns a guarded reply may lose |
| `CHESS_TRAINER_CORS` | local dev ports | Comma-separated origins allowed to call the API |
| `CHESS_TRAINER_LLM` | off | Set to `ollama` to turn on LLM-written feedback |
| `CHESS_TRAINER_LLM_MODEL` | `qwen2.5:3b` | Ollama model (`ollama pull qwen2.5:3b` first) |
| `OLLAMA_HOST` | Ollama's default | Ollama server address |
| `VITE_API_URL` | `http://localhost:8000` | Web app's default backend URL, set at build time |

The backend URL can also be changed from the web app's main menu.

---

## Evaluation

From `backend/`:

```bash
# Coverage and move quality for one agent on the test split
uv run python -m chess_trainer.eval --agent hybrid --split test --checkpoint resnet_main

# Agents: book, book-weighted, policy, hybrid. Compare against earlier runs:
uv run python -m chess_trainer.eval --agent policy --split test --checkpoint resnet_main --compare book

# Retrieval relevance (precision@5, MRR)
uv run python -m chess_trainer.eval.retrieval --checkpoint resnet_main

# Feedback correctness (classification accuracy, best move, zero hallucinated citations)
uv run python -m chess_trainer.eval.feedback
```

Results are written to `results/<agent>-<split>/metrics.md` and `metrics.json`.

---

## Tests

```bash
# Backend
cd backend
uv run pytest
uv run ruff check .

# Web
cd web
pnpm test
pnpm typecheck
```

---

## Repo layout

```
backend/        Python package chess_trainer (uv, pytest)
  chess_trainer/
    data/       PGN ingest, filtering, split, repertoire tree
    agents/     book, ResNet policy, hybrid, engine guard, training
    rag/        exact + embedding retrieval
    engine/     Stockfish wrapper and cache
    feedback/   triggers, facts, template text, optional LLM
    eval/       evaluation harness
    api/        FastAPI app
  tests/
web/            React + Vite + TypeScript UI
  src/{api,components,lib,pages}/
data/           raw/, processed/, cache/, checkpoints/  (gitignored)
results/        evaluation outputs
docs/           API.md (API contract), PLAN.md (milestones)
scripts/        mock backend and helpers
```

---

## Hosting the UI on GitHub Pages

`.github/workflows/pages.yml` publishes `web/` on every push to `main`. Turn it on under **Settings → Pages → Source: GitHub Actions**. The published page still needs the backend running on your own machine, with the Pages origin allowed:

```bash
export CHESS_TRAINER_CORS="http://localhost:5173,https://codingtimeyog.github.io"
```

Chrome and Firefox let an https page call `http://localhost`; Safari doesn't, so use `pnpm dev` there.

---

## Scope (v1)

In scope: the Ruy Lopez for White and the Sicilian Taimanov for Black, the opening phase up to move 20, human vs. agent play, and review.

Not in scope: other openings, Lichess data, self-play or RL, accounts or saved games, middlegame and endgame play.