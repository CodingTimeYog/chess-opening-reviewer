# Web app

React + Vite + TypeScript front end for the opening trainer. It talks to the FastAPI
backend described in `docs/API.md`; it never runs Stockfish or the model itself.

## Run it locally

You need Node 22+ and pnpm 10. Start the backend first, from `backend/`:

```
uv run uvicorn chess_trainer.api.app:create_app --factory --port 8000
```

It needs `data/processed/`, `data/checkpoints/resnet_main.pt` and `STOCKFISH_PATH` set.
Then, from `web/`:

```
pnpm install
pnpm dev
```

Open http://localhost:5173. The menu shows whether the backend is connected.

## What works

- Main menu with the four planned modes. Only **Play** is built so far.
- Play setup: choose White (Ruy Lopez) or Black (Sicilian Taimanov). Under "More options":
  opponent (hybrid, network only, book only), how much variety the agent plays with,
  playing the other opening, starting from move one, and grading the agent's moves with
  Stockfish (on by default, so you can see how well it plays).
- Game: drag or click to move, promotion picker, last-move and legal-move highlights,
  move list with `?!` / `?` / `??` marks and where each agent move came from (book, prep,
  network), feedback and cited master games for the latest moves, a running scorecard of
  average centipawn loss for both sides, history browsing (click a move, or the arrow keys,
  End to return), flip board, play again.

## GitHub Pages

`.github/workflows/pages.yml` builds this folder and publishes it on every push to `main`
that changes `web/`. Turn it on once under Settings > Pages > Source: GitHub Actions.

The published page still needs the backend running **on your own machine**. Start the
backend with the Pages origin allowed:

```
# PowerShell
$env:CHESS_TRAINER_CORS="http://localhost:5173,https://codingtimeyog.github.io"
# bash
export CHESS_TRAINER_CORS="http://localhost:5173,https://codingtimeyog.github.io"
```

Chrome and Firefox allow an https page to call `http://localhost`; Chrome may ask
permission to access devices on your local network, which you should allow. Safari blocks
it, so use `pnpm dev` there. The backend URL can be changed from the menu
("Change backend URL"), for example if it runs on another port.

## Scripts

| Command | What it does |
|---|---|
| `pnpm dev` | dev server on port 5173 |
| `pnpm test` | vitest unit tests |
| `pnpm typecheck` | TypeScript check |
| `pnpm build` | production build in `dist/` |

Set `VITE_API_URL` at build time to change the default backend URL.
