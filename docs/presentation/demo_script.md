# Live demo script (90 seconds)

The line below was played through the real backend on Nov 29 with the hybrid opponent and
variety set to None. With variety on None the agent plays its top move, so its replies are
the same every run. Rehearse it once on the presenting laptop anyway.

## Before the talk (10 minutes early)

1. Terminal 1, from `backend/`:
   `uv run uvicorn chess_trainer.api.app:create_app --factory --port 8000`
   Wait for "Application startup complete" (about 10 seconds).
2. Terminal 2, from `web/`: `pnpm install` (once per machine), then `pnpm dev`.
3. Open http://localhost:5173. The menu must say "Backend connected".
4. Play the whole line below once. This fills the Stockfish cache, so every move on stage
   answers in well under a second.
5. In that warm-up game, open "Master games from this position" on move 5 and click
   "View on Lichess" once. The import is remembered in the browser, so the click on stage
   opens instantly. Close the Lichess tab.
6. Press "Change settings" so the setup screen is ready. Zoom the browser to 125%.
7. Keep `slides.md` open on the demo slide in another window for the fallback.

Do not restart the backend after the warm-up. Sessions live in memory.

## The script

| Time | Do | Say |
|---|---|---|
| 0:00 | Setup screen. White is selected. Open "More options", set "Variety in the agent's moves" to **None**. Press Start game. | "I'm White in the Ruy Lopez against the hybrid agent. We start from the opening position, and Black has already answered 3...a6." |
| 0:10 | Play **Ba4**, **O-O**, **Re1**, **Bb3** quickly. Black replies Nf6, Be7, b5, O-O. | "These are book moves. Each of mine is graded Good, and the tag on Black's moves says Book: masters played them from this exact position." |
| 0:25 | Point at the panel for your last move: the bar chart and "Master games from this position". Expand it. Click "View on Lichess" only if the venue has internet. | "The bars are what masters played here: Bb3 in all 1,122 games. The cited games are real ones from our corpus that reached this exact position, like Carlsen against Aronian, 2013." |
| 0:40 | Play **c3**. Black replies **d5**. | "8.c3 is the engine's first choice, but my prep plays 8.a4 to avoid the Marshall. The trainer flags that I left my repertoire and quotes the prep author's note. Black answers 8...d5, the Marshall, which 71% of masters played here." |
| 0:55 | Play **h3**. Black replies **dxe4**. | "Now a real mistake. 9.h3 loses about 2.9 pawns. Stockfish prefers exd5, and so did 144 of the 149 master games that got here. Three things fired at once: left master practice, an engine swing, and a pawn-structure change. Black's reply is tagged Network: we're out of the book, so the network chose it, and the engine guard checked it before it was played." |
| 1:15 | Press **Finish and review**. Click the "Your costliest move" key moment. | "The review grades the game, lists the key moments, and every move is clickable." |
| 1:30 | Back to slides. | |

Notes for the presenter:

- After 9.h3 the game ends on its own two user moves later: the opening phase stops three
  own moves after you leave both book and repertoire. "Finish and review" gets you there
  sooner.
- If you want to show the guard rejecting moves, keep playing **d4** after 9...dxe4. In the
  verified run the network's first two choices (exd3, Bb7) were rejected for losing 157 and
  388 centipawns, and it played exf3. The UI does not display the guard log, so say it out
  loud or skip it.
- "Take back" undoes your last move and the reply if you misclick.

## If something glitches

| Problem | What to do |
|---|---|
| Menu says "No backend" | Press Retry once. If still down, go to the fallback. Do not restart servers on stage. |
| "The backend restarted, so this game is gone" | Press "Play again". It starts a new game with the same settings. |
| A move hangs for more than 5 seconds | Narrate over it for a moment. If it doesn't return, go to the fallback. |
| Moves feel about 2 seconds slow | On the menu, "Change backend URL" to `http://127.0.0.1:8000`. Check this in rehearsal, not on stage. |
| "View on Lichess" fails or is blocked | Skip it. Say "this opens the game on Lichess at this position". It needs internet and Lichess limits imports per hour. |
| Agent plays a different move than the script | Variety wasn't set to None. Keep going and narrate what you see: book tag, feedback, citations. The beats still work. |
| Nothing works | Fallback: the two demo screenshots in the deck (`screenshots/01-live-coaching.png`, `screenshots/02-game-review.png`). Narrate the same five beats over them. Record a 90-second screen capture of the warm-up run as a second fallback. |

## Screenshots to capture during the warm-up run

Save them over the placeholders in `docs/presentation/screenshots/`, same filenames.

1. `01-live-coaching.png`: the game page right after 9.h3 dxe4, showing the board, the move
   list with the `??` mark, the Blunder badge with the "Why" lines, and Black's reply tagged
   Network.
2. `02-game-review.png`: the review screen for the same game, with the grade header,
   scorecard, key moments, and the move table.
3. `03-play-setup.png`: the setup screen with "More options" open, showing the side picker,
   the feedback modes, and the three opponents.

For slide 2 of the demo you may prefer a shot taken after move 7 (Bb3), with the master-move
bars and the cited games expanded. Save it as `01-live-coaching.png` if it reads better.
