# Q&A prep

Short answers first, then the numbers behind them. Every number comes from `results/` or
`data/checkpoints/*.history.json`. "Strict" means test positions that never occur in any
training game. Pairs of numbers are Ruy Lopez / Sicilian Taimanov.

## Scope and data

**Why only two openings?**
Depth over breadth. Each opening needs prep PGNs, a few thousand strong games, and a full
Stockfish pass over the test set. We dropped the Italian and Lichess data on Nov 25 to
finish all four metrics properly. Nothing in the code is specific to these openings: an
opening is a root position plus prep files. A game belongs to it if it reaches the root
within 12 plies.

**Is 11,452 games enough?**
For imitation inside two openings, yes: 360,049 training positions for a 465K-parameter
model. The network reaches 61% top-1 on all test positions and 30% on strict ones. It is not
enough for tactics, which is the blind spot we report.

**Why different rating floors (2500 and 2400)?**
At 2500+ the Taimanov had 2,419 games. Dropping the floor to 2400 gave 6,272. The filter
funnel is in `results/data_stats.md`.

**How did you prevent data leakage?**
Three things.
1. The split is by game, 80/10/10, seeded. No game has positions in two splits.
2. Early positions repeat across games, so we also report the strict subset: 7,114 of 20,427
   Ruy Lopez test positions and 9,431 of 24,631 Taimanov ones. On those a lookup table knows
   nothing. The book's coverage there is exactly 0%.
3. The retrieval eval index holds training games only. The book and the hybrid's book tier
   are built from train only. The checkpoint was picked on validation, never on test.

**Could the strict positions still be "almost seen"?**
Yes, and we say so. A strict position can differ from a training position by one move. That
is the point of the experiment: a book gets 3% top-1 on them and the network gets 30%, so
the network transfers what it learned to nearby positions.

**What does "in repertoire" mean?**
The prep tree stores every move the prep files discuss. On the repertoire side only the
author's first choice counts, never a move marked `?`, `?!` or `??`, and only if the
position it is played from is itself on the repertoire path. On the opponent's side every
branch counts. 885 chapters read, 684 kept, 16,230 positions.

## Model and results

**Why does the hybrid beat both standalone agents?**
It matches the better one in each regime. On seen positions it is the book (CPL 3.5 / 5.8,
where the network alone gives 8.4 / 13.4). On strict positions it is the network (89.0 /
107.9 against the book's 248.5 / 297.2). On all positions its top-1 is 61.9% / 61.4%,
against 61.4% / 60.9% for the network and 52.3% / 51.1% for the book. On strict positions
alone, hybrid and network are a tie: the prep tier answers under 1% of them.

**Why did both ablations match or beat the main model?**
On strict positions, mean CPL: main 89.8 / 108.2, unweighted 89.9 / 101.5, no value head
87.6 / 98.0. Top-1 differs by under a point. One seed and 500 positions per opening, so we
read it as "no measurable benefit from either extra", not as a win for the ablations.
Our explanations, which we have not tested further:
- Result weighting halves the weight of the loser's moves. In GM games the loser's opening
  moves are still theory. The loss came later. We down-weighted good data.
- The value head predicts the result from an opening position. Between 2500-rated players
  that is close to noise, and the gradient shares a small trunk with the policy.

**So why is the main model still the one in the app?**
It was trained and evaluated first, and the differences are inside the noise. If we had
another week we would run three seeds each and ship the no-value-head model if it held up.

**Validation loss was best at epoch 5. Why use epoch 10?**
Validation loss bottoms at 1.475 in epoch 5 and rises to 1.525 by epoch 10. Validation top-1
keeps rising, 59.95% to 61.37%. The model keeps getting the top move right more often while
becoming overconfident when wrong. We evaluate the top move, so we select on top-1. The cost
shows when sampling: on strict Ruy Lopez positions, sampling from the policy loses 114.9
centipawns against 89.8 for the top move. Live play limits this by sampling from the top 5
only. Temperature scaling is the obvious fix and is in future work.

**30% top-1 on strict positions sounds low.**
Openings often have several good moves, so matching the one a master picked is a hard
target. Top-3 is 54% / 53%. The median centipawn loss of the top move is 24 / 31, so the
typical move is fine. The mean of 90 / 108 comes from a tail: 22% / 28% of top moves lose a
pawn or more.

**Why behaviour cloning and not reinforcement learning?**
The goal is a sparring partner that plays what humans play in these openings, with moves we
can tie to master games. Self-play optimizes winning, drifts away from human theory, and
needs far more compute than one laptop CPU. Our model trains in about 50 minutes.

**Why not just let Stockfish play the moves?**
Stockfish plays the engine's line every time. A trainer has to show you the replies human
opponents choose, with realistic variety, and say when you left theory. Stockfish also has
no notion of your repertoire. We use it for what it is good at: grading moves and punishing
blunders.

**Why not have an LLM play or write the feedback?**
An LLM picking moves has no guarantee of legality or quality, and an LLM writing feedback
can invent games. Our feedback is a template over structured facts, so it is checkable:
100% of 4,829 texts were consistent with their facts and 0 of 9,393 citations were
hallucinated. An optional local LLM layer (Ollama) exists behind a flag. It only rewrites
the template's facts, the template text is always returned next to it, and it is off by
default. We do not report numbers for it.

## Retrieval and feedback

**Why is strict retrieval precision only about 4%?**
Precision@5 is 81.8% / 81.0% on seen positions and 3.6% / 4.2% on strict ones (random: 0.0%
/ 0.3%). On seen positions exact lookup does the work. On strict ones there is no exact
match, so we fall back to cosine similarity on the policy network's 64-dimensional
embedding, and those embeddings are anisotropic: two random positions have cosine 0.96 and
the top-5 neighbours average 0.994. Everything sits in a narrow cone. The embedding was
trained to predict the next move, not to tell positions apart. Our relevance test is also
strict: same ECO code and same next master move.

**Then how are there zero hallucinated citations?**
Feedback only ever cites games that reached the exact position. Embedding neighbours are
returned by the API as "similar games" and are never cited. When no game reached the
position, the text says so. The eval checked 9,393 citations: every game exists in the
corpus and reached the position.

**How accurate is the mistake feedback?**
Against a full Stockfish search over every legal move at depth 14: the class (good,
inaccuracy, mistake, blunder) is right 94.8% of the time, 98.0% for blunders, 73.2% for
inaccuracies, which sit on the 50-centipawn boundary. The best move is named exactly 69.6%
of the time and within 10 centipawns of best 91.0% of the time. The gap exists because live
feedback uses two short searches instead of the 10-second full search.

**What are the eight triggers?**
Left repertoire, left book, eval swing (50, 100, 200 centipawns), pawn-structure shift,
castled, queens off, minor-piece trade, and opening end.

## The engine guard

**What is the tactical blind spot?**
Covariate shift. The network only saw positions from master games. A club player's blunder
creates a position masters never reach, and the network often answers with a normal
developing move that lets the blunder go. In our demo line after 9.h3 dxe4 10.d4, the
network's first two choices lost 157 and 388 centipawns.

**How does the guard work?**
After a user move graded mistake or worse, the agent proposes up to three moves from its own
distribution. Stockfish scores each against its best move and rejects any that lose more
than 50 centipawns. If all three fail, Stockfish's move is played. Otherwise the agent's own
move stands. The decision and every attempt are logged on the move record.

**Doesn't that taint the evaluation?**
No. The guard lives in the API's play path only. The evaluation harness calls
`agent.policy(board)` directly on held-out master positions and never constructs a guard.
Every number in the deck is the raw agent. The guard also only switches on after a user
mistake, which does not occur in master-game evaluation positions.

**Isn't the guarded agent just Stockfish?**
Only when it has to be. The agent still chooses what to try. In the demo line Stockfish
overrode it on one move, accepted its first choice on another, and accepted its third choice
on another.

## Engineering

**How do the frontend and backend connect?**
The React app calls a FastAPI server over REST. It never runs Stockfish or the model. The
contract is in `docs/API.md` and exported to `web/src/api/openapi.json`. Sessions are held
in memory.

**How is it tested?**
163 backend tests (pytest) and 40 frontend tests (vitest), written test-first. Every eval
run records its seed and git sha.

**What would you do next?**
Train a contrastive embedding for retrieval, calibrate the policy, run the ablations over
several seeds, and build the watch mode UI on the endpoint that already exists.

## Numbers to have in your head

| | Ruy Lopez | Taimanov |
|---|---:|---:|
| Games (train / test) | 4,144 / 518 | 5,018 / 627 |
| Strict test positions | 7,114 of 20,427 | 9,431 of 24,631 |
| Strict CPL: book → ResNet → hybrid | 248.5 → 89.8 → 89.0 | 297.2 → 108.2 → 107.9 |
| Strict top-1: book → ResNet → hybrid | 3.3% → 30.6% → 30.9% | 3.1% → 29.8% → 30.0% |
| Strict blunder rate: book → ResNet | 62.8% → 22.0% | 72.4% → 27.8% |
| Master move CPL on strict positions | 9.8 | 13.8 |
| Retrieval precision@5, seen / strict | 81.8% / 3.6% | 81.0% / 4.2% |

Feedback: 94.8% class accuracy, 0 of 9,393 hallucinated citations. Model: 465,441
parameters, 10 epochs, about 50 minutes on a laptop CPU.
