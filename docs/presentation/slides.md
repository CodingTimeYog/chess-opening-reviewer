---
marp: true
theme: default
paginate: true
size: 16:9
title: Chess Opening Reviewer
style: |
  section { font-family: "Segoe UI", Helvetica, Arial, sans-serif; font-size: 27px; color: #1b1b1a; background: #fcfcfb; padding: 56px 64px; }
  h1 { font-size: 46px; color: #0b0b0b; margin-bottom: 0.3em; }
  h2 { font-size: 24px; color: #52514e; font-weight: 400; }
  strong { color: #c2410c; }
  table { font-size: 22px; }
  th { background: #eceae4; }
  code { background: #eceae4; }
  section.lead h1 { font-size: 60px; }
  .small { font-size: 20px; color: #52514e; }
  footer { color: #8a8983; }
footer: CS4710 Fall 2026 · Chess Opening Reviewer
---

<!-- _class: lead -->
<!-- _paginate: false -->

# Chess Opening Reviewer

## An opening trainer that learned from grandmaster games and cites them

Team: [names] · CS4710, Fall 2026

<!--
TIME 0:20 · SPEAKER A
One line: we built a trainer for two chess openings. The opponent is a neural network trained on master games, and every piece of feedback points at a real game.
Say who presents which half. A: problem, data, model, results. B: retrieval, feedback, demo, takeaways.
-->

---

# Opening study breaks the moment you leave the book

- **Opening books** list memorized lines. One unexpected reply and they say nothing.
- **Engines** give a number. They don't say what humans play here, or why.
- Players need both: a sparring partner that keeps playing, and feedback tied to real games.

<!--
TIME 0:45 · SPEAKER A
Rubric: problem and importance.
Concrete version: you memorize 15 moves of the Ruy Lopez, your opponent plays something else on move 8, and your book is silent. You ask Stockfish and get "+0.4". Neither helps you learn the plan.
Our own data shows how fast this happens: more than a third of the positions in held-out master games never appear in the training games (35% Ruy Lopez, 38% Taimanov). A lookup table has nothing to say about them.
-->

---

![bg right:52% fit](screenshots/03-play-setup.png)

# What we built

- White: **Ruy Lopez**. Black: **Sicilian Taimanov**.
- An opponent that learned from master games
- Feedback from three sources: Stockfish, master practice, your prep
- Every citation is a real game that reached your exact position

<!--
TIME 0:30 · SPEAKER A
Scope. Two openings, the first 20 moves, human against agent in a browser.
Three opponents to pick from: book only, network only, hybrid. Hybrid is the default.
Why only two openings: comes up in Q&A, see qa_prep.md. Short answer: depth over breadth, and the pipeline is opening-agnostic.
-->

---

# System architecture

| Layer | What it does |
|---|---|
| **Data** | 16,813 OTB games → 11,452 kept → one row per position |
| **Agents** | Book → 465K-param ResNet → Hybrid (book, then prep, then ResNet) |
| **Retrieval** | Exact position lookup, then policy-embedding neighbours |
| **Feedback** | 8 event triggers + Stockfish facts → deterministic text |
| **App** | FastAPI (in-memory sessions) ↔ React + Vite UI |

<span class="small">The browser never calls Stockfish or the model. Everything goes through 13 REST endpoints.</span>

<!--
TIME 0:50 · SPEAKER A
Walk top to bottom, one sentence per row.
Agents: the book is the control, a frequency table over training positions. The ResNet is 6 residual blocks, 64 channels, 465,441 parameters, input is 19 planes of 8x8, output is a distribution over legal moves. Trained on CPU in about 50 minutes.
Hybrid: use the book where the position occurs in training, else the prep repertoire, else the network. It never plays a random move.
The 8 triggers: left repertoire, left book, eval swing, structure shift, castled, queens off, minor piece trade, opening end.
Engine guard is on the demo slide, not here.
-->

---

# Data and splits: no leakage by construction

- 11,452 master games (5,180 Ruy Lopez at 2500+, 6,272 Taimanov at 2400+)
- Split 80/10/10 **by game**, never by position, seeded
- **Strict subset**: test positions that never occur in train
  - Ruy Lopez 7,114 of 20,427 · Taimanov 9,431 of 24,631
- Repertoire tree from 684 prep chapters: a move counts only if the position it is played from is on the repertoire path

<!--
TIME 0:50 · SPEAKER A
This slide is what makes "learning versus lookup" measurable.
Splitting by position would put move 12 of a game in train and move 13 in test. We split whole games.
Even so, early positions repeat across games, so we also report a strict subset: positions whose normalized FEN never appears in any training game. On strict positions a lookup table knows nothing, so any skill there is generalization.
A game belongs to an opening if it reaches the root position within 12 plies, matched by position, so transpositions count.
Prep filter: 885 chapters read, 684 kept (683 Ruy Lopez chapters, 1 Taimanov file), 16,230 positions in the tree. On the repertoire side only the author's first choice counts, and nothing below a rejected move.
-->

---

![bg right:55% fit](../../results/plots/strict_cpl.png)

# On unseen positions, the book collapses

Mean centipawn loss, strict test positions

- Book: **248 / 297**
- ResNet: **90 / 108**
- Hybrid: **89 / 108**

<span class="small">Ruy Lopez / Taimanov. 500 sampled positions each, Stockfish depth 14. Master moves: 10 / 14.</span>

<!--
TIME 1:10 · SPEAKER A
The headline result. Chart: results/plots/strict_cpl.png
On strict positions the book has 0% coverage, so it plays a random legal move and loses about 2.5 to 3 pawns a move. The network loses about 1.
Blunder rate (100+ centipawns) drops from 62.8% to 22.0% in the Ruy Lopez, 72.4% to 27.8% in the Taimanov.
Be honest about the gap that remains: masters lose 10 to 14 centipawns on the same positions. The network is far better than the book and far worse than a GM.
Also say the median: 24 and 31 centipawns. The mean is pulled up by a tail of bad misses. That tail is the tactical blind spot we come back to.
-->

---

![bg right:55% fit](../../results/plots/strict_agreement.png)

# Hybrid gets the best of both

- Seen positions: hybrid = book (CPL **3.5** vs ResNet 8.4)
- Strict positions: hybrid = ResNet (top-1 **30.9%** vs book 3.3%)
- All positions, top-1: **61.9%** vs 61.4% vs 52.3%
- Coverage: **100%** of positions vs 65% for the book

<span class="small">Ruy Lopez shown. Taimanov matches within a point.</span>

<!--
TIME 0:35 · SPEAKER A
Chart: results/plots/strict_agreement.png (results/plots/coverage.png is a backup).
Don't oversell: hybrid does not beat the network on unseen positions by a real margin (89.0 vs 89.8 CPL is noise). The claim is that it matches the better agent in each regime. In known theory it plays like the book, where the network alone gives away 5 extra centipawns. Off the book it is the network.
Tier usage on all test positions: book 65%, prep 0.3%, network 34.5%. On strict positions the network answers 99%.
Line coverage (10 known own moves in a row, top move is theory): hybrid 81.7%, book 81.3%, network alone 77.8% on the Ruy Lopez repertoire side.
-->

---

![bg right:55% fit](../../results/plots/ablations.png)

# Ablations: our two extras didn't help

- Dropping result weighting: strict CPL 89.9 / **101.5**
- Dropping the value head: **87.6 / 98.0**
- Main model: 89.8 / 108.2
- Top-1 moves by under one point

<span class="small">Validation loss bottoms at epoch 5, top-1 peaks at epoch 10: `results/plots/training_curves.png`</span>

<!--
TIME 0:55 · SPEAKER A
Charts: results/plots/ablations.png, and flip to results/plots/training_curves.png if time allows.
Say it plainly: both ablations match or slightly beat the main model on strict positions. One seed, 500 positions per opening, so the honest reading is "no measurable benefit", not "the ablations are better".
Why, as hypotheses:
1. Result weighting gives the loser's moves half weight. But in GM games the loser's first 20 moves are still theory. The game was lost later. So we down-weighted good data.
2. The value head predicts the game result from an opening position. Between 2500-rated players that is close to unpredictable, so it adds a noisy gradient to a small shared trunk.
Second finding, calibration versus accuracy: validation loss is lowest at epoch 5 (1.475) and climbs to 1.525 by epoch 10, while validation top-1 keeps rising from 59.95% to 61.37%. The model gets more often right and more overconfident when wrong. We pick the checkpoint by top-1 because evaluation uses the top move. The cost shows up when sampling: sampled CPL on strict Ruy Lopez is 114.9 against 89.8 for the top move.
-->

---

![bg right:44% fit](../../results/plots/feedback_confusion.png)

# Retrieval and feedback: exact match or nothing

- Retrieval precision@5, seen: **82%** (random: 4%)
- Strict: **4%**. Embeddings barely beat random
- Feedback class correct: **94.8%** of 4,829 cases
- Hallucinated citations: **0 of 9,393**

<span class="small">Backup chart: `results/plots/retrieval.png`</span>

<!--
TIME 0:55 · SPEAKER B
Charts: results/plots/feedback_confusion.png on the slide, results/plots/retrieval.png as backup.
Retrieval: when the position exists in the corpus, exact lookup finds it (MRR 1.0, precision 80%). When it doesn't, we fall back to nearest neighbours on the policy network's 64-dimensional embedding, and that gets 3.6% and 4.2%.
Why so low: the embeddings are anisotropic. Two random positions have cosine similarity 0.96. The top-5 neighbours average 0.994. Everything sits in a narrow cone, so "nearest" carries little information about pawn structure or plans. The embedding was trained to predict moves, not to compare positions.
What we did about it: the feedback text only ever cites games that reached the exact position. Neighbours are returned by the API as "similar games" but never cited. That is why 9,393 checked citations contain zero hallucinations, and text consistency with the facts is 100%, because the text is a template over structured facts.
Feedback accuracy detail: the live path uses two short Stockfish searches instead of scoring every legal move. Against the full search it gets the class right 94.8% of the time. The weak spot is the inaccuracy class at 73.2%, which sits on the 50-centipawn boundary. Blunders: 98.0%.
-->

---

![bg right:55% fit](screenshots/01-live-coaching.png)

# Live demo

1. Ruy Lopez as White against the hybrid
2. Five book moves: master bars and cited games
3. `8.c3`: left the repertoire
4. `9.h3??`: blunder, and the agent punishes it
5. Game review

<!--
TIME 1:30 · SPEAKER B
Follow demo_script.md exactly. It is a verified line with the variety setting on None so the agent's replies are the same every time.
If anything glitches, do not debug on stage. Switch to the screenshots on this slide and the next and narrate the same beats.
Mention the engine guard at step 4: the network imitates masters, and masters rarely face a blunder like 9.h3, so on its own the network often plays a normal developing move and lets you off. After a user mistake, Stockfish vets the network's candidates and rejects any that lose more than 50 centipawns.
-->

---

# Difficulties and what we learned

- **Imitation has a tactical blind spot.** Masters don't blunder, so the network never saw how to punish one. Fix: engine guard in live play.
- **Extras need evidence.** Result weighting and the value head cost time and bought nothing.
- **Accuracy is not calibration.** Best top-1 came 5 epochs after best loss.
- **A move-prediction embedding is a poor similarity metric.** So we cite exact matches only.

<!--
TIME 0:45 · SPEAKER B
Rubric: difficulties, honestly.
Blind spot: this is covariate shift. Training positions come from GM games. A club player's blunder creates a position outside that distribution, and behaviour cloning has no signal there. The strict numbers show the tail: median loss 24 centipawns, mean 89, 22% of top moves lose a pawn or more.
The guard is a live-play feature only. Every number in this deck was measured with the agents alone, no guard.
Engineering difficulty worth one sentence: scoring every legal move with Stockfish takes about 10 seconds a position, too slow for live play. We split it: a full cached search for evaluation, two short searches for live feedback, and then measured what the shortcut costs (94.8% agreement).
-->

---

<!-- _class: lead -->

# Future work and questions

- Contrastive embeddings so "similar games" mean something
- Calibrate the policy (temperature scaling) for better sampled play
- More openings: the pipeline only needs a root position and prep PGNs
- Watch mode and an in-app game viewer

<!--
TIME 0:20 · SPEAKER A or B
Don't read the list. Pick one: "the first thing we'd fix is retrieval for unseen positions".
Then open for questions. Both speakers have qa_prep.md.
Watch mode exists in the backend API already; the UI for it is not built. The menu shows it as "Coming later".
-->

---

![bg right:55% fit](screenshots/02-game-review.png)

# Backup: the review screen

- Overall grade and counts per side
- Key moments: left repertoire, left master practice, costliest move
- Stockfish's final evaluation
- Every move clickable, with its feedback

<!--
BACKUP, not in the time budget · SPEAKER B
Show this only if the live demo fails or is cut short, together with the screenshot on the demo slide.
Tell the audience the game ended on its own: the opening phase ends at move 20, or three own moves after you leave both book and repertoire.
-->
