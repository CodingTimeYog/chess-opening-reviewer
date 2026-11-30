# Presentation package

| File | What it is |
|---|---|
| `slides.md` | The deck, in Marp markdown. 12 slides plus one backup. Speaker notes and time budgets are in the `<!-- -->` comment under each slide. |
| `slides.html` | The deck rendered. Open it in a browser, press `P` for presenter view with notes. |
| `demo_script.md` | The 90-second live demo, a pre-talk checklist, the fallback plan, and the screenshots to capture. |
| `qa_prep.md` | Short answers to likely questions, with the numbers. |
| `screenshots/` | Three placeholder images. Replace them with real captures, same filenames. |

## Rendering

```
cd docs/presentation
npx @marp-team/marp-cli slides.md -o slides.html
npx @marp-team/marp-cli slides.md --pdf --allow-local-files -o slides.pdf
npx @marp-team/marp-cli slides.md --pptx --allow-local-files -o slides.pptx
```

Or install the "Marp for VS Code" extension and open `slides.md`. The HTML file loads the
charts and screenshots by relative path, so keep it in this folder.

Regenerate the charts after any new eval run, from `backend/`:

```
uv run python -m chess_trainer.eval.plots
```

## Slide map, rubric and timing

Total 9:25 for an 8 to 10 minute slot. Speaker A covers the ML half, speaker B the app half.

| # | Slide | Rubric item | Speaker | Time | Visual |
|---|---|---|---|---:|---|
| 1 | Title | Polish | A | 0:20 | none |
| 2 | Opening study breaks when you leave the book | Problem and importance | A | 0:45 | none |
| 3 | What we built | Problem and importance (scope) | A | 0:30 | `screenshots/03-play-setup.png` |
| 4 | System architecture | Approach | A | 0:50 | table |
| 5 | Data and splits | Approach | A | 0:50 | none |
| 6 | On unseen positions, the book collapses | Progress (move quality) | A | 1:10 | `results/plots/strict_cpl.png` |
| 7 | Hybrid gets the best of both | Progress (coverage, agreement) | A | 0:35 | `results/plots/strict_agreement.png` |
| 8 | Ablations | Difficulties | A | 0:55 | `results/plots/ablations.png`, then `training_curves.png` |
| 9 | Retrieval and feedback | Progress (retrieval, feedback) | B | 0:55 | `results/plots/feedback_confusion.png` |
| 10 | Live demo | Delivery | B | 1:30 | live app, fallback `screenshots/01-live-coaching.png` |
| 11 | Difficulties and what we learned | Difficulties | B | 0:45 | none |
| 12 | Future work and questions | Q&A | A or B | 0:20 | none |
| 13 | Backup: the review screen | Demo fallback | B | not budgeted | `screenshots/02-game-review.png` |

Charts not on a slide, kept as backups for questions: `results/plots/coverage.png`,
`results/plots/retrieval.png`, `results/plots/training_curves.png`.

## Where each number comes from

| Number | Source |
|---|---|
| Game and position counts, strict subset sizes, prep chapters | `results/data_stats.md` |
| Book, ResNet, hybrid coverage, agreement, centipawn loss | `results/{book,resnet-main,hybrid}-test/metrics.md` |
| Ablations | `results/{resnet-unweighted,resnet-no-value}-test/metrics.md` |
| Retrieval precision and MRR | `results/retrieval-test/metrics.md` |
| Feedback accuracy, 0 of 9,393 hallucinated citations | `results/feedback-test/metrics.md` |
| Epoch-by-epoch loss and top-1, training time | `data/checkpoints/resnet_main.history.json` (not in git) |
| Embedding cosine: 0.961 random pairs, 0.994 top-5 neighbours | Measured Nov 29 on `data/processed/retrieval_train.npz` (147,199 positions, 64 dimensions, 200,000 random pairs, 2,000 queries). Not in a results file yet. |
| Demo line, feedback text, guard attempts | Played through the live API on Nov 29, hybrid agent, temperature 0 |

## Before presenting

1. Capture the three screenshots (list at the bottom of `demo_script.md`) and re-render.
2. Put your names on slide 1.
3. Rehearse once with a timer. The first cut if you run long is slide 7.
