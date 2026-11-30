## resnet-unweighted vs book, resnet-main on strict positions (test split, never seen in train)

Agreement and coverage use every strict position (Ruy Lopez 7,114, Sicilian Taimanov 9,431); the Stockfish rows use the same seeded sample for every agent.

| | Ruy Lopez: book | Ruy Lopez: resnet-main | Ruy Lopez: resnet-unweighted | Sicilian Taimanov: book | Sicilian Taimanov: resnet-main | Sicilian Taimanov: resnet-unweighted |
|---|---:|---:|---:|---:|---:|---:|
| position coverage (non-fallback) | 0.0% | 100.0% | 100.0% | 0.0% | 100.0% | 100.0% |
| Top-1 agreement with master | 3.3% | 30.6% | 31.2% | 3.1% | 29.8% | 30.1% |
| Top-3 agreement with master | 9.6% | 54.0% | 54.3% | 9.0% | 52.8% | 53.1% |
| mean CPL, top move | 248.5 | 89.8 | 89.9 | 297.2 | 108.2 | 101.5 |
| median CPL, top move | 176.5 | 24.5 | 19.0 | 242.0 | 33.0 | 33.0 |
| blunder rate (CPL >= 100), top move | 62.8% | 22.0% | 22.0% | 72.4% | 27.8% | 26.0% |
| mean WDL expectation loss, top move | 0.325 | 0.138 | 0.128 | 0.359 | 0.153 | 0.149 |
| mean CPL, sampling from the policy | 247.6 | 114.9 | 110.0 | 282.1 | 132.1 | 128.3 |
| mean CPL of the master's move (reference) | 9.8 | 9.8 | 9.8 | 13.8 | 13.8 | 13.8 |

## resnet-unweighted vs book, resnet-main: all positions and the seen sample

Agreement is over every held-out position; the Stockfish rows are the sample of positions that also occur in train.

| | Ruy Lopez: book | Ruy Lopez: resnet-main | Ruy Lopez: resnet-unweighted | Sicilian Taimanov: book | Sicilian Taimanov: resnet-main | Sicilian Taimanov: resnet-unweighted |
|---|---:|---:|---:|---:|---:|---:|
| Top-1 agreement with master, all positions | 52.3% | 61.4% | 61.4% | 51.1% | 60.9% | 61.1% |
| Top-3 agreement with master, all positions | 65.1% | 81.3% | 81.5% | 60.8% | 78.6% | 78.7% |
| mean CPL, top move | 3.5 | 8.4 | 7.3 | 5.8 | 13.4 | 13.0 |
| median CPL, top move | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| blunder rate (CPL >= 100), top move | 0.0% | 1.4% | 0.8% | 0.0% | 2.0% | 2.4% |
| mean WDL expectation loss, top move | 0.006 | 0.012 | 0.011 | 0.015 | 0.025 | 0.022 |
| mean CPL, sampling from the policy | 4.4 | 18.9 | 18.5 | 7.2 | 25.1 | 25.1 |
| mean CPL of the master's move (reference) | 4.2 | 4.2 | 4.2 | 7.9 | 7.9 | 7.9 |

# Opening coverage: resnet-unweighted agent, test split

Git `9077b4d`, seed 0. Definitions are in `chess_trainer/eval/coverage.py`.

## Position coverage (non-fallback move)

| | Ruy Lopez | Sicilian Taimanov |
|---|---:|---:|
| all positions | 100.0% (20,427 / 20,427) | 100.0% (24,631 / 24,631) |
| strict positions (never seen in train) | 100.0% (7,114 / 7,114) | 100.0% (9,431 / 9,431) |

## Line coverage (at least 10 consecutive known own moves)

| | Ruy Lopez | Sicilian Taimanov |
|---|---:|---:|
| agent on the repertoire side | 77.8% (403 / 518) | 71.9% (448 / 623) |
| mean depth, repertoire side | 12.35 | 11.33 |
| agent on the opponent side | 73.5% (381 / 518) | 79.0% (495 / 627) |
| mean depth, opponent side | 12.00 | 11.78 |

## Prep coverage (repertoire side to move, prep tree has a repertoire move)

| | Ruy Lopez | Sicilian Taimanov |
|---|---:|---:|
| positions | 36.8% (3,761 / 10,223) | 37.4% (4,606 / 12,303) |

## Move quality: agreement with the master move (every held-out position)

| | Ruy Lopez, all | Ruy Lopez, strict | Sicilian Taimanov, all | Sicilian Taimanov, strict |
|---|---:|---:|---:|---:|
| positions | 20,427 | 7,114 | 24,631 | 9,431 |
| Top-1 agreement | 61.4% | 31.2% | 61.1% | 30.1% |
| Top-3 agreement | 81.5% | 54.3% | 78.7% | 53.1% |

Sanity checks over 45,058 positions: 0 policies containing an illegal move, 0 policies that are empty or do not sum to 1, 0 illegal master moves.

## Move quality: Stockfish depth 14 (seeded sample of distinct positions, seed 0)

| | Ruy Lopez, seen | Ruy Lopez, strict | Sicilian Taimanov, seen | Sicilian Taimanov, strict |
|---|---:|---:|---:|---:|
| positions | 500 | 500 | 500 | 500 |
| out of book (fallback) | 0.0% | 0.0% | 0.0% | 0.0% |
| mean CPL, top move | 7.3 | 89.9 | 13.0 | 101.5 |
| median CPL, top move | 0.0 | 19.0 | 0.0 | 33.0 |
| blunder rate (CPL >= 100), top move | 0.8% | 22.0% | 2.4% | 26.0% |
| mean WDL expectation loss, top move | 0.011 | 0.128 | 0.022 | 0.149 |
| mean CPL, sampled | 18.5 | 110.0 | 25.1 | 128.3 |
| median CPL, sampled | 7.4 | 69.8 | 10.1 | 84.1 |
| blunder rate (CPL >= 100), sampled | 3.9% | 28.1% | 5.3% | 33.5% |
| mean WDL expectation loss, sampled | 0.029 | 0.160 | 0.044 | 0.182 |
| mean CPL, master | 4.2 | 9.8 | 7.9 | 13.8 |
| median CPL, master | 0.0 | 0.0 | 0.0 | 0.0 |
| blunder rate (CPL >= 100), master | 0.0% | 0.4% | 0.2% | 1.8% |
| mean WDL expectation loss, master | 0.008 | 0.019 | 0.020 | 0.032 |

`top move`: the agent's most probable move (a uniform fallback is one seeded random legal move). `sampled`: expectation over the agent's whole policy. `master`: the move actually played, for reference. For `sampled`, the median is over per-position expected CPL.
