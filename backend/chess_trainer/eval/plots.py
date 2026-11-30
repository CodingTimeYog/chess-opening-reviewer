"""Charts for the report and slides, drawn from the eval outputs.

`uv run python -m chess_trainer.eval.plots` reads `results/<run>-test/metrics.json` and the
training histories in `data/checkpoints/`, and writes PNGs to `results/plots/`. A chart
whose inputs are missing is skipped, so the command works on a partial set of runs.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from chess_trainer import config  # noqa: E402

OPENINGS = {"ruy_lopez": "Ruy Lopez", "taimanov": "Sicilian Taimanov"}
# One colour per agent, the same in every chart.
COLORS = {
    "book": "#2a78d6",
    "resnet-main": "#eb6834",
    "hybrid": "#1baf7a",
    "resnet-unweighted": "#6250d6",
    "resnet-no-value": "#008300",
    "master": "#8a8983",
}
LABELS = {
    "book": "Book",
    "resnet-main": "ResNet",
    "hybrid": "Hybrid",
    "resnet-unweighted": "Unweighted",
    "resnet-no-value": "No value head",
    "master": "Master move",
}
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
AGENTS = ("book", "resnet-main", "hybrid")
ABLATIONS = ("resnet-main", "resnet-unweighted", "resnet-no-value")

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.size": 12,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": GRID,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
    }
)


def _load(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _runs(results: Path, names: tuple[str, ...]) -> dict[str, dict]:
    loaded = {n: _load(results / f"{n}-test" / "metrics.json") for n in names}
    return {n: m for n, m in loaded.items() if m}


def _grouped_bars(ax, groups, series, fmt="{:.0f}", ylabel=""):
    """`series`: list of (key, [value per group]). Bars are labelled with their values."""
    width = 0.8 / len(series)
    for i, (key, values) in enumerate(series):
        xs = [g + (i - (len(series) - 1) / 2) * width for g in range(len(groups))]
        bars = ax.bar(xs, values, width * 0.92, color=COLORS[key], label=LABELS[key])
        ax.bar_label(
            bars, labels=[fmt.format(v) for v in values], padding=3, color=INK, fontsize=11
        )
    ax.set_xticks(range(len(groups)), groups)
    ax.set_ylabel(ylabel)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.margins(y=0.15)


def _save(fig, out: Path, name: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def _legend(fig, ax):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.02),
        ncols=len(labels),
        frameon=False,
    )


def _engine(m, opening, stratum, who="top_move"):
    return m["quality"]["engine"]["openings"][opening][stratum][who]["mean_cpl"]


def _agree(m, opening, stratum, key):
    return m["quality"]["agreement"]["openings"][opening][stratum][key]


def plot_strict_cpl(runs, out):
    fig, ax = plt.subplots(figsize=(9, 4.8))
    series = [(n, [_engine(runs[n], o, "strict") for o in OPENINGS]) for n in runs]
    first = next(iter(runs.values()))
    series.append(("master", [_engine(first, o, "strict", "master") for o in OPENINGS]))
    _grouped_bars(
        ax, list(OPENINGS.values()), series, ylabel="mean centipawn loss (lower is better)"
    )
    ax.set_title("Unseen positions: centipawn loss of each agent's top move", pad=14)
    _legend(fig, ax)
    return _save(fig, out, "strict_cpl.png")


def plot_strict_agreement(runs, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for ax, (stratum, title) in zip(
        axes,
        (("all", "All test positions"), ("strict", "Strict: never seen in train")),
        strict=True,
    ):
        series = [(n, [_agree(runs[n], o, stratum, "top1") for o in OPENINGS]) for n in runs]
        _grouped_bars(ax, list(OPENINGS.values()), series, fmt="{:.1f}")
        ax.set_title(title, fontsize=12)
    axes[0].set_ylabel("top-1 agreement with the master move (%)")
    _legend(fig, axes[0])
    return _save(fig, out, "strict_agreement.png")


def plot_coverage(runs, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for ax, (stratum, title) in zip(
        axes,
        (("all", "All test positions"), ("strict", "Strict: never seen in train")),
        strict=True,
    ):
        series = [
            (n, [runs[n]["coverage"]["openings"][o]["positions"][stratum]["pct"] for o in OPENINGS])
            for n in runs
        ]
        _grouped_bars(ax, list(OPENINGS.values()), series)
        ax.set_title(title, fontsize=12)
    axes[0].set_ylabel("positions with a non-fallback move (%)")
    _legend(fig, axes[0])
    return _save(fig, out, "coverage.png")


def plot_ablations(runs, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    cpl = [(n, [_engine(runs[n], o, "strict") for o in OPENINGS]) for n in runs]
    top1 = [(n, [_agree(runs[n], o, "strict", "top1") for o in OPENINGS]) for n in runs]
    _grouped_bars(axes[0], list(OPENINGS.values()), cpl, fmt="{:.1f}", ylabel="mean centipawn loss")
    _grouped_bars(
        axes[1], list(OPENINGS.values()), top1, fmt="{:.1f}", ylabel="top-1 agreement (%)"
    )
    axes[0].set_title("Strict positions: CPL (lower is better)", fontsize=12)
    axes[1].set_title("Strict positions: top-1 (higher is better)", fontsize=12)
    _legend(fig, axes[0])
    return _save(fig, out, "ablations.png")


def plot_training(history, out):
    epochs = history["epochs"]
    xs = [e["epoch"] for e in epochs]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    panels = (("loss", "Loss", min), ("top1", "Top-1 accuracy (%)", max))
    for ax, (key, title, best) in zip(axes, panels, strict=True):
        val = [e[f"val_{key}"] for e in epochs]
        ax.plot(xs, [e[f"train_{key}"] for e in epochs], color=MUTED, lw=2, ls="--", label="train")
        ax.plot(xs, val, color=COLORS["resnet-main"], lw=2, label="validation")
        i = val.index(best(val))
        ax.plot(xs[i], val[i], "o", ms=9, color=COLORS["resnet-main"], mec=SURFACE, mew=2)
        low = best is min
        ax.annotate(
            f"val {'min' if low else 'max'}: epoch {xs[i]} ({val[i]:.2f})",
            (xs[i], val[i]),
            textcoords="offset points",
            xytext=(0, -24 if low else 14),
            ha="center" if low else "right",
            color=INK,
            bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 2},
        )
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("epoch")
        ax.set_xticks(xs)
        ax.yaxis.grid(True, color=GRID)
        ax.tick_params(length=0)
        ax.margins(y=0.15)
    _legend(fig, axes[0])
    return _save(fig, out, "training_curves.png")


def plot_retrieval(metrics, out):
    methods = (
        ("random", "Random control", "#8a8983"),
        ("exact", "Exact lookup", "#2a78d6"),
        ("hybrid", "Exact + embeddings", "#1baf7a"),
    )
    groups = [(o, s) for o in OPENINGS for s in ("seen", "strict")]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    width = 0.8 / len(methods)
    for i, (key, label, color) in enumerate(methods):
        values = [metrics["methods"][key]["openings"][o][s]["precision"] for o, s in groups]
        xs = [g + (i - 1) * width for g in range(len(groups))]
        bars = ax.bar(xs, values, width * 0.92, color=color, label=label)
        ax.bar_label(bars, labels=[f"{v:.1f}" for v in values], padding=3, color=INK, fontsize=11)
    ax.set_xticks(range(len(groups)), [f"{OPENINGS[o]}\n{s}" for o, s in groups])
    ax.set_ylabel("precision@5 (%)")
    ax.set_title("Retrieval relevance: exact lookup carries it, embeddings add little", pad=14)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.margins(y=0.15)
    _legend(fig, ax)
    return _save(fig, out, "retrieval.png")


def plot_confusion(metrics, out):
    classes = ("good", "inaccuracy", "mistake", "blunder")
    rows = [[metrics["confusion"][t][f] for f in classes] for t in classes]
    shares = [[v / max(sum(r), 1) for v in r] for r in rows]
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            ax.text(
                j,
                i,
                f"{v:,}",
                ha="center",
                va="center",
                color="white" if shares[i][j] > 0.5 else INK,
            )
    ax.set_xticks(range(4), classes)
    ax.set_yticks(range(4), classes)
    ax.set_xlabel("class given in the feedback")
    ax.set_ylabel("ground truth (full Stockfish search)")
    ax.set_title("Feedback classification", pad=12)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return _save(fig, out, "feedback_confusion.png")


def make_plots(results: Path, checkpoints: Path, out: Path) -> list[Path]:
    written = []
    agents = _runs(results, AGENTS)
    if agents:
        written += [
            plot_strict_cpl(agents, out),
            plot_strict_agreement(agents, out),
            plot_coverage(agents, out),
        ]
    ablations = _runs(results, ABLATIONS)
    if len(ablations) > 1:
        written.append(plot_ablations(ablations, out))
    history = _load(checkpoints / "resnet_main.history.json")
    if history:
        written.append(plot_training(history, out))
    retrieval = _load(results / "retrieval-test" / "metrics.json")
    if retrieval:
        written.append(plot_retrieval(retrieval, out))
    feedback = _load(results / "feedback-test" / "metrics.json")
    if feedback:
        written.append(plot_confusion(feedback, out))
    return written


def main() -> None:
    results = config.REPO_ROOT / "results"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=results)
    parser.add_argument("--checkpoints", type=Path, default=config.DATA_DIR / "checkpoints")
    parser.add_argument("--out", type=Path, default=results / "plots")
    args = parser.parse_args()
    for path in make_plots(args.results, args.checkpoints, args.out):
        print(path)


if __name__ == "__main__":
    main()
