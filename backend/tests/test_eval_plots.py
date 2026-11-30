import json

from chess_trainer.eval.plots import make_plots

OPENINGS = ("ruy_lopez", "taimanov")


def _engine(cpl):
    block = {"mean_cpl": cpl, "median_cpl": cpl / 2, "blunder_rate": 10.0, "mean_wdl_loss": 0.1}
    master = {"mean_cpl": 5.0, "median_cpl": 0.0, "blunder_rate": 0.0, "mean_wdl_loss": 0.01}
    return {"n": 500, "fallback_rate": 0.0, "top_move": block, "policy": block, "master": master}


def _agent_metrics(name, strict_cpl, strict_top1, strict_cov):
    cov, agree, engine = {}, {}, {}
    for o in OPENINGS:
        cov[o] = {
            "positions": {
                "all": {"n": 10, "covered": 6, "pct": 60.0},
                "strict": {"n": 4, "covered": 0, "pct": strict_cov},
            }
        }
        agree[o] = {
            "all": {"n": 10, "top1": 60.0, "top3": 80.0},
            "strict": {"n": 4, "top1": strict_top1, "top3": strict_top1 + 20},
        }
        engine[o] = {"seen": _engine(5.0), "strict": _engine(strict_cpl)}
    return {
        "agent": name,
        "split": "test",
        "coverage": {"openings": cov},
        "quality": {"agreement": {"openings": agree}, "engine": {"openings": engine}},
    }


def _write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))


def _results(tmp_path):
    results = tmp_path / "results"
    runs = {
        "book": (250.0, 3.0, 0.0),
        "resnet-main": (90.0, 30.0, 100.0),
        "hybrid": (89.0, 31.0, 100.0),
        "resnet-unweighted": (88.0, 31.0, 100.0),
        "resnet-no-value": (87.0, 30.5, 100.0),
    }
    for name, args in runs.items():
        _write(results / f"{name}-test" / "metrics.json", _agent_metrics(name, *args))
    return results


def test_make_plots_writes_the_agent_and_ablation_charts(tmp_path):
    out = tmp_path / "plots"
    written = make_plots(_results(tmp_path), tmp_path / "no-checkpoints", out)
    names = {p.name for p in written}
    assert {"strict_cpl.png", "strict_agreement.png", "coverage.png", "ablations.png"} <= names
    assert all(p.exists() and p.stat().st_size > 1000 for p in written)


def test_make_plots_skips_charts_whose_inputs_are_missing(tmp_path):
    written = make_plots(_results(tmp_path), tmp_path / "no-checkpoints", tmp_path / "plots")
    names = {p.name for p in written}
    assert not names & {"training_curves.png", "retrieval.png", "feedback_confusion.png"}


def test_make_plots_draws_training_retrieval_and_feedback_when_present(tmp_path):
    results = _results(tmp_path)
    ckpt = tmp_path / "checkpoints"
    epochs = [
        {
            "epoch": e,
            "train_loss": 2 - 0.1 * e,
            "val_loss": 1.5 + 0.01 * (e - 3) ** 2,
            "train_top1": 50 + e,
            "val_top1": 50 + 0.5 * e,
        }
        for e in range(1, 6)
    ]
    _write(ckpt / "resnet_main.history.json", {"name": "resnet_main", "epochs": epochs})
    stratum = {"n": 500, "precision": 50.0, "mrr": 0.5, "mean_returned": 5.0}
    methods = {
        m: {"k": 5, "openings": {o: {"seen": stratum, "strict": stratum} for o in OPENINGS}}
        for m in ("random", "exact", "hybrid")
    }
    _write(results / "retrieval-test" / "metrics.json", {"methods": methods})
    classes = ("good", "inaccuracy", "mistake", "blunder")
    confusion = {t: {f: (9 if t == f else 1) for f in classes} for t in classes}
    _write(results / "feedback-test" / "metrics.json", {"confusion": confusion})

    names = {p.name for p in make_plots(results, ckpt, tmp_path / "plots")}
    assert {"training_curves.png", "retrieval.png", "feedback_confusion.png"} <= names
