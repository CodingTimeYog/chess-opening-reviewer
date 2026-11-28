import chess
import pytest
from helpers import board_after

from chess_trainer.agents.base import Agent
from chess_trainer.agents.guard import EngineGuard


class RankedAgent(Agent):
    """Plays its moves in a fixed order of preference."""

    name = "ranked"

    def __init__(self, ranked: list[str]) -> None:
        super().__init__()
        self.ranked = ranked

    def policy(self, board):
        weights = {uci: 2.0**-i for i, uci in enumerate(self.ranked)}
        total = sum(weights.values())
        return {uci: w / total for uci, w in weights.items()}


class TableAnalyser:
    """Scores from a table; every move not in it is worth `default`. Counts searches."""

    def __init__(self, best: str, scores: dict[str, int], default: int = 0) -> None:
        self._best, self.scores, self.default = best, scores, default
        self.scored: list[str] = []

    def best(self, board):
        return self._best, (self.scores[self._best], None)

    def score(self, board, move):
        self.scored.append(move.uci())
        return self.scores.get(move.uci(), self.default), None


# 1.e4 e5 2.Nf3 Nc6 3.Bb5 a6 4.Bxa6?? -- Black should take the bishop.
BOARD = board_after("e4 e5 Nf3 Nc6 Bb5 a6 Bxa6")
RECAPTURES = {"b7a6": 300, "a8a6": 290}


def test_the_agents_first_move_is_kept_when_it_is_good_enough():
    analyser = TableAnalyser("b7a6", RECAPTURES)
    decision = EngineGuard(analyser).choose(RankedAgent(["a8a6", "g8f6"]), BOARD, temperature=0)
    assert decision.source == "agent" and decision.move.uci() == "a8a6"
    assert [(a.uci, a.cp_loss, a.accepted) for a in decision.attempts] == [("a8a6", 10, True)]


def test_a_move_that_misses_the_refutation_is_rejected_and_the_agent_tries_again():
    analyser = TableAnalyser("b7a6", RECAPTURES)
    agent = RankedAgent(["g8f6", "f8c5", "a8a6", "d7d6"])
    decision = EngineGuard(analyser).choose(agent, BOARD, temperature=0)
    assert decision.source == "agent" and decision.move.uci() == "a8a6"
    assert [a.accepted for a in decision.attempts] == [False, False, True]
    assert decision.attempts[0].cp_loss == 300


def test_after_three_rejections_stockfish_plays_its_best_move():
    analyser = TableAnalyser("b7a6", RECAPTURES)
    agent = RankedAgent(["g8f6", "f8c5", "d7d6", "a8a6"])
    decision = EngineGuard(analyser, max_tries=3).choose(agent, BOARD, temperature=0)
    assert decision.source == "stockfish" and decision.move.uci() == "b7a6"
    assert [a.uci for a in decision.attempts] == ["g8f6", "f8c5", "d7d6"]
    assert decision.to_dict()["move"] == "b7a6"


def test_the_best_move_needs_no_extra_search_and_no_move_is_tried_twice():
    analyser = TableAnalyser("b7a6", RECAPTURES)
    decision = EngineGuard(analyser).choose(RankedAgent(["b7a6"]), BOARD, temperature=1.0)
    assert decision.move.uci() == "b7a6" and analyser.scored == []
    agent = RankedAgent(["g8f6", "f8c5", "d7d6", "h7h6", "g7g6"])
    for seed in range(10):
        guard = EngineGuard(TableAnalyser("b7a6", RECAPTURES), seed=seed)
        tried = [a.uci for a in guard.choose(agent, BOARD, temperature=1.0).attempts]
        assert len(tried) == len(set(tried)) == 3


@pytest.mark.parametrize(
    "trigger, fires_on",
    [
        ("never", set()),
        ("blunder", {"blunder"}),
        ("mistake", {"mistake", "blunder"}),
        ("inaccuracy", {"inaccuracy", "mistake", "blunder"}),
        ("always", {None, "good", "inaccuracy", "mistake", "blunder"}),
    ],
)
def test_the_trigger_decides_after_which_user_moves_the_guard_runs(trigger, fires_on):
    guard = EngineGuard(TableAnalyser("e2e4", {"e2e4": 0}), trigger=trigger)
    for label in (None, "good", "inaccuracy", "mistake", "blunder"):
        assert guard.should_check(label) == (label in fires_on)


def test_bad_settings_are_refused():
    with pytest.raises(ValueError):
        EngineGuard(None, trigger="sometimes")
    with pytest.raises(ValueError):
        EngineGuard(None, max_tries=0)


def test_live_analyser_scores_one_move_and_caches_it(tmp_path):
    from chess_trainer.engine import EvalCache, LiveAnalyser

    class FakeEngine:
        calls = 0

        def analyse(self, board, limit, root_moves=None, game=None):
            FakeEngine.calls += 1
            move = root_moves[0] if root_moves else next(iter(board.legal_moves))
            return {"pv": [move], "score": chess.engine.PovScore(chess.engine.Cp(25), board.turn)}

    analyser = LiveAnalyser(EvalCache(tmp_path / "c.sqlite"), depth=8, engine=FakeEngine())
    move = chess.Move.from_uci("b7a6")
    assert analyser.score(BOARD, move) == (25, None)
    assert analyser.score(BOARD, move) == (25, None) and FakeEngine.calls == 1
