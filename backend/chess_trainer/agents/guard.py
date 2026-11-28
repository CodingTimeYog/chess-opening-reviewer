"""Engine guard: Stockfish vets the agent's move after the user has gone wrong.

The agents only imitate master moves, so when a weaker player blunders they tend to play a
normal-looking developing move and miss the refutation. The guard keeps the agent in
charge of *what* to try and lets Stockfish judge *whether* it is good enough:

1. the agent proposes a move (exactly what it would have played without the guard);
2. Stockfish scores it against its own best move from the same position;
3. if it loses more than `max_cp_loss` centipawns it is rejected and the agent proposes a
   different move, sampled from its own distribution without the rejected ones;
4. after `max_tries` rejections Stockfish's best move is played.

Cost: one search for the best move plus one restricted search per candidate, each cached
by (fen, move, depth) in the live table, and a candidate equal to the best move needs no
search. The guard only runs when `should_check` says so (by default after a user mistake or
blunder), so ordinary moves pay nothing.
"""

import random
import time
from dataclasses import asdict, dataclass, field

import chess

from chess_trainer.agents.base import Agent
from chess_trainer.config import GUARD_MAX_CP_LOSS, GUARD_TRIES, GUARD_TRIGGER, SEED
from chess_trainer.engine import clipped_cp

# Lowest user-move classification that switches the guard on, per trigger setting.
_RANK = {"good": 0, "inaccuracy": 1, "mistake": 2, "blunder": 3}
TRIGGERS = ("never", "blunder", "mistake", "inaccuracy", "always")
_DEFAULT_TOP_K = 5


@dataclass(frozen=True)
class Attempt:
    uci: str
    san: str
    cp_loss: int
    accepted: bool


@dataclass(frozen=True)
class GuardDecision:
    move: chess.Move
    source: str  # "agent": a candidate passed; "stockfish": every candidate was rejected
    best_uci: str
    best_san: str
    max_cp_loss: int
    attempts: list[Attempt] = field(default_factory=list)
    ms: float = 0.0

    def to_dict(self) -> dict:
        out = asdict(self)
        out["move"] = self.move.uci()
        out["ms"] = round(self.ms, 1)
        return out


class EngineGuard:
    def __init__(
        self,
        analyser,
        max_tries: int = GUARD_TRIES,
        max_cp_loss: int = GUARD_MAX_CP_LOSS,
        trigger: str = GUARD_TRIGGER,
        seed: int = SEED,
    ) -> None:
        if trigger not in TRIGGERS:
            raise ValueError(f"guard trigger must be one of {TRIGGERS}, not {trigger!r}")
        if max_tries < 1:
            raise ValueError("max_tries must be at least 1")
        self.analyser = analyser
        self.max_tries = max_tries
        self.max_cp_loss = max_cp_loss
        self.trigger = trigger
        self._rng = random.Random(seed)

    def should_check(self, user_classification: str | None) -> bool:
        """Whether to vet the agent's reply, given how the user's last move was classified
        (None when there was no analysed user move, e.g. the agent's first move)."""
        if self.trigger == "always":
            return True
        if self.trigger == "never" or user_classification is None:
            return False
        return _RANK.get(user_classification, 0) >= _RANK[self.trigger]

    # ------------------------------------------------------------ candidates

    @staticmethod
    def _pool(agent: Agent, board: chess.Board, tried: set[str]) -> dict[str, float]:
        """The agent's own top moves, minus the ones already tried. A hybrid agent whose
        book or prep line has run out of untried moves hands over to its network."""
        sources = [agent.policy(board)]
        network = getattr(agent, "network", None)
        if network is not None:
            sources.append(network.policy(board))
        for policy in sources:
            k = getattr(agent, "top_k", None) or getattr(network, "top_k", None) or _DEFAULT_TOP_K
            top = sorted(sorted(policy), key=policy.__getitem__, reverse=True)
            pool = {m: policy[m] for m in top[: max(k, len(tried) + 1)] if m not in tried}
            if pool:
                return pool
        return {}

    def _next_candidate(
        self, agent: Agent, board: chess.Board, tried: set[str], temperature: float
    ) -> chess.Move | None:
        if not tried:
            return agent.choose(board, temperature)  # exactly the unguarded move
        pool = self._pool(agent, board, tried)
        if not pool:
            return None
        moves = sorted(pool)
        if temperature <= 0:
            return chess.Move.from_uci(max(moves, key=pool.__getitem__))
        weights = [max(pool[m], 1e-12) ** (1 / temperature) for m in moves]
        return chess.Move.from_uci(self._rng.choices(moves, weights=weights)[0])

    # ------------------------------------------------------------ decision

    def choose(self, agent: Agent, board: chess.Board, temperature: float = 1.0) -> GuardDecision:
        start = time.perf_counter()
        best_uci, best_score = self.analyser.best(board)
        best_cp = clipped_cp(*best_score)
        tried: set[str] = set()
        attempts: list[Attempt] = []
        while len(attempts) < self.max_tries:
            move = self._next_candidate(agent, board, tried, temperature)
            if move is None:
                break
            uci = move.uci()
            tried.add(uci)
            if uci == best_uci:
                loss = 0
            else:
                loss = max(0, best_cp - clipped_cp(*self.analyser.score(board, move)))
            ok = loss <= self.max_cp_loss
            attempts.append(Attempt(uci, board.san(move), loss, ok))
            if ok:
                return self._decision(board, move, "agent", best_uci, attempts, start)
        best = chess.Move.from_uci(best_uci)
        return self._decision(board, best, "stockfish", best_uci, attempts, start)

    def _decision(self, board, move, source, best_uci, attempts, start) -> GuardDecision:
        return GuardDecision(
            move=move,
            source=source,
            best_uci=best_uci,
            best_san=board.san(chess.Move.from_uci(best_uci)),
            max_cp_loss=self.max_cp_loss,
            attempts=attempts,
            ms=(time.perf_counter() - start) * 1000,
        )
