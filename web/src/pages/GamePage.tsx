import { Chess } from "chess.js";
import { useCallback, useEffect, useMemo, useState } from "react";
import { Chessboard } from "react-chessboard";
import type { Piece, PromotionPieceOption, Square } from "react-chessboard/dist/chessboard/types";
import { api, ApiError } from "../api/client";
import type { Color, GameState, NewGameRequest } from "../api/types";
import GameReview from "../components/GameReview";
import MoveList from "../components/MoveList";
import MovePanel from "../components/MovePanel";
import Scorecard from "../components/Scorecard";
import { applyUci, isPromotion, legalTargets } from "../lib/game";
import { agentName, endReason, type FeedbackMode } from "../lib/labels";

interface Props {
  initial: GameState;
  request: NewGameRequest;
  feedbackMode: FeedbackMode;
  onMenu: () => void;
  onNewGame: () => void;
}

export default function GamePage({ initial, request, feedbackMode, onMenu, onNewGame }: Props) {
  const [game, setGame] = useState(initial);
  const [viewPly, setViewPly] = useState<number | null>(null); // null: the live position
  const [pending, setPending] = useState<{ fen: string; uci: string } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [promo, setPromo] = useState<{ from: string; to: string } | null>(null);
  const userColor: Color = game.user_color ?? "white";
  const [orientation, setOrientation] = useState<Color>(userColor);
  const [reviewEarly, setReviewEarly] = useState(false); // user stopped before the opening ended

  const agentId = game.agents[userColor === "white" ? "black" : "white"] ?? request.agent ?? "agent";
  const live = viewPly === null;
  const busy = pending !== null;
  const ended = game.status !== "active";
  const reviewing = ended || reviewEarly;
  const showLive = feedbackMode === "live";
  const canMove = live && !busy && !reviewing && game.turn === userColor;

  const lastMove = game.moves[game.moves.length - 1];
  const viewMove = live ? lastMove : game.moves.find((m) => m.ply === viewPly);
  const boardFen = pending?.fen ?? (live ? game.fen : viewMove?.fen ?? game.fen);
  const highlightUci = pending?.uci ?? viewMove?.uci;

  // ---- moves ---------------------------------------------------------------

  const play = useCallback(
    async (uci: string) => {
      setSelected(null);
      setError(null);
      setPending({ fen: applyUci(game.fen, uci) ?? game.fen, uci });
      try {
        const res = await api.move(game.game_id, uci);
        setGame(res.state);
        setViewPly(null);
      } catch (e) {
        const err = e as ApiError;
        setError(
          err.code === "unknown_game"
            ? "The backend restarted, so this game is gone. Start a new game."
            : err.message,
        );
      } finally {
        setPending(null);
      }
    },
    [game.fen, game.game_id],
  );

  const onPieceDrop = (from: Square, to: Square) => {
    if (!canMove || !game.legal_moves.includes(from + to)) return false;
    void play(from + to);
    return true;
  };

  const onSquareClick = (square: Square, piece?: Piece) => {
    if (!canMove) return;
    if (selected && legalTargets(game.legal_moves, selected).includes(square)) {
      if (isPromotion(game.legal_moves, selected, square)) setPromo({ from: selected, to: square });
      else void play(selected + square);
      return;
    }
    const own = piece && piece[0] === userColor[0];
    setSelected(own && legalTargets(game.legal_moves, square).length ? square : null);
  };

  const onPromotionPieceSelect = (piece?: PromotionPieceOption, from?: Square, to?: Square) => {
    const f = from ?? promo?.from;
    const t = to ?? promo?.to;
    setPromo(null);
    setSelected(null);
    if (!piece || !f || !t) return false;
    void play(f + t + piece[1].toLowerCase());
    return true;
  };

  // ---- controls ------------------------------------------------------------

  const rematch = async () => {
    setError(null);
    try {
      setGame(await api.reset(game.game_id));
    } catch (e) {
      if ((e as ApiError).code !== "unknown_game") return setError((e as ApiError).message);
      try {
        setGame(await api.newGame(request));
      } catch (e2) {
        return setError((e2 as ApiError).message);
      }
    }
    setViewPly(null);
    setSelected(null);
    setReviewEarly(false);
  };

  const canTakeBack = !busy && game.mode === "play" && game.moves.some((m) => m.by === "user");
  const takeBack = async () => {
    setError(null);
    setSelected(null);
    setPromo(null);
    try {
      setGame(await api.undo(game.game_id));
      setViewPly(null);
      setReviewEarly(false);
    } catch (e) {
      const err = e as ApiError;
      setError(
        err.code === "unknown_game"
          ? "The backend restarted, so this game is gone. Start a new game."
          : err.status === 404
            ? "This backend has no takeback yet. Update the backend and restart it."
            : err.message,
      );
    }
  };

  const plies = game.moves.map((m) => m.ply);
  const step = useCallback(
    (delta: number) => {
      if (!plies.length) return;
      const idx = viewPly === null ? plies.length - 1 : plies.indexOf(viewPly);
      const next = Math.min(plies.length - 1, Math.max(0, idx + delta));
      setViewPly(next === plies.length - 1 ? null : plies[next]);
      setSelected(null);
    },
    [plies, viewPly],
  );

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).closest("input, select, textarea")) return;
      if (e.key === "ArrowLeft") step(-1);
      else if (e.key === "ArrowRight") step(1);
      else if (e.key === "End") setViewPly(null);
      else return;
      e.preventDefault();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [step]);

  // ---- board styling -------------------------------------------------------

  const squareStyles = useMemo(() => {
    const styles: Record<string, React.CSSProperties> = {};
    if (highlightUci) {
      styles[highlightUci.slice(0, 2)] = { background: "var(--last-move)" };
      styles[highlightUci.slice(2, 4)] = { background: "var(--last-move)" };
    }
    if (selected) {
      const board = new Chess(boardFen);
      styles[selected] = { background: "var(--selected)" };
      for (const sq of legalTargets(game.legal_moves, selected)) {
        styles[sq] = board.get(sq as Square)
          ? { background: "radial-gradient(circle, transparent 58%, var(--target) 60%)" }
          : { background: "radial-gradient(circle, var(--target) 22%, transparent 24%)" };
      }
    }
    return styles;
  }, [highlightUci, selected, boardFen, game.legal_moves]);

  // ---- panel ---------------------------------------------------------------

  const focus = useMemo(() => {
    if (!live) return viewMove ? [viewMove] : [];
    const lastUser = [...game.moves].reverse().find((m) => m.by === "user");
    if (!lastUser) return lastMove ? [lastMove] : [];
    const reply = game.moves.find((m) => m.ply === lastUser.ply + 1);
    return reply ? [lastUser, reply] : [lastUser];
  }, [live, viewMove, game.moves, lastMove]);

  const selectPly = (p: number) => {
    setViewPly(p === lastMove?.ply ? null : p);
    setSelected(null);
  };

  const actions = (
    <div className="game__end">
      {!ended &&
        (reviewEarly ? (
          <button className="btn" onClick={() => (setReviewEarly(false), setViewPly(null))} disabled={busy}>
            Back to the game
          </button>
        ) : (
          <button
            className="btn"
            onClick={() => setReviewEarly(true)}
            disabled={busy || game.moves.every((m) => m.by === "setup")}
          >
            Finish and review
          </button>
        ))}
      <button className="btn" onClick={rematch} disabled={busy}>
        Play again
      </button>
      <button className="btn btn--quiet" onClick={onNewGame} disabled={busy}>
        Change settings
      </button>
    </div>
  );

  const status =
    reviewEarly && !ended
      ? "Paused for review. Press Back to the game to keep playing."
      : statusText(game, userColor, busy, agentName(agentId));
  const opening = request.opening_id === "ruy_lopez" ? "Ruy Lopez" : request.opening_id === "taimanov" ? "Sicilian Taimanov" : request.opening_id;

  return (
    <main className="game">
      <header className="game__bar">
        <button className="link" onClick={onMenu}>Menu</button>
        <h1>
          {opening}, you play {userColor === "white" ? "White" : "Black"} against {agentName(agentId)}
        </h1>
      </header>

      <section className="game__board">
        <div className={`board ${busy ? "is-busy" : ""}`}>
          <Chessboard
            id="play"
            position={boardFen}
            boardOrientation={orientation}
            arePiecesDraggable={canMove}
            isDraggablePiece={({ piece }) => canMove && piece[0] === userColor[0]}
            onPieceDrop={onPieceDrop}
            onSquareClick={onSquareClick}
            onPromotionCheck={(from, to) => canMove && isPromotion(game.legal_moves, from, to)}
            onPromotionPieceSelect={onPromotionPieceSelect}
            showPromotionDialog={promo !== null}
            promotionToSquare={(promo?.to as Square) ?? null}
            customSquareStyles={squareStyles}
            customDarkSquareStyle={{ backgroundColor: "var(--sq-dark)" }}
            customLightSquareStyle={{ backgroundColor: "var(--sq-light)" }}
            customBoardStyle={{ borderRadius: "6px", overflow: "hidden" }}
            animationDuration={180}
          />
        </div>

        <div className="game__status">
          <p className={`status status--${game.status}`} aria-live="polite">
            {busy && <span className="spinner" aria-hidden="true" />}
            {live ? status : `Viewing move ${Math.floor((viewPly ?? 0) / 2) + 1}. Press End or the button to return.`}
          </p>
          <div className="game__controls">
            {!live && (
              <button className="btn btn--small" onClick={() => setViewPly(null)}>
                Back to current position
              </button>
            )}
            <button
              className="btn btn--small"
              onClick={takeBack}
              disabled={!canTakeBack}
              title="Take back your last move and the reply, then play something else"
            >
              ↶ Take back
            </button>
            <button className="btn btn--small btn--quiet" onClick={() => step(-1)} aria-label="Previous move">‹</button>
            <button className="btn btn--small btn--quiet" onClick={() => step(1)} aria-label="Next move">›</button>
            <button
              className="btn btn--small btn--quiet"
              onClick={() => setOrientation((o) => (o === "white" ? "black" : "white"))}
            >
              Flip board
            </button>
          </div>
        </div>
        {error && <p className="alert">{error}</p>}
      </section>

      <aside className="game__side">
        {reviewing ? (
          <GameReview
            game={game}
            userColor={userColor}
            agentId={agentId}
            selectedPly={viewPly ?? lastMove?.ply ?? 0}
            onSelect={selectPly}
            actions={actions}
          />
        ) : (
          <>
            <section className="game__col" aria-label="Moves">
              <MoveList moves={game.moves} selectedPly={viewPly} onSelect={selectPly} showGrades={showLive} />
              {showLive && <Scorecard moves={game.moves} userColor={userColor} agent={agentId} />}
              {actions}
            </section>
            <section className="game__col" aria-label="Feedback">
              {showLive ? (
                focus.length > 0 ? (
                  <div className="game__panels">
                    {focus.map((m) => (
                      <MovePanel key={m.ply} move={m} events={game.events} />
                    ))}
                  </div>
                ) : (
                  <p className="held">Feedback on your moves appears here as you play.</p>
                )
              ) : (
                <p className="held">
                  Feedback is held back until the game is over. Play your moves; the full review opens
                  when the opening phase ends, or when you press Finish and review.
                </p>
              )}
            </section>
          </>
        )}
      </aside>
    </main>
  );
}

function statusText(game: GameState, userColor: Color, busy: boolean, agent: string): string {
  if (busy) return `Checking your move. ${agent} is replying…`;
  if (game.status === "opening_over") {
    const ev = game.events.find((e) => e.type === "opening_end");
    return endReason(ev?.feedback?.facts?.reason);
  }
  if (game.status === "game_over") {
    const board = new Chess(game.fen);
    if (board.isCheckmate())
      return board.turn() === userColor[0] ? "Checkmate. The agent wins." : "Checkmate. You win.";
    return "The game is drawn.";
  }
  return game.turn === userColor ? "Your move." : `${agent} is to move.`;
}
