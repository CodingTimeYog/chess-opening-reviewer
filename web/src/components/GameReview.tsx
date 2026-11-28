import { Chess } from "chess.js";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { api } from "../api/client";
import type { Classification, Color, GameState, MoveRecord } from "../api/types";
import { formatPawns, moveRows } from "../lib/game";
import { agentName, CLASS_LABEL } from "../lib/labels";
import {
  evalBarShare,
  evalVerdict,
  gameGrade,
  keyMoments,
  lastKnownEval,
  moveNumber,
  toUserPov,
  type Moment,
} from "../lib/review";
import MovePanel from "./MovePanel";
import Scorecard from "./Scorecard";

interface Props {
  game: GameState;
  userColor: Color;
  agentId: string;
  selectedPly: number;
  onSelect: (ply: number) => void;
  /** Buttons shown at the bottom of the first column. */
  actions?: ReactNode;
}

type FinalEval =
  | { state: "loading" }
  | { state: "ready"; cp: number; source: "final" | "last_move" | "result"; best?: string }
  | { state: "none" };

const SHORT: Record<Classification, string> = { good: "✓", inaccuracy: "?!", mistake: "?", blunder: "??" };
const MOMENT_LABEL: Record<Moment["kind"], string> = {
  left_repertoire: "You left your repertoire",
  left_book: "You left master practice",
  worst: "Your costliest move",
};

/** The end-of-game screen: how it went, Stockfish's final word, then every move to click through. */
export default function GameReview({ game, userColor, agentId, selectedPly, onSelect, actions }: Props) {
  const finalEval = useFinalEval(game, userColor);
  const grade = gameGrade(game.moves, userColor);
  const moments = keyMoments(game.moves, game.events, userColor);
  const selected = game.moves.find((m) => m.ply === selectedPly);
  const panel = useRef<HTMLDivElement>(null);
  const [clicked, setClicked] = useState(0);

  // Bring the feedback into view after a click in the table (not on arrow-key stepping).
  useEffect(() => {
    if (clicked) panel.current?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }, [clicked]);

  const pick = (ply: number) => {
    onSelect(ply);
    setClicked((n) => n + 1);
  };

  const byPly = new Map(game.moves.map((m) => [m.ply, m]));
  const colLabel = (c: Color) => (c === userColor ? "You" : agentName(agentId));

  return (
    <>
    <section className="game__col review" aria-label="Game summary">
      <header className={`review__grade tone--${grade.tone}`}>
        <span className="review__kicker">Game review</span>
        <h2>{grade.label}</h2>
        <p>{grade.sentence}</p>
      </header>

      <Scorecard moves={game.moves} userColor={userColor} agent={agentId} />

      {moments.length > 0 && (
        <div className="review__block">
          <h3>Key moments</h3>
          <ul className="moments">
            {moments.map((m) => {
              const mv = byPly.get(m.ply);
              const loss = m.kind === "worst" ? mv?.feedback?.facts.cp_loss : null;
              return (
                <li key={m.kind}>
                  <button className="moment" onClick={() => pick(m.ply)}>
                    <span className="san">
                      {moveNumber(m.ply)} {mv?.san}
                    </span>
                    <span>{MOMENT_LABEL[m.kind]}</span>
                    {loss ? <span className="muted">−{(loss / 100).toFixed(2)}</span> : null}
                  </button>
                </li>
              );
            })}
          </ul>
        </div>
      )}

      <FinalEvaluation value={finalEval} userColor={userColor} />
      {actions}
    </section>

    <section className="game__col review" aria-label="Moves and feedback">
      <div className="review__block">
        <h3>Moves</h3>
        <p className="muted small">Select a move to see it on the board and why it was good or bad.</p>
        <div className="review__tablewrap">
          <table className="review__table">
            <thead>
              <tr>
                <th scope="col">#</th>
                <th scope="col">White · {colLabel("white")}</th>
                <th scope="col">Black · {colLabel("black")}</th>
              </tr>
            </thead>
            <tbody>
              {moveRows(game.moves).map((row) => (
                <tr key={row.number}>
                  <th scope="row">{row.number}</th>
                  <MoveCell move={row.white} selected={selectedPly} onPick={pick} />
                  <MoveCell move={row.black} selected={selectedPly} onPick={pick} />
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div ref={panel} className="review__panel">
        {selected && <MovePanel move={selected} events={game.events} />}
      </div>
    </section>
    </>
  );
}

function MoveCell({
  move,
  selected,
  onPick,
}: {
  move?: MoveRecord;
  selected: number;
  onPick: (ply: number) => void;
}) {
  if (!move) return <td />;
  const cls = move.feedback?.facts.classification ?? null;
  const loss = move.feedback?.facts.cp_loss;
  return (
    <td>
      <button
        className={["rcell", `rcell--${move.by}`, selected === move.ply ? "is-selected" : ""].join(" ")}
        onClick={() => onPick(move.ply)}
        aria-pressed={selected === move.ply}
        title={cls ? CLASS_LABEL[cls] : move.by === "setup" ? "Starting line" : "Not graded"}
      >
        <span className="san">{move.san}</span>
        {cls && <span className={`rcell__tag tag--${cls}`}>{SHORT[cls]}</span>}
        {cls && cls !== "good" && loss ? <span className="rcell__loss">−{(loss / 100).toFixed(1)}</span> : null}
      </button>
    </td>
  );
}

function FinalEvaluation({ value, userColor }: { value: FinalEval; userColor: Color }) {
  if (value.state === "none")
    return (
      <div className="review__block">
        <h3>Final evaluation</h3>
        <p className="muted">No Stockfish evaluation is available for this game.</p>
      </div>
    );
  if (value.state === "loading")
    return (
      <div className="review__block">
        <h3>Final evaluation</h3>
        <p className="muted">
          <span className="spinner" aria-hidden="true" /> Asking Stockfish…
        </p>
      </div>
    );

  const verdict = evalVerdict(value.cp);
  const userShare = evalBarShare(value.cp);
  const whiteShare = userColor === "white" ? userShare : 1 - userShare;
  const mate = Math.abs(value.cp) >= 1000;
  return (
    <div className="review__block">
      <h3>Final evaluation</h3>
      <div className={`final tone--${verdict.tone}`}>
        <span className="final__num">{mate ? (value.cp > 0 ? "Win" : "Loss") : formatPawns(value.cp)}</span>
        <span className="final__label">{verdict.label}</span>
      </div>
      <div
        className="evalbar"
        role="img"
        aria-label={`White ${Math.round(whiteShare * 100)}%, Black ${Math.round((1 - whiteShare) * 100)}%`}
      >
        <span className="evalbar__white" style={{ width: `${whiteShare * 100}%` }} />
      </div>
      <p className="muted small">
        {value.source === "final" && <>Stockfish on the final position, from your side.{value.best ? ` Best move there: ${value.best}.` : ""}</>}
        {value.source === "last_move" && <>Stockfish after the last graded move, from your side.</>}
        {value.source === "result" && <>The game ended on the board.</>}
      </p>
    </div>
  );
}

/** Stockfish's view of the final position, falling back to the last graded move's eval. */
function useFinalEval(game: GameState, user: Color): FinalEval {
  const [value, setValue] = useState<FinalEval>({ state: "loading" });

  useEffect(() => {
    if (game.status === "game_over") {
      const board = new Chess(game.fen);
      if (board.isCheckmate()) {
        const loser: Color = board.turn() === "w" ? "white" : "black";
        return setValue({ state: "ready", cp: loser === user ? -1000 : 1000, source: "result" });
      }
      return setValue({ state: "ready", cp: 0, source: "result" });
    }
    let cancelled = false;
    setValue({ state: "loading" });
    const fallback = () => {
      const cp = lastKnownEval(game.moves, user);
      setValue(cp == null ? { state: "none" } : { state: "ready", cp, source: "last_move" });
    };
    api
      .analyze(game.fen)
      .then((a) => {
        if (cancelled) return;
        setValue({ state: "ready", cp: toUserPov(a.eval_cp, game.turn, user), source: "final", best: a.best?.san });
      })
      .catch(() => !cancelled && fallback());
    return () => {
      cancelled = true;
    };
    // The final position is fixed once the game is over.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [game.game_id, game.fen, game.status]);

  return value;
}
