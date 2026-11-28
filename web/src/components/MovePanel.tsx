import type { GameEvent, MoveRecord } from "../api/types";
import { formatPawns } from "../lib/game";
import { agentName, CLASS_LABEL, EVENT_LABEL, TIER_ABOUT } from "../lib/labels";

interface Props {
  move: MoveRecord;
  events: GameEvent[];
}

/** Everything the backend said about one move: verdict, feedback text, games, events. */
export default function MovePanel({ move, events }: Props) {
  const fb = move.feedback;
  const facts = fb?.facts;
  const cls = facts?.classification ?? null;
  const number = `${Math.floor(move.ply / 2) + 1}${move.side === "white" ? "." : "…"}`;
  const who =
    move.by === "setup" ? "Starting line" : move.by === "user" ? "You" : agentName(move.agent ?? "agent");
  const ownEvents = events.filter((e) => e.ply === move.ply && e.type !== "eval_swing");

  // Evals come from the mover's point of view; show them from White's.
  const evalWhite =
    facts?.eval_played_cp != null
      ? move.side === "white"
        ? facts.eval_played_cp
        : -facts.eval_played_cp
      : null;

  return (
    <article className="panel">
      <header className="panel__head">
        <h3>
          <span className="panel__num">{number}</span> {move.san}
        </h3>
        <span className="panel__who">{who}</span>
      </header>

      {move.tier && <p className="panel__tier">{TIER_ABOUT[move.tier]}.</p>}

      {cls && (
        <p className="verdict">
          <span className={`badge badge--${cls}`}>{CLASS_LABEL[cls]}</span>
          {facts?.cp_loss ? <span>loses {(facts.cp_loss / 100).toFixed(2)} pawns</span> : <span>no loss</span>}
          {evalWhite != null && <span className="muted">eval {formatPawns(evalWhite)}</span>}
        </p>
      )}

      {move.by === "setup" && <p className="muted">Part of the opening's starting line.</p>}
      {move.by === "agent" && !cls && (
        <p className="muted">Not checked by Stockfish. Turn on grading in the game options to see it.</p>
      )}

      {fb && <p className="panel__text">{fb.llm_text || fb.text}</p>}

      {fb && fb.citations.length > 0 && (
        <div className="cites">
          <h4>Master games from this position</h4>
          <ul>
            {fb.citations.map((c) => (
              <li key={c.game_id}>
                <span>
                  {c.white} vs {c.black}
                </span>
                <span className="muted">
                  {[c.event, c.year].filter(Boolean).join(" ")}, {c.result}
                  {c.move_san ? `, continued ${c.move_san}` : ""}
                </span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {ownEvents.map((e, i) => (
        <div className="event" key={i}>
          <h4>{EVENT_LABEL[e.type] ?? e.type}</h4>
          {e.feedback?.text && <p>{e.feedback.text}</p>}
        </div>
      ))}
    </article>
  );
}
