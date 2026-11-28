import type { GameEvent, MoveRecord } from "../api/types";
import LichessLink from "./LichessLink";
import { hasStructuredFacts, moveReasons, prepNotes, TOPIC_LABEL } from "../lib/feedback";
import { formatPawns } from "../lib/game";
import { agentName, CLASS_LABEL, EVENT_LABEL, TIER_ABOUT } from "../lib/labels";
import { moveNumber } from "../lib/review";

interface Props {
  move: MoveRecord;
  events: GameEvent[];
}

const ICON = { good: "✓", bad: "✗", neutral: "•" } as const;

/** Feedback on one move, split into a verdict, the reasons behind it, and supporting detail. */
export default function MovePanel({ move, events }: Props) {
  const fb = move.feedback;
  const facts = fb?.facts;
  const cls = facts?.classification ?? null;
  const who =
    move.by === "setup" ? "Starting line" : move.by === "user" ? "You" : agentName(move.agent ?? "agent");
  const ownEvents = events.filter((e) => e.ply === move.ply && e.type !== "eval_swing");
  const reasons = moveReasons(move);
  const notes = prepNotes(move);
  const master = facts?.master;

  // Evals come from the mover's point of view; show them from White's.
  const evalWhite =
    facts?.eval_played_cp != null ? (move.side === "white" ? facts.eval_played_cp : -facts.eval_played_cp) : null;

  return (
    <article className={`panel ${cls ? `panel--${cls}` : ""}`}>
      <header className="panel__head">
        <h3>
          <span className="panel__num">{moveNumber(move.ply)}</span> {move.san}
        </h3>
        <span className="panel__who">{who}</span>
      </header>

      {/* Verdict */}
      {cls ? (
        <p className="verdict">
          <span className={`badge badge--${cls}`}>{CLASS_LABEL[cls]}</span>
          <span>{facts?.cp_loss ? `−${(facts.cp_loss / 100).toFixed(2)}` : "No loss"}</span>
          {evalWhite != null && <span className="muted">Eval {formatPawns(evalWhite)}</span>}
        </p>
      ) : move.by === "setup" ? (
        <p className="muted">Part of the opening's starting line.</p>
      ) : move.by === "agent" ? (
        <p className="muted">Not checked by Stockfish. Turn on grading in the game options to see it.</p>
      ) : null}
      {move.tier && <p className="panel__tier">{TIER_ABOUT[move.tier]}.</p>}

      {/* Why */}
      {reasons.length > 0 && (
        <section className="fb">
          <h4>Why</h4>
          <ul className="reasons">
            {reasons.map((r, i) => (
              <li key={i} className={`reason reason--${r.tone}`}>
                <span className="reason__icon" aria-hidden="true">{ICON[r.tone]}</span>
                <span>
                  <span className="reason__topic">{TOPIC_LABEL[r.topic]}</span> {r.text}
                </span>
              </li>
            ))}
          </ul>
        </section>
      )}
      {/* An older backend or the mock sends only the template text. */}
      {fb && !hasStructuredFacts(move) && <p className="panel__text">{fb.text}</p>}

      {fb?.llm_text && (
        <section className="fb">
          <h4>The idea</h4>
          <p className="panel__text">{fb.llm_text}</p>
        </section>
      )}

      {/* What masters played */}
      {master?.in_book && master.top.length > 0 && (
        <section className="fb">
          <h4>What masters played here</h4>
          <ul className="bars">
            {master.top.map((m) => (
              <li key={m.uci} className={m.uci === move.uci ? "is-played" : ""}>
                <span className="san">{m.san}</span>
                <span className="bars__track">
                  <span className="bars__fill" style={{ width: `${m.share}%` }} />
                </span>
                <span className="bars__num">{Math.round(m.share)}%</span>
              </li>
            ))}
          </ul>
          <p className="muted small">From {master.games.toLocaleString("en-US")} master games.</p>
        </section>
      )}

      {notes.length > 0 && (
        <section className="fb">
          <h4>Prep notes</h4>
          {notes.map((n, i) => (
            <blockquote key={i} className="prep">
              <span className="san">{n.san}</span> {n.comment}
            </blockquote>
          ))}
        </section>
      )}

      {fb && fb.citations.length > 0 && (
        <details className="cites">
          <summary>Master games from this position ({fb.citations.length})</summary>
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
                <LichessLink gameId={c.game_id} ply={move.ply} />
              </li>
            ))}
          </ul>
        </details>
      )}

      {ownEvents.length > 0 && (
        <section className="fb">
          <h4>Also on this move</h4>
          {ownEvents.map((e, i) => (
            <div className="event" key={i}>
              <strong>{EVENT_LABEL[e.type] ?? e.type}</strong>
              {e.feedback?.text && <p>{e.feedback.text}</p>}
            </div>
          ))}
        </section>
      )}
    </article>
  );
}
