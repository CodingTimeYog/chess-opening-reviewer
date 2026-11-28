import { useEffect, useRef } from "react";
import type { MoveRecord } from "../api/types";
import { moveRows } from "../lib/game";
import { CLASS_LABEL, TIER_LABEL } from "../lib/labels";

const NAG: Record<string, string> = { inaccuracy: "?!", mistake: "?", blunder: "??" };

interface Props {
  moves: MoveRecord[];
  selectedPly: number | null;
  onSelect: (ply: number) => void;
  /** False hides the engine grades and agent tiers, for games with feedback held back. */
  showGrades?: boolean;
}

export default function MoveList({ moves, selectedPly, onSelect, showGrades = true }: Props) {
  const end = useRef<HTMLDivElement>(null);
  useEffect(() => {
    end.current?.scrollIntoView({ block: "nearest" });
  }, [moves.length]);

  return (
    <div className="movelist" role="list" aria-label="Moves">
      {moveRows(moves).map((row) => (
        <div className="movelist__row" role="listitem" key={row.number}>
          <span className="movelist__num">{row.number}.</span>
          <Cell move={row.white} selectedPly={selectedPly} onSelect={onSelect} showGrades={showGrades} />
          <Cell move={row.black} selectedPly={selectedPly} onSelect={onSelect} showGrades={showGrades} />
        </div>
      ))}
      <div ref={end} />
    </div>
  );
}

function Cell({
  move,
  selectedPly,
  onSelect,
  showGrades,
}: {
  move?: MoveRecord;
  selectedPly: number | null;
  onSelect: (ply: number) => void;
  showGrades: boolean;
}) {
  if (!move) return <span className="movelist__cell" />;
  const cls = showGrades ? move.feedback?.facts.classification : null;
  const tier = showGrades ? move.tier : null;
  const title = [
    move.by === "setup" ? "Starting line" : move.by === "user" ? "Your move" : "Agent move",
    cls ? CLASS_LABEL[cls] : null,
    tier ? TIER_LABEL[tier] : null,
  ]
    .filter(Boolean)
    .join(", ");
  return (
    <button
      className={[
        "movelist__cell",
        `movelist__cell--${move.by}`,
        selectedPly === move.ply ? "is-selected" : "",
      ].join(" ")}
      onClick={() => onSelect(move.ply)}
      title={title}
    >
      <span className="san">{move.san}</span>
      {cls && cls !== "good" && <span className={`nag nag--${cls}`}>{NAG[cls]}</span>}
      {tier && <span className={`tier tier--${tier}`}>{TIER_LABEL[tier]}</span>}
    </button>
  );
}
