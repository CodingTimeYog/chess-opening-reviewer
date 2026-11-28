import { useEffect, useRef } from "react";
import type { MoveRecord } from "../api/types";
import { moveRows } from "../lib/game";
import { CLASS_LABEL, TIER_LABEL } from "../lib/labels";

const NAG: Record<string, string> = { inaccuracy: "?!", mistake: "?", blunder: "??" };

interface Props {
  moves: MoveRecord[];
  selectedPly: number | null;
  onSelect: (ply: number) => void;
}

export default function MoveList({ moves, selectedPly, onSelect }: Props) {
  const end = useRef<HTMLDivElement>(null);
  useEffect(() => {
    end.current?.scrollIntoView({ block: "nearest" });
  }, [moves.length]);

  return (
    <div className="movelist" role="list" aria-label="Moves">
      {moveRows(moves).map((row) => (
        <div className="movelist__row" role="listitem" key={row.number}>
          <span className="movelist__num">{row.number}.</span>
          <Cell move={row.white} selectedPly={selectedPly} onSelect={onSelect} />
          <Cell move={row.black} selectedPly={selectedPly} onSelect={onSelect} />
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
}: {
  move?: MoveRecord;
  selectedPly: number | null;
  onSelect: (ply: number) => void;
}) {
  if (!move) return <span className="movelist__cell" />;
  const cls = move.feedback?.facts.classification;
  const title = [
    move.by === "setup" ? "Starting line" : move.by === "user" ? "Your move" : "Agent move",
    cls ? CLASS_LABEL[cls] : null,
    move.tier ? TIER_LABEL[move.tier] : null,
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
      {move.tier && <span className={`tier tier--${move.tier}`}>{TIER_LABEL[move.tier]}</span>}
    </button>
  );
}
