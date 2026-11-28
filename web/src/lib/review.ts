import type { Color, GameEvent, MoveRecord } from "../api/types";
import { sideSummary } from "./game";
import type { Tone } from "./feedback";

/** An eval from `pov`'s side, turned to the user's side. */
export function toUserPov(cp: number, pov: Color, user: Color): number {
  return pov === user ? cp : -cp;
}

/** Words for an eval from the user's side. Mates arrive clipped to +/-1000. */
export function evalVerdict(cpUser: number): { label: string; tone: Tone } {
  const a = Math.abs(cpUser);
  const ahead = cpUser > 0;
  if (a < 30) return { label: "The position is equal", tone: "neutral" };
  if (a < 100)
    return { label: ahead ? "You're slightly better" : "You're slightly worse", tone: ahead ? "good" : "bad" };
  if (a < 300)
    return { label: ahead ? "You're clearly better" : "You're clearly worse", tone: ahead ? "good" : "bad" };
  return { label: ahead ? "You're winning" : "You're losing", tone: ahead ? "good" : "bad" };
}

/**
 * The user's share of an eval bar, 0 to 1. Uses Lichess's winning-chances curve, so
 * the first pawn moves the bar a lot and the tenth barely does.
 */
export function evalBarShare(cpUser: number): number {
  const chances = 2 / (1 + Math.exp(-0.00368208 * cpUser)) - 1;
  return Math.min(1, Math.max(0, 0.5 + chances / 2));
}

/** Eval after the last engine-checked move, from the user's side. */
export function lastKnownEval(moves: MoveRecord[], user: Color): number | null {
  for (let i = moves.length - 1; i >= 0; i--) {
    const cp = moves[i].feedback?.facts.eval_played_cp;
    if (cp != null) return toUserPov(cp, moves[i].side, user);
  }
  return null;
}

export interface Grade {
  label: string;
  tone: Tone | "warn";
  sentence: string;
}

/** An overall grade for the user's moves, from average centipawn loss and the worst errors. */
export function gameGrade(moves: MoveRecord[], user: Color): Grade {
  const own = moves.filter((m) => m.by === "user");
  const s = sideSummary(own, user);
  if (!s.checked || s.meanCpLoss == null)
    return { label: "No grade", tone: "neutral", sentence: "None of your moves were checked by Stockfish." };

  const { good, inaccuracy, mistake, blunder } = s.counts;
  const loss = s.meanCpLoss;
  let label: string;
  let tone: Grade["tone"];
  if (loss <= 25 && mistake + blunder === 0) [label, tone] = ["Excellent", "good"];
  else if (loss <= 50 && blunder === 0) [label, tone] = ["Solid", "good"];
  else if (loss <= 100) [label, tone] = ["Shaky", "warn"];
  else [label, tone] = ["Rough", "bad"];

  const parts = [`${good} good`];
  if (inaccuracy) parts.push(`${inaccuracy} inaccurac${inaccuracy === 1 ? "y" : "ies"}`);
  if (mistake) parts.push(`${mistake} mistake${mistake === 1 ? "" : "s"}`);
  if (blunder) parts.push(`${blunder} blunder${blunder === 1 ? "" : "s"}`);
  const list = parts.length > 1 ? `${parts.slice(0, -1).join(", ")} and ${parts.at(-1)}` : parts[0];
  return {
    label,
    tone,
    sentence: `Out of ${s.checked} graded move${s.checked === 1 ? "" : "s"}: ${list}. You gave up ${(loss / 100).toFixed(2)} pawns per move on average.`,
  };
}

/** The user's costliest move, if it was at least an inaccuracy. */
export function worstMove(moves: MoveRecord[], user: Color): MoveRecord | null {
  let worst: MoveRecord | null = null;
  for (const m of moves) {
    if (m.by !== "user" || m.side !== user) continue;
    const loss = m.feedback?.facts.cp_loss ?? 0;
    if (loss >= 50 && loss > (worst?.feedback?.facts.cp_loss ?? 0)) worst = m;
  }
  return worst;
}

export interface Moment {
  kind: "left_repertoire" | "left_book" | "worst";
  ply: number;
}

/** Turning points for the user: leaving the prep, leaving master practice, the worst move. */
export function keyMoments(moves: MoveRecord[], events: GameEvent[], user: Color): Moment[] {
  const out: Moment[] = [];
  for (const kind of ["left_repertoire", "left_book"] as const) {
    const e = events.find((ev) => ev.type === kind && ev.side === user);
    if (e) out.push({ kind, ply: e.ply });
  }
  const worst = worstMove(moves, user);
  if (worst) out.push({ kind: "worst", ply: worst.ply });
  return out.sort((a, b) => a.ply - b.ply || Number(a.kind === "worst") - Number(b.kind === "worst"));
}

/** "12." for White's move, "12…" for Black's. */
export function moveNumber(ply: number): string {
  return `${Math.floor(ply / 2) + 1}${ply % 2 === 0 ? "." : "…"}`;
}
