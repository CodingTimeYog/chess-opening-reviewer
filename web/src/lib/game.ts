import { Chess } from "chess.js";
import type { Classification, Color, MoveRecord } from "../api/types";

export const CLASSES: Classification[] = ["good", "inaccuracy", "mistake", "blunder"];

/** Squares the piece on `from` can move to, from the server's UCI legal-move list. */
export function legalTargets(legalMoves: string[], from: string): string[] {
  const out = new Set<string>();
  for (const m of legalMoves) if (m.startsWith(from)) out.add(m.slice(2, 4));
  return [...out];
}

export function isPromotion(legalMoves: string[], from: string, to: string): boolean {
  return legalMoves.some((m) => m.length === 5 && m.startsWith(from + to));
}

/** Play a UCI move locally so the board updates before the server answers. */
export function applyUci(fen: string, uci: string): string | null {
  try {
    const game = new Chess(fen);
    game.move({ from: uci.slice(0, 2), to: uci.slice(2, 4), promotion: uci[4] });
    return game.fen();
  } catch {
    return null;
  }
}

export interface MoveRow {
  number: number;
  white?: MoveRecord;
  black?: MoveRecord;
}

/** Group plies into "1. e4 e5" rows. Ply 0 is White's first move. */
export function moveRows(moves: MoveRecord[]): MoveRow[] {
  const rows = new Map<number, MoveRow>();
  for (const m of moves) {
    const number = Math.floor(m.ply / 2) + 1;
    const row = rows.get(number) ?? { number };
    if (m.ply % 2 === 0) row.white = m;
    else row.black = m;
    rows.set(number, row);
  }
  return [...rows.values()].sort((a, b) => a.number - b.number);
}

export interface SideSummary {
  checked: number;
  meanCpLoss: number | null;
  counts: Record<Classification, number>;
}

/** Engine verdicts for one side's moves (setup moves excluded). */
export function sideSummary(moves: MoveRecord[], side: Color): SideSummary {
  const counts = { good: 0, inaccuracy: 0, mistake: 0, blunder: 0 };
  let total = 0;
  let checked = 0;
  for (const m of moves) {
    if (m.side !== side || m.by === "setup") continue;
    const cls = m.feedback?.facts.classification;
    const loss = m.feedback?.facts.cp_loss;
    if (!cls || loss == null) continue;
    counts[cls] += 1;
    total += loss;
    checked += 1;
  }
  return {
    checked,
    meanCpLoss: checked ? Math.round((total / checked) * 10) / 10 : null,
    counts,
  };
}

/** How many agent moves came from the book, the prep repertoire or the network. */
export function agentTierCounts(moves: MoveRecord[]) {
  const counts = { book: 0, repertoire: 0, policy: 0, other: 0 };
  for (const m of moves) {
    if (m.by !== "agent") continue;
    counts[m.tier ?? "other"] += 1;
  }
  return counts;
}

export function formatPawns(cp: number): string {
  const p = cp / 100;
  return `${p > 0 ? "+" : ""}${p.toFixed(2)}`;
}
