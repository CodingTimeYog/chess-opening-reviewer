import type { MoveRecord } from "../api/types";

export type Tone = "good" | "bad" | "neutral";
export type Topic = "engine" | "masters" | "repertoire";

/** One line of "why this move was good or bad", built from a single group of facts. */
export interface Reason {
  topic: Topic;
  tone: Tone;
  text: string;
}

export const TOPIC_LABEL: Record<Topic, string> = {
  engine: "Stockfish",
  masters: "Master games",
  repertoire: "Your prep",
};

const BAD_NAGS = new Set(["?", "??", "?!"]);
const GOOD_NAGS = new Set(["!", "!!"]);

const pawns = (cp: number) => `${(cp / 100).toFixed(1)} pawn${cp === 100 ? "" : "s"}`;
const share = (n: number) => `${Math.round(n)}%`;
const count = (n: number) => n.toLocaleString("en-US");

/**
 * The reasons behind a move's verdict, one per kind of evidence: the engine, master
 * practice and the prep repertoire. Each reads its own facts, so a missing group (an
 * ungraded agent move, an older backend) just leaves its line out.
 */
export function moveReasons(move: MoveRecord): Reason[] {
  const facts = move.feedback?.facts;
  if (!facts || move.by === "setup") return [];
  const played = facts.played?.san ?? move.san;
  const playedUci = facts.played?.uci ?? move.uci;
  const byUser = move.by === "user";
  const out: Reason[] = [];

  // Engine
  if (facts.classification && facts.cp_loss != null) {
    const best = facts.best;
    if (!best || best.uci === playedUci) {
      out.push({ topic: "engine", tone: "good", text: `${played} is Stockfish's top choice.` });
    } else if (facts.cp_loss === 0) {
      out.push({ topic: "engine", tone: "good", text: `As strong as Stockfish's top choice, ${best.san}.` });
    } else if (facts.classification === "good") {
      out.push({
        topic: "engine",
        tone: "good",
        text: `Within ${pawns(facts.cp_loss)} of Stockfish's top choice, ${best.san}.`,
      });
    } else {
      out.push({
        topic: "engine",
        tone: "bad",
        text: `Loses about ${pawns(facts.cp_loss)}. Stockfish preferred ${best.san}.`,
      });
    }
  }

  // Master practice
  const master = facts.master;
  if (master) {
    const top = master.top[0];
    if (!master.in_book || !top) {
      out.push({
        topic: "masters",
        tone: "neutral",
        text: "No master game in the database reached this position.",
      });
    } else if (top.uci === playedUci) {
      out.push({
        topic: "masters",
        tone: "good",
        text: `The most popular master move: ${share(top.share)} of ${count(master.games)} games.`,
      });
    } else if (master.played_games > 0) {
      out.push({
        topic: "masters",
        tone: "neutral",
        text: `Masters played it in ${count(master.played_games)} of ${count(master.games)} games. The main move is ${top.san} (${share(top.share)}).`,
      });
    } else {
      out.push({
        topic: "masters",
        tone: "bad",
        text: `No master played this in ${count(master.games)} games. Most chose ${top.san} (${share(top.share)}).`,
      });
    }
  }

  // Repertoire. Only the user's own moves are judged against it; for the agent it is
  // context ("did my prep cover this?"), so those lines stay neutral.
  const rep = facts.repertoire;
  if (rep) {
    const names = rep.moves.map((m) => m.san).join(" or ");
    if (rep.played_in_repertoire) {
      out.push({
        topic: "repertoire",
        tone: byUser ? "good" : "neutral",
        text: byUser ? "Your repertoire move." : "A line your prep covers.",
      });
    } else if (rep.covered) {
      out.push({
        topic: "repertoire",
        tone: byUser ? "bad" : "neutral",
        text: byUser
          ? `Not your repertoire move. Your prep plays ${names}.`
          : `A sideline your prep doesn't cover. It expects ${names}.`,
      });
    }
    const note = rep.played_note;
    if (note && note.nags.length) {
      const marks = note.nags.join("");
      const tone: Tone = note.nags.some((n) => BAD_NAGS.has(n))
        ? "bad"
        : note.nags.some((n) => GOOD_NAGS.has(n))
          ? "good"
          : "neutral";
      out.push({ topic: "repertoire", tone, text: `Your prep marks ${played} as ${marks}.` });
    }
  }

  return out;
}

/** Prep comments worth quoting: on the move played, or on the moves the prep recommends. */
export function prepNotes(move: MoveRecord): { san: string; comment: string }[] {
  const rep = move.feedback?.facts.repertoire;
  if (!rep) return [];
  const out = rep.moves.filter((m) => m.comment).map((m) => ({ san: m.san, comment: m.comment }));
  if (rep.played_note?.comment) out.push({ san: move.san, comment: rep.played_note.comment });
  return out;
}

/** True when the facts carry the structured groups this module reads. */
export function hasStructuredFacts(move: MoveRecord): boolean {
  const f = move.feedback?.facts;
  return Boolean(f && (f.master || f.repertoire));
}
