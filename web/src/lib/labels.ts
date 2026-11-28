import type { Classification, Tier } from "../api/types";

const AGENTS: Record<string, { name: string; about: string }> = {
  hybrid: {
    name: "Hybrid",
    about: "Book moves where masters have been, then the prep repertoire, then the network.",
  },
  resnet_main: {
    name: "Network only",
    about: "The trained policy network on every move, even in known theory.",
  },
  book: {
    name: "Book only",
    about: "Samples master moves by frequency. Plays a random move once out of book.",
  },
};

export const agentName = (id: string) => AGENTS[id]?.name ?? id;
export const agentAbout = (id: string) => AGENTS[id]?.about ?? "";

export const TIER_LABEL: Record<Tier, string> = {
  book: "Book",
  repertoire: "Prep",
  policy: "Network",
};

export const TIER_ABOUT: Record<Tier, string> = {
  book: "Played by masters from this exact position",
  repertoire: "From the prep repertoire",
  policy: "Chosen by the neural network",
};

export const CLASS_LABEL: Record<Classification, string> = {
  good: "Good",
  inaccuracy: "Inaccuracy",
  mistake: "Mistake",
  blunder: "Blunder",
};

export const EVENT_LABEL: Record<string, string> = {
  left_repertoire: "Left the repertoire",
  left_book: "Left master practice",
  eval_swing: "Engine swing",
  castled: "Castled",
  queens_off: "Queens traded",
  minor_piece_trade: "Minor pieces traded",
  structure_shift: "Pawn structure changed",
  opening_end: "Opening phase over",
};

export function endReason(reason: unknown): string {
  if (reason === "ply_cap") return "You reached move 20, where the opening phase ends.";
  if (reason === "out_of_book")
    return "Both sides left the book and the repertoire, so the opening phase is over.";
  return "The opening phase is over.";
}

/** When move feedback is shown. Front-end only: the backend grades every move either way. */
export type FeedbackMode = "live" | "end";

export const FEEDBACK_MODES: { value: FeedbackMode; name: string; about: string }[] = [
  { value: "live", name: "Live coaching", about: "See why each move was good or bad as you play." },
  { value: "end", name: "Review at the end", about: "Just the board while you play. The full review comes after." },
];
