import { describe, expect, it } from "vitest";
import type { Classification, GameEvent, MoveRecord } from "../api/types";
import { evalBarShare, evalVerdict, gameGrade, keyMoments, lastKnownEval, toUserPov, worstMove } from "./review";

function rec(ply: number, cls: Classification | null, loss: number | null, over: Partial<MoveRecord> = {}): MoveRecord {
  return {
    ply,
    side: ply % 2 === 0 ? "white" : "black",
    uci: "e2e4",
    san: `m${ply}`,
    by: "user",
    agent: null,
    tier: null,
    fen: "",
    feedback:
      cls === null
        ? null
        : { text: "", facts: { classification: cls, cp_loss: loss, eval_played_cp: 30 }, citations: [] },
    similar_games: [],
    ...over,
  };
}

describe("evaluation helpers", () => {
  it("turns a side-to-move eval into the user's point of view", () => {
    expect(toUserPov(50, "white", "white")).toBe(50);
    expect(toUserPov(50, "black", "white")).toBe(-50);
  });

  it("describes who is better", () => {
    expect(evalVerdict(10).tone).toBe("neutral");
    expect(evalVerdict(80).label).toMatch(/slightly better/);
    expect(evalVerdict(-180).label).toMatch(/worse/);
    expect(evalVerdict(1000).label).toMatch(/winning/);
    expect(evalVerdict(-1000).tone).toBe("bad");
  });

  it("maps evals onto a bar", () => {
    expect(evalBarShare(0)).toBeCloseTo(0.5);
    expect(evalBarShare(400)).toBeGreaterThan(0.75);
    expect(evalBarShare(-400)).toBeLessThan(0.25);
    expect(evalBarShare(1000)).toBeLessThanOrEqual(1);
  });

  it("falls back to the last graded move's eval, from the user's side", () => {
    const moves = [rec(0, "good", 0), rec(1, "good", 0, { by: "agent" }), rec(2, null, null)];
    // ply 1 is Black's move with +30 for Black, so -30 for a White user.
    expect(lastKnownEval(moves, "white")).toBe(-30);
    expect(lastKnownEval([], "white")).toBeNull();
  });
});

describe("gameGrade", () => {
  it("rates a clean game as excellent", () => {
    const g = gameGrade([rec(0, "good", 0), rec(2, "good", 10)], "white");
    expect(g.label).toBe("Excellent");
    expect(g.sentence).toContain("2 graded moves");
  });

  it("never rates a game with a blunder as solid", () => {
    const moves = [rec(0, "good", 0), rec(2, "good", 0), rec(4, "good", 0), rec(6, "blunder", 250)];
    expect(["Shaky", "Rough"]).toContain(gameGrade(moves, "white").label);
  });

  it("ignores the opponent's and setup moves", () => {
    const moves = [rec(0, "good", 0), rec(1, "blunder", 500, { by: "agent" }), rec(2, "blunder", 500, { by: "setup" })];
    expect(gameGrade(moves, "white").label).toBe("Excellent");
  });

  it("handles a game with nothing graded", () => {
    expect(gameGrade([], "white").label).toBe("No grade");
  });
});

describe("moments", () => {
  it("finds the user's costliest move, only if it actually cost something", () => {
    const moves = [rec(0, "inaccuracy", 60), rec(2, "mistake", 140), rec(1, "blunder", 400, { by: "agent" })];
    expect(worstMove(moves, "white")?.ply).toBe(2);
    expect(worstMove([rec(0, "good", 20)], "white")).toBeNull();
  });

  it("lists when the user left the repertoire and the book, in order", () => {
    const ev = (type: string, ply: number, side: "white" | "black"): GameEvent => ({
      type,
      ply,
      side,
      severity: "info",
      feedback: { text: "", facts: {}, citations: [] },
    });
    const moves = [rec(4, "good", 0), rec(8, "mistake", 120)];
    const out = keyMoments(moves, [ev("left_book", 8, "white"), ev("left_repertoire", 4, "white"), ev("left_book", 5, "black")], "white");
    expect(out.map((m) => m.kind)).toEqual(["left_repertoire", "left_book", "worst"]);
  });
});
