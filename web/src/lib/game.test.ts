import { describe, expect, it } from "vitest";
import { parseError } from "../api/client";
import type { MoveRecord } from "../api/types";
import {
  agentTierCounts,
  applyUci,
  isPromotion,
  legalTargets,
  moveRows,
  sideSummary,
} from "./game";

const START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

function rec(ply: number, over: Partial<MoveRecord> = {}): MoveRecord {
  return {
    ply,
    side: ply % 2 === 0 ? "white" : "black",
    uci: "e2e4",
    san: "e4",
    by: "user",
    agent: null,
    tier: null,
    fen: START,
    feedback: null,
    similar_games: [],
    ...over,
  };
}

describe("legal move helpers", () => {
  const legal = ["e2e4", "e2e3", "g1f3", "a7a8q", "a7a8n", "a7b8q"];

  it("lists the target squares of one piece", () => {
    expect(legalTargets(legal, "e2").sort()).toEqual(["e3", "e4"]);
    expect(legalTargets(legal, "a7").sort()).toEqual(["a8", "b8"]);
    expect(legalTargets(legal, "h2")).toEqual([]);
  });

  it("detects promotions from the legal move list", () => {
    expect(isPromotion(legal, "a7", "a8")).toBe(true);
    expect(isPromotion(legal, "e2", "e4")).toBe(false);
  });
});

describe("applyUci", () => {
  it("plays a legal move and returns the new FEN", () => {
    expect(applyUci(START, "e2e4")).toMatch(/^rnbqkbnr\/pppppppp\/8\/8\/4P3\//);
  });
  it("returns null for an illegal move instead of throwing", () => {
    expect(applyUci(START, "e2e5")).toBeNull();
  });
});

describe("moveRows", () => {
  it("pairs plies into numbered rows starting with White", () => {
    const rows = moveRows([rec(0), rec(1), rec(2)]);
    expect(rows.map((r) => r.number)).toEqual([1, 2]);
    expect(rows[0].white?.ply).toBe(0);
    expect(rows[0].black?.ply).toBe(1);
    expect(rows[1].black).toBeUndefined();
  });

  it("leaves the white cell empty when a row starts on a black move", () => {
    const rows = moveRows([rec(5)]);
    expect(rows).toHaveLength(1);
    expect(rows[0].number).toBe(3);
    expect(rows[0].white).toBeUndefined();
  });
});

describe("summaries", () => {
  const graded = (ply: number, cls: string, loss: number, by: MoveRecord["by"]) =>
    rec(ply, {
      by,
      feedback: { text: "", facts: { classification: cls as never, cp_loss: loss }, citations: [] },
    });

  it("averages cp loss over engine-checked moves of one side only", () => {
    const moves = [
      graded(0, "good", 0, "user"),
      graded(1, "blunder", 300, "agent"),
      graded(2, "mistake", 120, "user"),
      rec(3, { by: "agent" }),
    ];
    const white = sideSummary(moves, "white");
    expect(white.checked).toBe(2);
    expect(white.meanCpLoss).toBe(60);
    expect(white.counts).toEqual({ good: 1, inaccuracy: 0, mistake: 1, blunder: 0 });
    expect(sideSummary(moves, "black").checked).toBe(1);
  });

  it("ignores setup moves and reports null mean when nothing was checked", () => {
    const s = sideSummary([graded(0, "good", 0, "setup")], "white");
    expect(s.checked).toBe(0);
    expect(s.meanCpLoss).toBeNull();
  });

  it("counts which part of the hybrid agent answered", () => {
    const moves = [
      rec(1, { by: "agent", tier: "book" }),
      rec(3, { by: "agent", tier: "book" }),
      rec(5, { by: "agent", tier: "policy" }),
      rec(7, { by: "agent", tier: null }),
    ];
    expect(agentTierCounts(moves)).toEqual({ book: 2, repertoire: 0, policy: 1, other: 1 });
  });
});

describe("parseError", () => {
  it("reads the backend's error shape", () => {
    const e = parseError(400, {
      detail: { error: "illegal_move", message: "a1a8 is not legal here", legal_moves: ["e2e4"] },
    });
    expect(e.code).toBe("illegal_move");
    expect(e.legalMoves).toEqual(["e2e4"]);
  });
  it("reads FastAPI validation errors", () => {
    const e = parseError(422, { detail: [{ msg: "field required" }] });
    expect(e.code).toBe("validation_error");
    expect(e.message).toBe("field required");
  });
});
