import { describe, expect, it } from "vitest";
import type { Facts, MoveRecord } from "../api/types";
import { moveReasons, prepNotes } from "./feedback";

const BA4 = { uci: "b5a4", san: "Ba4" };
const BXC6 = { uci: "b5c6", san: "Bxc6" };

function move(facts: Partial<Facts>, over: Partial<MoveRecord> = {}): MoveRecord {
  return {
    ply: 6,
    side: "white",
    uci: "b5a4",
    san: "Ba4",
    by: "user",
    agent: null,
    tier: null,
    fen: "",
    feedback: { text: "template text", facts: { played: BA4, ...facts } as Facts, citations: [] },
    similar_games: [],
    ...over,
  };
}

const master = (over = {}) => ({
  in_book: true,
  games: 2398,
  top: [{ ...BA4, games: 2270, share: 94.7 }, { ...BXC6, games: 128, share: 5.3 }],
  played_games: 2270,
  ...over,
});

const engine = (over: Partial<Facts> = {}): Partial<Facts> => ({
  classification: "good",
  cp_loss: 0,
  best: BA4,
  ...over,
});

describe("moveReasons", () => {
  it("praises the engine's first choice", () => {
    const [r] = moveReasons(move(engine()));
    expect(r).toMatchObject({ topic: "engine", tone: "good" });
    expect(r.text).toMatch(/top choice/);
  });

  it("names the better move and the loss for a mistake", () => {
    const m = move(engine({ classification: "mistake", cp_loss: 140, best: BA4 }), {
      san: "Bxc6",
      uci: "b5c6",
    });
    m.feedback!.facts.played = BXC6;
    const [r] = moveReasons(m);
    expect(r.tone).toBe("bad");
    expect(r.text).toContain("1.4 pawns");
    expect(r.text).toContain("Ba4");
  });

  it("treats a small loss as fine", () => {
    const m = move(engine({ cp_loss: 30, best: BXC6 }));
    expect(moveReasons(m)[0]).toMatchObject({ tone: "good" });
    expect(moveReasons(m)[0].text).toContain("0.3 pawns");
  });

  it("reports the most popular master move", () => {
    const r = moveReasons(move({ ...engine(), master: master() })).find((x) => x.topic === "masters");
    expect(r).toMatchObject({ tone: "good" });
    expect(r!.text).toContain("95%");
  });

  it("flags a move no master played", () => {
    const m = move({ master: master({ played_games: 0, top: [{ ...BXC6, games: 2398, share: 100 }] }) });
    const r = moveReasons(m).find((x) => x.topic === "masters");
    expect(r).toMatchObject({ tone: "bad" });
    expect(r!.text).toContain("Bxc6");
  });

  it("says when the position is unknown to masters", () => {
    const r = moveReasons(move({ master: master({ in_book: false, games: 0, top: [], played_games: 0 }) }));
    expect(r.find((x) => x.topic === "masters")).toMatchObject({ tone: "neutral" });
  });

  it("marks the user's repertoire move as good and a deviation as bad", () => {
    const rep = { covered: true, moves: [{ ...BA4, comment: "" }], played_in_repertoire: true, played_note: null };
    expect(moveReasons(move({ repertoire: rep })).find((x) => x.topic === "repertoire")).toMatchObject({
      tone: "good",
    });
    const off = { ...rep, played_in_repertoire: false };
    const r = moveReasons(move({ repertoire: off })).find((x) => x.topic === "repertoire");
    expect(r).toMatchObject({ tone: "bad" });
    expect(r!.text).toContain("Ba4");
  });

  it("keeps the agent's repertoire reasons neutral", () => {
    const rep = { covered: true, moves: [{ ...BA4, comment: "" }], played_in_repertoire: false, played_note: null };
    const r = moveReasons(move({ repertoire: rep }, { by: "agent" })).find((x) => x.topic === "repertoire");
    expect(r?.tone).toBe("neutral");
  });

  it("uses the prep's own annotation", () => {
    const rep = {
      covered: false,
      moves: [],
      played_in_repertoire: false,
      played_note: { nags: ["?!"], comment: "too slow" },
    };
    const r = moveReasons(move({ repertoire: rep })).find((x) => x.topic === "repertoire");
    expect(r).toMatchObject({ tone: "bad" });
    expect(r!.text).toContain("?!");
  });

  it("returns nothing for setup moves or moves without feedback", () => {
    expect(moveReasons(move(engine(), { by: "setup" }))).toEqual([]);
    expect(moveReasons({ ...move({}), feedback: null })).toEqual([]);
  });
});

describe("prepNotes", () => {
  it("collects the comments worth quoting", () => {
    const rep = {
      covered: true,
      moves: [{ ...BA4, comment: "Keeps the pin." }, { ...BXC6, comment: "" }],
      played_in_repertoire: true,
      played_note: null,
    };
    expect(prepNotes(move({ repertoire: rep }))).toEqual([{ san: "Ba4", comment: "Keeps the pin." }]);
  });
});
