import { describe, expect, it, vi } from "vitest";
import { importedGameUrl, lichessGameUrl, LichessImportError, openOnLichess, type ImportCache } from "./lichess";

function memoryCache(): ImportCache {
  const data = new Map<string, string>();
  return { get: (k) => data.get(k) ?? null, set: (k, v) => void data.set(k, v) };
}

const PGN = '[White "A"]\n[Black "B"]\n[Result "1-0"]\n\n1. e4 e5 1-0';

describe("lichessGameUrl", () => {
  it("opens the game at the position the master game reached", () => {
    expect(lichessGameUrl("pALHohPV", 9)).toBe("https://lichess.org/pALHohPV#9");
  });
  it("has no anchor at the start of the game", () => {
    expect(lichessGameUrl("pALHohPV", 0)).toBe("https://lichess.org/pALHohPV");
  });
});

describe("importedGameUrl", () => {
  it("imports once, then reuses the Lichess id", async () => {
    const cache = memoryCache();
    const fetchPgn = vi.fn(async () => PGN);
    const post = vi.fn(async () => new Response(JSON.stringify({ id: "abc12345", url: "x" }), { status: 200 }));
    expect(await importedGameUrl("g1", 6, { cache, fetchPgn, post })).toBe("https://lichess.org/abc12345#6");
    expect(await importedGameUrl("g1", 8, { cache, fetchPgn, post })).toBe("https://lichess.org/abc12345#8");
    expect(post).toHaveBeenCalledTimes(1);
    expect(fetchPgn).toHaveBeenCalledTimes(1);
  });

  it("sends the PGN as a form field", async () => {
    const post = vi.fn(async (_body: URLSearchParams) => new Response(JSON.stringify({ id: "abc12345" }), { status: 200 }));
    await importedGameUrl("g2", 1, { cache: memoryCache(), fetchPgn: async () => PGN, post });
    const body = post.mock.calls[0][0];
    expect(body.get("pgn")).toBe(PGN);
  });

  it("explains a rate limit", async () => {
    const post = async () => new Response("", { status: 429 });
    const run = importedGameUrl("g3", 1, { cache: memoryCache(), fetchPgn: async () => PGN, post });
    await expect(run).rejects.toThrow(LichessImportError);
    await expect(run).rejects.toThrow(/too many/i);
  });

  it("reports a failed import", async () => {
    const post = async () => new Response("bad pgn", { status: 400 });
    await expect(
      importedGameUrl("g4", 1, { cache: memoryCache(), fetchPgn: async () => PGN, post }),
    ).rejects.toThrow(/didn't accept/i);
  });
});

describe("openOnLichess", () => {
  it("points the tab it opened right away at the game", async () => {
    const tab = { location: { href: "" }, close: vi.fn(), document: { title: "" } };
    await openOnLichess(() => Promise.resolve("https://lichess.org/abc#3"), () => tab as never);
    expect(tab.location.href).toBe("https://lichess.org/abc#3");
  });

  it("closes the tab and rethrows when the import fails", async () => {
    const tab = { location: { href: "" }, close: vi.fn(), document: { title: "" } };
    await expect(openOnLichess(() => Promise.reject(new Error("nope")), () => tab as never)).rejects.toThrow("nope");
    expect(tab.close).toHaveBeenCalled();
  });
});
