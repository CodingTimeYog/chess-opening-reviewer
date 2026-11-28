/**
 * Open a cited master game on Lichess.
 *
 * The corpus is ChessBase OTB games, which have no Lichess id, and looking games up in the
 * Lichess masters explorer needs a Lichess account token. So the game's PGN (from our own
 * backend) is imported through Lichess's public import endpoint, which needs no account,
 * and the returned game is opened at the cited position. Each import is remembered, so a
 * game is only imported once per browser.
 */

const IMPORT_URL = "https://lichess.org/api/import";
const STORAGE_KEY = "chess-opening-reviewer.lichess-imports";

export class LichessImportError extends Error {}

export interface ImportCache {
  get(gameId: string): string | null;
  set(gameId: string, lichessId: string): void;
}

/** A Lichess game page, opened after `ply` half-moves. */
export function lichessGameUrl(lichessId: string, ply: number): string {
  return `https://lichess.org/${lichessId}${ply > 0 ? `#${ply}` : ""}`;
}

/** Remembers imports in localStorage; falls back to memory where storage is unavailable. */
export function browserImportCache(): ImportCache {
  const memory = new Map<string, string>();
  const read = (): Record<string, string> => {
    try {
      return JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "{}");
    } catch {
      return {};
    }
  };
  return {
    get: (id) => memory.get(id) ?? read()[id] ?? null,
    set: (id, lichessId) => {
      memory.set(id, lichessId);
      try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify({ ...read(), [id]: lichessId }));
      } catch {
        // Private mode: the in-memory copy still saves a re-import this session.
      }
    },
  };
}

interface Deps {
  cache: ImportCache;
  fetchPgn: (gameId: string) => Promise<string>;
  post?: (body: URLSearchParams) => Promise<Response>;
}

const defaultPost = (body: URLSearchParams) =>
  fetch(IMPORT_URL, { method: "POST", body, headers: { Accept: "application/json" } });

/** The Lichess URL for a corpus game at `ply`, importing it first if needed. */
export async function importedGameUrl(gameId: string, ply: number, deps: Deps): Promise<string> {
  const known = deps.cache.get(gameId);
  if (known) return lichessGameUrl(known, ply);

  const pgn = await deps.fetchPgn(gameId);
  let res: Response;
  try {
    res = await (deps.post ?? defaultPost)(new URLSearchParams({ pgn }));
  } catch {
    throw new LichessImportError("Couldn't reach Lichess. Check your connection and try again.");
  }
  if (res.status === 429)
    throw new LichessImportError("Lichess has had too many imports from you this hour. Try again later.");
  if (!res.ok) throw new LichessImportError(`Lichess didn't accept this game (error ${res.status}).`);
  const { id } = (await res.json()) as { id?: string };
  if (!id) throw new LichessImportError("Lichess didn't return a game id.");
  deps.cache.set(gameId, id);
  return lichessGameUrl(id, ply);
}

type Tab = Pick<Window, "close"> & { location: { href: string }; document: { title: string } };

/**
 * Open a tab immediately (inside the click, so popup blockers allow it), then send it to
 * the game once the URL is known. If the tab was blocked, navigate this one instead.
 */
export async function openOnLichess(
  resolveUrl: () => Promise<string>,
  open: () => Tab | null = () => window.open("", "_blank") as Tab | null,
): Promise<void> {
  const tab = open();
  if (tab) tab.document.title = "Opening on Lichess…";
  try {
    const url = await resolveUrl();
    if (tab) tab.location.href = url;
    else window.location.href = url;
  } catch (e) {
    tab?.close();
    throw e;
  }
}
