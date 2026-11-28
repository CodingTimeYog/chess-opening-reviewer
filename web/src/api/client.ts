import type {
  AgentsInfo,
  GameState,
  MoveResponse,
  NewGameRequest,
  MasterGame,
  Opening,
  PositionAnalysis,
} from "./types";

const STORAGE_KEY = "chess-opening-reviewer.api-url";
export const DEFAULT_API_URL: string =
  import.meta.env.VITE_API_URL ?? "http://localhost:8000";

export function getApiUrl(): string {
  try {
    return localStorage.getItem(STORAGE_KEY) || DEFAULT_API_URL;
  } catch {
    return DEFAULT_API_URL;
  }
}

export function setApiUrl(url: string): void {
  try {
    const clean = url.trim().replace(/\/+$/, "");
    if (!clean || clean === DEFAULT_API_URL) localStorage.removeItem(STORAGE_KEY);
    else localStorage.setItem(STORAGE_KEY, clean);
  } catch {
    // Storage can be unavailable (private mode); the default URL still works.
  }
}

/** An error from the backend, or a network failure (status 0). */
export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
    message: string,
    readonly legalMoves?: string[],
  ) {
    super(message);
  }
}

/** Turn a non-2xx response body into an ApiError, per the error shape in docs/API.md. */
export function parseError(status: number, body: unknown): ApiError {
  const detail = (body as { detail?: unknown } | null)?.detail;
  if (detail && typeof detail === "object" && !Array.isArray(detail)) {
    const d = detail as { error?: string; message?: string; legal_moves?: string[] };
    return new ApiError(status, d.error ?? "error", d.message ?? `Request failed (${status})`, d.legal_moves);
  }
  if (Array.isArray(detail)) {
    // FastAPI's 422 validation errors.
    const msg = detail.map((d: { msg?: string }) => d.msg).filter(Boolean).join("; ");
    return new ApiError(status, "validation_error", msg || "The request was not valid");
  }
  return new ApiError(status, "error", `Request failed (${status})`);
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const base = getApiUrl();
  let res: Response;
  try {
    res = await fetch(base + path, {
      ...init,
      headers: { "Content-Type": "application/json", ...init?.headers },
    });
  } catch {
    throw new ApiError(0, "unreachable", `Can't reach the backend at ${base}.`);
  }
  const body = await res.json().catch(() => null);
  if (!res.ok) throw parseError(res.status, body);
  return body as T;
}

export const api = {
  health: () => request<{ status: string }>("/health"),
  openings: () => request<Opening[]>("/openings"),
  agents: () => request<AgentsInfo>("/agents"),
  newGame: (req: NewGameRequest) =>
    request<GameState>("/games", { method: "POST", body: JSON.stringify(req) }),
  getGame: (id: string) => request<GameState>(`/games/${id}`),
  move: (id: string, uci: string) =>
    request<MoveResponse>(`/games/${id}/moves`, {
      method: "POST",
      body: JSON.stringify({ uci }),
    }),
  reset: (id: string) => request<GameState>(`/games/${id}/reset`, { method: "POST" }),
  undo: (id: string) => request<GameState>(`/games/${id}/undo`, { method: "POST" }),
  masterGame: (gameId: string) => request<MasterGame>(`/master-games/${encodeURIComponent(gameId)}`),
  analyze: (fen: string) =>
    request<PositionAnalysis>(`/positions/analyze?fen=${encodeURIComponent(fen)}`),
};
