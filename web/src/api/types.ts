// Shapes from docs/API.md. The schema of record is ./openapi.json.

export type Color = "white" | "black";
export type Classification = "good" | "inaccuracy" | "mistake" | "blunder";
export type Tier = "book" | "repertoire" | "policy";
export type GameStatus = "active" | "opening_over" | "game_over";

export interface Opening {
  id: string;
  name: string;
  user_color: Color;
  root_moves: string[];
  root_fen: string;
}

export interface AgentsInfo {
  agents: string[];
  default: string;
  llm: boolean;
}

export interface SanMove {
  uci: string;
  san: string;
}

export interface Citation {
  game_id: string;
  white: string;
  black: string;
  white_elo: number | null;
  black_elo: number | null;
  year: number | null;
  event: string | null;
  result: string;
  move_uci: string | null;
  move_san: string | null;
}

export interface MasterMove extends SanMove {
  games: number;
  share: number; // percent
}

/** How often masters reached the position and what they played there. */
export interface MasterFacts {
  in_book: boolean;
  games: number;
  top: MasterMove[];
  played_games: number;
}

export interface RepertoireMove extends SanMove {
  comment: string;
}

/** What the prep files say about the position and the move played. */
export interface RepertoireFacts {
  covered: boolean;
  moves: RepertoireMove[];
  played_in_repertoire: boolean;
  played_note: { nags: string[]; comment: string } | null;
}

export interface Facts {
  classification?: Classification | null;
  cp_loss?: number | null;
  best?: SanMove | null;
  eval_best_cp?: number | null; // mover's point of view
  eval_played_cp?: number | null; // mover's point of view
  played?: SanMove;
  master?: MasterFacts;
  repertoire?: RepertoireFacts;
  reason?: string;
  [key: string]: unknown;
}

export interface Feedback {
  text: string;
  llm_text?: string | null;
  facts: Facts;
  citations: Citation[];
}

export interface MoveRecord {
  ply: number;
  side: Color;
  uci: string;
  san: string;
  by: "setup" | "user" | "agent";
  agent: string | null;
  tier: Tier | null;
  fen: string;
  feedback: Feedback | null;
  similar_games: unknown[];
}

export interface GameEvent {
  type: string;
  ply: number;
  severity: string;
  side: Color;
  feedback: Feedback;
}

export interface GameState {
  game_id: string;
  opening_id: string;
  mode: "play" | "watch";
  start: "root" | "initial";
  user_color: Color | null;
  agents: { white: string | null; black: string | null };
  status: GameStatus;
  fen: string;
  ply: number;
  turn: Color;
  legal_moves: string[];
  moves: MoveRecord[];
  events: GameEvent[];
  pgn: string;
}

export interface MoveResponse {
  move: MoveRecord;
  agent_reply: MoveRecord | null;
  events: GameEvent[];
  state: GameState;
}

export interface MasterGame {
  game_id: string;
  white: string;
  black: string;
  year: number | null;
  event: string | null;
  result: string;
  pgn: string;
  [key: string]: unknown;
}

export interface PositionAnalysis {
  fen: string;
  best: SanMove;
  eval_cp: number; // side to move's point of view
  [key: string]: unknown;
}

export interface NewGameRequest {
  opening_id: string;
  mode?: "play" | "watch";
  agent?: string;
  user_color?: Color | null;
  start?: "root" | "initial";
  temperature?: number;
  analyse_agent_moves?: boolean;
}
