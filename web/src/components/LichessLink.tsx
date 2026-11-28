import { useState } from "react";
import { api } from "../api/client";
import { browserImportCache, importedGameUrl, openOnLichess } from "../lib/lichess";

const cache = browserImportCache();

interface Props {
  gameId: string;
  /** Half-moves played before the cited position, so Lichess opens right there. */
  ply: number;
}

/** "View on Lichess": imports the master game to Lichess once, then opens it at the position. */
export default function LichessLink({ gameId, ply }: Props) {
  const [state, setState] = useState<"idle" | "busy" | "error">("idle");
  const [message, setMessage] = useState("");

  const open = async () => {
    setState("busy");
    try {
      await openOnLichess(() =>
        importedGameUrl(gameId, ply, {
          cache,
          fetchPgn: async (id) => (await api.masterGame(id)).pgn,
        }),
      );
      setState("idle");
    } catch (e) {
      setMessage((e as Error).message);
      setState("error");
    }
  };

  return (
    <span className="lichess">
      <button
        className="lichess__btn"
        onClick={open}
        disabled={state === "busy"}
        title="Opens this game on Lichess at this position. The first time, it imports a copy of the game to Lichess."
      >
        {state === "busy" ? "Opening…" : "View on Lichess ↗"}
      </button>
      {state === "error" && <span className="lichess__err">{message}</span>}
    </span>
  );
}
