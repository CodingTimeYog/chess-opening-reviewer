import { useState } from "react";
import type { GameState, NewGameRequest } from "./api/types";
import type { FeedbackMode } from "./lib/labels";
import GamePage from "./pages/GamePage";
import MainMenu from "./pages/MainMenu";
import PlaySetup from "./pages/PlaySetup";

type View =
  | { name: "menu" }
  | { name: "setup" }
  | { name: "game"; game: GameState; request: NewGameRequest; feedbackMode: FeedbackMode };

export default function App() {
  const [view, setView] = useState<View>({ name: "menu" });

  if (view.name === "setup")
    return (
      <PlaySetup
        onBack={() => setView({ name: "menu" })}
        onStarted={(game, request, feedbackMode) => setView({ name: "game", game, request, feedbackMode })}
      />
    );
  if (view.name === "game")
    return (
      <GamePage
        key={view.game.game_id}
        initial={view.game}
        request={view.request}
        feedbackMode={view.feedbackMode}
        onMenu={() => setView({ name: "menu" })}
        onNewGame={() => setView({ name: "setup" })}
      />
    );
  return <MainMenu onPlay={() => setView({ name: "setup" })} />;
}
