import { useEffect, useState } from "react";
import { api, ApiError } from "../api/client";
import type { AgentsInfo, Color, GameState, NewGameRequest, Opening } from "../api/types";
import { agentAbout, agentName, FEEDBACK_MODES, type FeedbackMode } from "../lib/labels";

interface Props {
  onBack: () => void;
  onStarted: (game: GameState, request: NewGameRequest, feedbackMode: FeedbackMode) => void;
}

const VARIETY = [
  { value: 0, label: "None: always its top move" },
  { value: 0.5, label: "A little" },
  { value: 1, label: "Normal" },
];

export default function PlaySetup({ onBack, onStarted }: Props) {
  const [openings, setOpenings] = useState<Opening[] | null>(null);
  const [agents, setAgents] = useState<AgentsInfo | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [color, setColor] = useState<Color>("white");
  const [openingOverride, setOpeningOverride] = useState<string>("auto");
  const [agent, setAgent] = useState<string>("");
  const [temperature, setTemperature] = useState(1);
  const [start, setStart] = useState<"root" | "initial">("root");
  const [gradeAgent, setGradeAgent] = useState(true);
  const [feedbackMode, setFeedbackMode] = useState<FeedbackMode>("live");

  const [starting, setStarting] = useState(false);
  const [startError, setStartError] = useState<string | null>(null);

  useEffect(() => {
    Promise.all([api.openings(), api.agents()])
      .then(([o, a]) => {
        setOpenings(o);
        setAgents(a);
        setAgent(a.default);
      })
      .catch((e: ApiError) =>
        setLoadError(
          e.status === 0
            ? `${e.message} Start the backend, then come back to this screen.`
            : e.message,
        ),
      );
  }, []);

  const openingFor = (c: Color) => openings?.find((o) => o.user_color === c);
  const opening =
    openingOverride === "auto"
      ? openingFor(color)
      : openings?.find((o) => o.id === openingOverride);

  const startGame = async () => {
    if (!opening) return;
    const request: NewGameRequest = {
      opening_id: opening.id,
      mode: "play",
      agent,
      user_color: color,
      start,
      temperature,
      analyse_agent_moves: gradeAgent,
    };
    setStarting(true);
    setStartError(null);
    try {
      onStarted(await api.newGame(request), request, feedbackMode);
    } catch (e) {
      setStartError((e as ApiError).message);
      setStarting(false);
    }
  };

  return (
    <main className="setup">
      <button className="link back" onClick={onBack}>
        Back to menu
      </button>
      <h1>Play</h1>

      {loadError && <p className="alert">{loadError}</p>}

      <fieldset className="sides" disabled={!openings}>
        <legend>Choose your side</legend>
        {(["white", "black"] as Color[]).map((c) => (
          <label key={c} className={`side side--${c}`}>
            <input
              type="radio"
              name="side"
              value={c}
              checked={color === c}
              onChange={() => setColor(c)}
            />
            <span className="side__king" aria-hidden="true">♚</span>
            <span className="side__name">{c === "white" ? "White" : "Black"}</span>
            <span className="side__opening">
              {openingFor(c)?.name ?? (c === "white" ? "Ruy Lopez" : "Sicilian Taimanov")}
            </span>
          </label>
        ))}
      </fieldset>

      <fieldset className="fbmodes" disabled={!openings}>
        <legend>Feedback</legend>
        {FEEDBACK_MODES.map((m) => (
          <label key={m.value} className="fbmode">
            <input
              type="radio"
              name="feedback"
              value={m.value}
              checked={feedbackMode === m.value}
              onChange={() => setFeedbackMode(m.value)}
            />
            <span className="fbmode__name">{m.name}</span>
            <span className="fbmode__about">{m.about}</span>
          </label>
        ))}
      </fieldset>

      {opening && (
        <p className="setup__summary">
          You play <strong>{color === "white" ? "White" : "Black"}</strong> in the <strong>{opening.name}</strong>
          {start === "root" ? (
            <>
              , starting after <span className="san">{rootLine(opening.root_moves)}</span>
            </>
          ) : (
            ", starting from move one"
          )}
          . The opening phase ends at move 20.
        </p>
      )}

      <details className="options">
        <summary>More options</summary>
        <div className="options__grid">
          <label>
            <span>Opponent</span>
            <select value={agent} onChange={(e) => setAgent(e.target.value)}>
              {agents?.agents.map((a) => (
                <option key={a} value={a}>
                  {agentName(a)}
                  {a === agents.default ? " (default)" : ""}
                </option>
              ))}
            </select>
            <small>{agentAbout(agent)}</small>
          </label>

          <label>
            <span>Variety in the agent's moves</span>
            <select
              value={temperature}
              onChange={(e) => setTemperature(Number(e.target.value))}
            >
              {VARIETY.map((v) => (
                <option key={v.value} value={v.value}>
                  {v.label}
                </option>
              ))}
            </select>
            <small>With none, the agent plays the same line every game.</small>
          </label>

          <label>
            <span>Opening</span>
            <select value={openingOverride} onChange={(e) => setOpeningOverride(e.target.value)}>
              <option value="auto">Match my side</option>
              {openings?.map((o) => (
                <option key={o.id} value={o.id}>
                  {o.name}
                </option>
              ))}
            </select>
            <small>Pick the other opening to play against your own repertoire.</small>
          </label>

          <label>
            <span>Start from</span>
            <select
              value={start}
              onChange={(e) => setStart(e.target.value as "root" | "initial")}
            >
              <option value="root">The opening's starting position</option>
              <option value="initial">Move one</option>
            </select>
            <small>From move one, either side can steer away from the opening.</small>
          </label>

          <label className="check">
            <input
              type="checkbox"
              checked={gradeAgent}
              onChange={(e) => setGradeAgent(e.target.checked)}
            />
            <span>
              Grade the agent's moves with Stockfish
              <small>Shows how well it plays. Each reply takes about a second longer.</small>
            </span>
          </label>
        </div>
      </details>

      {startError && <p className="alert">{startError}</p>}
      <button
        className="btn btn--primary btn--large"
        disabled={!opening || !agent || starting}
        onClick={startGame}
      >
        {starting ? "Starting…" : "Start game"}
      </button>
    </main>
  );
}

function rootLine(moves: string[]): string {
  return moves
    .map((m, i) => (i % 2 === 0 ? `${i / 2 + 1}.${m}` : m))
    .join(" ");
}
