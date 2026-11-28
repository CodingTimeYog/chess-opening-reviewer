import ServerStatus from "../components/ServerStatus";

interface Mode {
  id: string;
  name: string;
  about: string;
  ready: boolean;
}

const MODES: Mode[] = [
  {
    id: "play",
    name: "Play",
    about: "Play your opening against the agent, with engine feedback on every move.",
    ready: true,
  },
  {
    id: "watch",
    name: "Watch the agents",
    about: "Two agents play each other from the opening's starting position.",
    ready: false,
  },
  {
    id: "review",
    name: "Review a game",
    about: "Step back through a finished game with the master games behind each move.",
    ready: false,
  },
  {
    id: "explain",
    name: "Explain a move",
    about: "Ask what a move is trying to achieve in the position.",
    ready: false,
  },
];

export default function MainMenu({ onPlay }: { onPlay: () => void }) {
  return (
    <main className="menu">
      <header className="menu__head">
        <div className="menu__mark" aria-hidden="true">
          <MiniBoard />
        </div>
        <div>
          <h1>Opening Reviewer</h1>
          <p className="lede">
            Train the Ruy Lopez and the Sicilian Taimanov against an agent that learned
            from master games.
          </p>
        </div>
      </header>

      <nav className="modes" aria-label="Modes">
        {MODES.map((m) => (
          <button
            key={m.id}
            className="mode"
            disabled={!m.ready}
            onClick={m.ready ? onPlay : undefined}
          >
            <span className="mode__name">{m.name}</span>
            <span className="mode__about">{m.about}</span>
            {!m.ready && <span className="mode__soon">Coming later</span>}
          </button>
        ))}
      </nav>

      <ServerStatus />
    </main>
  );
}

/** The Ruy Lopez root position after 3.Bb5, drawn as a tiny 8x8 grid. */
function MiniBoard() {
  const rows = [
    "r.bqkbnr",
    "pppp.ppp",
    "..n.....",
    ".B..p...",
    "....P...",
    ".....N..",
    "PPPP.PPP",
    "RNBQK..R",
  ];
  // Solid glyphs for both colours (coloured in CSS); U+FE0E keeps the pawn from
  // rendering as an emoji on some systems.
  const glyph: Record<string, string> = {
    k: "♚", q: "♛", r: "♜", b: "♝", n: "♞", p: "♟\uFE0E",
  };
  return (
    <div className="mini">
      {rows.flatMap((row, r) =>
        [...row].map((c, f) => (
          <span key={`${r}${f}`} className={(r + f) % 2 ? "mini__sq mini__sq--dark" : "mini__sq"}>
            {c !== "." && (
              <span className={c === c.toUpperCase() ? "mini__pc mini__pc--w" : "mini__pc mini__pc--b"}>
                {glyph[c.toLowerCase()]}
              </span>
            )}
          </span>
        )),
      )}
    </div>
  );
}
