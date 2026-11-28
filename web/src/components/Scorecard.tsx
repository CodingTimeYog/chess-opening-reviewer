import type { Color, MoveRecord } from "../api/types";
import { agentTierCounts, CLASSES, sideSummary } from "../lib/game";
import { agentName, CLASS_LABEL } from "../lib/labels";

const HEAD = { good: "Good", inaccuracy: "?!", mistake: "?", blunder: "??" } as const;

interface Props {
  moves: MoveRecord[];
  userColor: Color;
  agent: string;
}

/** Running engine verdicts for both sides, and where the agent's moves came from. */
export default function Scorecard({ moves, userColor, agent }: Props) {
  const agentColor: Color = userColor === "white" ? "black" : "white";
  const sides = [
    { label: "You", s: sideSummary(moves, userColor) },
    { label: agentName(agent), s: sideSummary(moves, agentColor) },
  ];
  const tiers = agentTierCounts(moves);
  const tierParts = [
    tiers.book && `${tiers.book} from the book`,
    tiers.repertoire && `${tiers.repertoire} from prep`,
    tiers.policy && `${tiers.policy} from the network`,
  ].filter(Boolean);

  return (
    <section className="score" aria-label="Scorecard">
      <table>
        <thead>
          <tr>
            <th scope="col" />
            <th scope="col">Avg loss</th>
            {CLASSES.map((c) => (
              <th scope="col" key={c} title={CLASS_LABEL[c]} className={`col--${c}`}>
                <abbr title={CLASS_LABEL[c]}>{HEAD[c]}</abbr>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {sides.map(({ label, s }) => (
            <tr key={label}>
              <th scope="row">{label}</th>
              <td>{s.meanCpLoss == null ? "–" : `${s.meanCpLoss} cp`}</td>
              {CLASSES.map((c) => (
                <td key={c}>{s.checked ? s.counts[c] : "–"}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      {tierParts.length > 0 && (
        <p className="muted">Agent moves: {tierParts.join(", ")}.</p>
      )}
    </section>
  );
}
