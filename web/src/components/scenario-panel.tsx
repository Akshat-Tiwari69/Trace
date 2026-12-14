import { useState } from "react";

import type { SimulationResult } from "@/lib/api";
import { MAX_FAILED_JUNCTIONS, formatMetric, junctionsWithin } from "@/lib/model";
import type { CriticalNode, WorkspaceMode } from "@/lib/types";

type Props = {
  mode: WorkspaceMode;
  selected: CriticalNode | null;
  criticalNodes: CriticalNode[];
  removed: number[];
  busy: boolean;
  simulation: SimulationResult | null;
  stale: boolean;
  onToggleRemoved: (nodeId: number) => void;
  onRun: () => void;
  onReset: () => void;
  onAddArea?: (nodeIds: number[]) => void;
  /** Polygon drawing on the map (#176); omitted where the map can't draw. */
  drawing?: { active: boolean; corners: number; inside: number[]; onStart: () => void; onFinish: () => void; onCancel: () => void };
};

const AREA_RADII_M = [100, 200, 300, 500];

export function ScenarioPanel({ mode, selected, criticalNodes, removed, busy, simulation, stale, onToggleRemoved, onRun, onReset, onAddArea, drawing }: Props) {
  const [radiusM, setRadiusM] = useState(200);
  if (mode === "explore") {
    return (
      <section className="context-card">
        <span className="eyebrow">Field note</span>
        <h2>{selected ? `Junction J-${selected.node_id}` : "Select a junction"}</h2>
        <p>
          {selected
            ? `Ranked ${selected.rank} of the network by routing criticality. Inspect it on the map or move to Stress to test its loss.`
            : "Choose any marked junction to inspect the role it plays in the city network."}
        </p>
      </section>
    );
  }

  if (mode === "recover") {
    const rank = new Map(criticalNodes.map((node) => [node.node_id, node.rank]));
    const recoveryOrder = [...removed].sort((a, b) => (rank.get(a) ?? Number.MAX_SAFE_INTEGER) - (rank.get(b) ?? Number.MAX_SAFE_INTEGER));
    return (
      <section className="context-card">
        <span className="eyebrow">Recovery queue</span>
        <h2>{removed.length ? `${removed.length} junction${removed.length === 1 ? "" : "s"} offline` : "Network restored"}</h2>
        {removed.length ? (
          <ol className="recovery-list">
            {recoveryOrder.map((nodeId, index) => (
              <li key={nodeId}>
                <span>Priority {index + 1}</span><strong>J-{nodeId}</strong>
                <button type="button" aria-label={`Restore J-${nodeId}`} onClick={() => onToggleRemoved(nodeId)}>Restore</button>
              </li>
            ))}
          </ol>
        ) : <p>No failed junctions remain in this scenario.</p>}
      </section>
    );
  }

  return (
    <section className="context-card">
      <span className="eyebrow">Scenario builder</span>
      <h2>{mode === "compare" ? "Baseline / disruption" : "Junction failure"}</h2>
      <p>
        {!selected
          ? "Select a map junction or ranking row first."
          : removed.includes(selected.node_id)
            ? `J-${selected.node_id} is in the failure set.`
            : `J-${selected.node_id} is ready to add to the failure set.`}
      </p>
      <div className="scenario-actions">
        <button
          type="button"
          className="button-secondary"
          disabled={!selected}
          onClick={() => selected && onToggleRemoved(selected.node_id)}
        >
          {selected && removed.includes(selected.node_id) ? "Remove from failure" : "Add selected failure"}
        </button>
        <button type="button" className="button-primary" disabled={!removed.length || busy} onClick={onRun}>
          {busy ? "Running…" : "Run stress test"}
        </button>
      </div>
      {selected && onAddArea ? (
        <AreaFailure
          center={selected}
          nodes={criticalNodes}
          removed={removed}
          radiusM={radiusM}
          onRadius={setRadiusM}
          onAdd={onAddArea}
        />
      ) : null}
      {drawing ? <AreaDrawing {...drawing} removed={removed} /> : null}
      {removed.length > 0 && (
        <div className="failure-chips" aria-label="Failed junctions">
          {removed.map((nodeId) => (
            <button key={nodeId} type="button" onClick={() => onToggleRemoved(nodeId)}>
              J-{nodeId}<span aria-hidden="true"> ×</span><span className="sr-only"> remove</span>
            </button>
          ))}
          <button type="button" className="clear-chip" onClick={onReset}>Clear all</button>
        </div>
      )}
      {simulation && removed.length > 0 ? (
        <div className="scenario-result" role="status" data-stale={stale || undefined}>
          {stale ? <p>The failure set changed. Run the stress test to update these numbers.</p> : null}
          <dl>
            <div><dt>Efficiency lost</dt><dd>{formatMetric(simulation.efficiency_loss * 100, { digits: 1, suffix: "%" })}</dd></div>
            <div><dt>Resilience index</dt><dd>{formatMetric(simulation.resilience_index, { digits: 3 })}</dd></div>
            <div><dt>Active component</dt><dd>{formatMetric(simulation.active_largest_cc_fraction ?? simulation.largest_cc_fraction, { digits: 3 })}</dd></div>
          </dl>
          <a href="#resilience-timeline">Compare with the progressive-stress curve</a>
        </div>
      ) : null}
    </section>
  );
}

type AreaProps = {
  center: CriticalNode;
  nodes: CriticalNode[];
  removed: number[];
  radiusM: number;
  onRadius: (radiusM: number) => void;
  onAdd: (nodeIds: number[]) => void;
};

// Area failure (#176): fail every junction within a radius of the selected one,
// e.g. a flooded or closed district. Keyboard-operable; no drawing needed.
function AreaFailure({ center, nodes, removed, radiusM, onRadius, onAdd }: AreaProps) {
  const inside = junctionsWithin(nodes, center, radiusM);
  const total = new Set([...removed, ...inside]).size;
  const tooMany = total > MAX_FAILED_JUNCTIONS;
  return (
    <fieldset className="area-failure">
      <legend>Area failure</legend>
      <label>
        Radius around J-{center.node_id}
        <select value={radiusM} onChange={(event) => onRadius(Number(event.target.value))}>
          {AREA_RADII_M.map((value) => <option key={value} value={value}>{value} m</option>)}
        </select>
      </label>
      <p>
        {tooMany
          ? `${inside.length} junctions are inside; with the current set that is ${total}, over the limit of ${MAX_FAILED_JUNCTIONS}. Pick a smaller radius.`
          : `${inside.length} junction${inside.length === 1 ? "" : "s"} inside.`}
      </p>
      <button type="button" className="button-secondary" disabled={tooMany} onClick={() => onAdd(inside)}>
        Fail all {inside.length} within {radiusM} m
      </button>
    </fieldset>
  );
}

type DrawingProps = NonNullable<Props["drawing"]> & { removed: number[] };

// Freehand area failure (#176): click corners on the map, then fail every junction inside.
function AreaDrawing({ active, corners, inside, removed, onStart, onFinish, onCancel }: DrawingProps) {
  const total = new Set([...removed, ...inside]).size;
  const tooMany = total > MAX_FAILED_JUNCTIONS;
  if (!active) {
    return (
      <button type="button" className="button-secondary area-draw" onClick={onStart}>
        Draw an area on the map
      </button>
    );
  }
  return (
    <div className="area-draw-panel" role="status">
      <p>
        {corners < 3
          ? `Click the map to place corners (${corners} of at least 3).`
          : tooMany
            ? `${inside.length} junctions inside; with the current set that is ${total}, over the limit of ${MAX_FAILED_JUNCTIONS}.`
            : `${inside.length} junction${inside.length === 1 ? "" : "s"} inside. Keep clicking to refine.`}
      </p>
      <div className="scenario-actions">
        <button type="button" className="button-secondary" disabled={corners < 3 || tooMany || !inside.length} onClick={onFinish}>
          Fail all {inside.length} inside
        </button>
        <button type="button" className="button-secondary" onClick={onCancel}>Cancel drawing</button>
      </div>
    </div>
  );
}
