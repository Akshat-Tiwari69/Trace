import type { AtlasProvenance } from "@/lib/api";

export type MetricFormat = {
  digits?: number;
  prefix?: string;
  suffix?: string;
};

export function clampResilience(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.min(1, Math.max(0, value));
}

export function scenarioKey(nodeIds: readonly number[]): string {
  const ids = [...new Set(nodeIds.filter(Number.isInteger))].sort((a, b) => a - b);
  return ids.length ? ids.join(".") : "baseline";
}

// URL lists like `failed=86,278`. Only whole digit runs count: Number("") is 0,
// so a naive split would turn an empty value into junction 0.
export function parseNodeIds(value: string | null): number[] {
  const ids = (value ?? "").split(",").filter((part) => /^\d+$/.test(part)).map(Number).filter(Number.isSafeInteger);
  return [...new Set(ids)].sort((a, b) => a - b);
}

export function sourceLabel(atlas: AtlasProvenance): string {
  if (atlas.source === "imagery") return `Extracted from imagery · ${atlas.model?.release ?? "unknown model"}`;
  return "OpenStreetMap roads";
}

// Only imagery atlases have a model; OSM networks are not model output.
export function trainingLabel(atlas: AtlasProvenance): string | null {
  if (atlas.source !== "imagery" || atlas.seen_in_training == null) return null;
  return atlas.seen_in_training ? "Area inside the training corpus" : "Area unseen by the model";
}

const cityName = (label: string) => label.split(", ").at(-1) ?? label;

// Imagery first: it is the product's own extraction; OSM is the reference.
export function groupAtlases<T extends AtlasProvenance & { aoi: string; label: string }>(rows: readonly T[]): T[][] {
  const groups = new Map<string, T[]>();
  for (const row of rows) groups.set(row.area ?? row.aoi, [...(groups.get(row.area ?? row.aoi) ?? []), row]);
  return [...groups.values()]
    .map((group) => [...group].sort((a, b) => (a.source === "imagery" ? 0 : 1) - (b.source === "imagery" ? 0 : 1)))
    // Labels read "Neighbourhood, City": order by city.
    .sort((a, b) => cityName(a[0].label).localeCompare(cityName(b[0].label)));
}

export function formatCoordinates([west, south, east, north]: readonly number[]): string {
  const lat = (south + north) / 2;
  const lon = (west + east) / 2;
  return `${Math.abs(lat).toFixed(2)}° ${lat >= 0 ? "N" : "S"} / ${Math.abs(lon).toFixed(2)}° ${lon >= 0 ? "E" : "W"}`;
}

// ?city= opens that atlas; anything else lands on the picker.
export function initialAoi(search: string): string | null {
  const city = new URLSearchParams(search).get("city");
  return city && /^[a-z0-9][a-z0-9_-]{0,63}$/.test(city) ? city : null;
}

// ?analysis=<job id> opens a georeferenced upload in the studio (#177).
export function initialAnalysis(search: string): string | null {
  const id = new URLSearchParams(search).get("analysis");
  return id && /^[0-9a-f]{32}$/.test(id) ? id : null;
}

export function formatMetric(value: number | null | undefined, format: MetricFormat = {}): string {
  if (value == null || !Number.isFinite(value)) return "Not available";
  const { digits = 2, prefix = "", suffix = "" } = format;
  return `${prefix}${value.toFixed(digits)}${suffix}`;
}

type ScenarioFeature = {
  type: "Feature";
  geometry: { type: string; coordinates: unknown };
  properties: Record<string, unknown>;
};

type ScenarioCollection = {
  type: "FeatureCollection";
  features: ScenarioFeature[];
  scenario: {
    removed_node_ids: number[];
    resilience_index: number | null;
    efficiency_loss: number | null;
  };
  [key: string]: unknown;
};

export function scenarioGeoJson(
  graph: { type: "FeatureCollection"; features: ScenarioFeature[]; [key: string]: unknown },
  removedNodeIds: readonly number[],
  simulation?: { resilience_index: number; efficiency_loss: number } | null,
): ScenarioCollection {
  const removed = new Set(removedNodeIds);
  const features = graph.features.map((feature) => {
    const { properties } = feature;
    const failed = properties.feature_type === "node"
      ? removed.has(Number(properties.node_id))
      : properties.feature_type === "edge"
        ? removed.has(Number(properties.u)) || removed.has(Number(properties.v))
        : false;
    return { ...feature, properties: { ...properties, scenario_status: failed ? "failed" : "active" } };
  });
  return {
    ...graph,
    type: "FeatureCollection",
    features,
    scenario: {
      removed_node_ids: [...removed].sort((a, b) => a - b),
      resilience_index: simulation?.resilience_index ?? null,
      efficiency_loss: simulation?.efficiency_loss ?? null,
    },
  };
}

function csvCell(value: unknown): string {
  const text = String(value ?? "");
  return /[",\r\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
}

export function criticalityCsv(
  rows: ReadonlyArray<{
    rank: number;
    node_id: number;
    betweenness: number;
    is_critical: boolean;
    is_articulation: boolean;
  }>,
  removedNodeIds: readonly number[],
): string {
  const removed = new Set(removedNodeIds);
  const header = ["rank", "node_id", "betweenness", "is_critical", "is_articulation", "scenario_status"];
  const body = rows.map((row) => [
    row.rank,
    row.node_id,
    row.betweenness,
    row.is_critical,
    row.is_articulation,
    removed.has(row.node_id) ? "failed" : "active",
  ].map(csvCell).join(","));
  return [header.join(","), ...body].join("\r\n") + "\r\n";
}

// The API accepts at most this many failed junctions per scenario.
export const MAX_FAILED_JUNCTIONS = 50;

const EARTH_RADIUS_M = 6_371_008.8;

// Junctions within radiusM metres of the centre junction, centre included, for an
// area failure (#176). x/y are longitude/latitude; at neighbourhood scale the
// equirectangular approximation is well under a metre off.
export function junctionsWithin<T extends { node_id: number; x: number; y: number }>(
  nodes: readonly T[],
  center: T,
  radiusM: number,
): number[] {
  const toRad = Math.PI / 180;
  const cosLat = Math.cos(center.y * toRad);
  return nodes
    .filter((node) => {
      const dx = (node.x - center.x) * toRad * cosLat * EARTH_RADIUS_M;
      const dy = (node.y - center.y) * toRad * EARTH_RADIUS_M;
      return Math.hypot(dx, dy) <= radiusM;
    })
    .map((node) => node.node_id)
    .sort((a, b) => a - b);
}

type RouteGraph = { features: { geometry: { type: string; coordinates: unknown }; properties: Record<string, unknown> }[] };

// The representative route as map lines (#194): the original route and the detour,
// following each road's own geometry. Empty when the API reported no route.
export function routeGeoJson(
  graph: RouteGraph,
  route: { baseline_path?: unknown; rerouted_path?: unknown } | null | undefined,
): { type: "FeatureCollection"; features: { type: "Feature"; geometry: { type: "LineString"; coordinates: number[][] }; properties: { route: string } }[] } {
  const edges = new Map<string, { u: number; coordinates: number[][]; length: number }>();
  for (const feature of graph.features) {
    const { feature_type: type, u, v, length_m: length } = feature.properties;
    if (type !== "edge" || feature.geometry.type !== "LineString") continue;
    const key = [Number(u), Number(v)].sort((a, b) => a - b).join("-");
    const candidate = { u: Number(u), coordinates: feature.geometry.coordinates as number[][], length: Number(length ?? Infinity) };
    const current = edges.get(key);
    if (!current || candidate.length < current.length) edges.set(key, candidate); // routing uses the shortest parallel road
  }
  const line = (path: unknown): number[][] | null => {
    if (!Array.isArray(path) || path.length < 2) return null;
    const coordinates: number[][] = [];
    for (let index = 1; index < path.length; index += 1) {
      const [from, to] = [Number(path[index - 1]), Number(path[index])];
      const edge = edges.get([from, to].sort((a, b) => a - b).join("-"));
      if (!edge) return null;
      const segment = edge.u === from ? edge.coordinates : [...edge.coordinates].reverse();
      coordinates.push(...(coordinates.length ? segment.slice(1) : segment));
    }
    return coordinates;
  };
  const features = [];
  for (const [name, path] of [["baseline", route?.baseline_path], ["reroute", route?.rerouted_path]] as const) {
    const coordinates = line(path);
    if (coordinates) features.push({ type: "Feature" as const, geometry: { type: "LineString" as const, coordinates }, properties: { route: name } });
  }
  return { type: "FeatureCollection", features };
}

// Junctions inside a drawn area (#176): ray casting on lon/lat, which is exact
// enough at neighbourhood scale. ring is [lon, lat] corners, unclosed.
export function junctionsInPolygon<T extends { node_id: number; x: number; y: number }>(
  nodes: readonly T[],
  ring: readonly (readonly [number, number])[],
): number[] {
  if (ring.length < 3) return [];
  const inside = (x: number, y: number) => {
    let result = false;
    for (let i = 0, j = ring.length - 1; i < ring.length; j = i, i += 1) {
      const [xi, yi] = ring[i];
      const [xj, yj] = ring[j];
      if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) result = !result;
    }
    return result;
  };
  return nodes.filter((node) => inside(node.x, node.y)).map((node) => node.node_id).sort((a, b) => a - b);
}

export function areaGeoJson(ring: readonly (readonly [number, number])[]) {
  const closed = ring.length >= 3 ? [...ring, ring[0]] : [...ring];
  return {
    type: "FeatureCollection" as const,
    features: ring.length
      ? [
          { type: "Feature" as const, geometry: { type: "LineString" as const, coordinates: closed.map((point) => [...point]) }, properties: { area: "outline" } },
          ...ring.map((point) => ({ type: "Feature" as const, geometry: { type: "Point" as const, coordinates: [...point] }, properties: { area: "corner" } })),
          ...(ring.length >= 3 ? [{ type: "Feature" as const, geometry: { type: "Polygon" as const, coordinates: [closed.map((point) => [...point])] }, properties: { area: "fill" } }] : []),
        ]
      : [],
  };
}
