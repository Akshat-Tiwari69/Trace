import type { CriticalNode, ResiliencePoint } from "@/lib/types";

const API_BASE = (process.env.NEXT_PUBLIC_API_BASE ?? "").replace(/\/$/, "");
const AOI_PATTERN = /^[a-z0-9][a-z0-9_-]{0,63}$/;

export class ApiError extends Error {
  constructor(
    message: string,
    public readonly status: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

// Where an atlas's road network came from (build_city_atlas records).
export type AtlasProvenance = {
  area?: string;
  region?: string | null;
  source?: "osm" | "imagery";
  model?: { release: string; checkpoint: string; sha256: string } | null;
  seen_in_training?: boolean | null;
  note?: string | null;
  osm_snapshot?: string | null;
};

export type AtlasListing = AtlasProvenance & {
  aoi: string;
  label: string;
  node_count: number;
  edge_count: number;
  critical_count: number;
  /** True worst single-junction failure (every junction checked). */
  worst_single_loss: number;
  worst_single_node?: number | null;
  /** Loss from failing the top-ranked (highest-betweenness) junction. */
  top_ranked_loss?: number | null;
};

export type AoiSummary = AtlasProvenance & {
  aoi: string;
  label: string;
  coordinate_system: string;
  bounds: [number, number, number, number];
  node_count: number;
  edge_count: number;
  critical_count: number;
  baseline_efficiency: number;
  graph_url: string;
  critical_nodes: CriticalNode[];
  resilience_curve: ResiliencePoint[];
  evidence: Record<string, unknown>;
  [key: string]: unknown;
};

export type SimulationResult = {
  aoi: string;
  removed_node_ids: number[];
  resilience_index: number;
  efficiency_loss: number;
  largest_cc_fraction: number;
  active_largest_cc_fraction?: number;
  efficiency_method?: "exact" | "sampled";
  efficiency_sample_size?: number | null;
  efficiency_seed?: number | null;
  representative_route?: {
    origin: number;
    destination: number;
    baseline_length_m: number;
    rerouted_length_m: number | null;
    travel_time_delta_pct: number | null;
    disconnected: boolean;
    disconnected_pairs?: number;
    baseline_path?: number[];
    rerouted_path?: number[] | null;
    [key: string]: unknown;
  } | null;
  route?: unknown;
  [key: string]: unknown;
};

export type AnalysisStatus = "queued" | "running" | "done" | "failed";

export type AnalysisJob = {
  id: string;
  job_id: string;
  status: AnalysisStatus;
  position: number;
  status_url?: string;
  result_url?: string;
  created_utc?: string;
  started_utc?: string | null;
  finished_utc?: string | null;
  error?: string | null;
  error_code?: "no_roads_found" | "image_too_large" | "analysis_timeout" | "internal_error" | null;
};

export type VersionInfo = {
  commit: string | null;
  tag: string | null;
  model: { release: string | null; sha256: string | null; threshold: number | null };
  atlas_count: number;
};

export type AnalysisResult = {
  id: string;
  status: "done";
  n_nodes: number;
  n_edges: number;
  resolution_m: number;
  resilience_index: number;
  top_node: number | null;
  summary: {
    critical_junctions?: number;
    articulation_points?: number;
    worst_junction?: number | null;
    worst_junctions_checked?: number;
    [key: string]: unknown;
  };
  criticality: CriticalNode[];
  graph_url: string;
  /** True for GeoTIFF uploads, which can open in the studio (#177). */
  georeferenced?: boolean;
  studio_url?: string | null;
  exports: { json: string; geojson: string };
};

export type GeoJsonGeometry = {
  type: string;
  coordinates: unknown;
};

export type GeoJsonFeature = {
  type: "Feature";
  geometry: GeoJsonGeometry;
  properties: Record<string, unknown>;
};

export type GeoJsonCollection = {
  type: "FeatureCollection";
  features: GeoJsonFeature[];
  [key: string]: unknown;
};

function checkedAoi(aoi: string): string {
  if (!AOI_PATTERN.test(aoi)) throw new ApiError("Invalid area identifier", 400);
  return aoi;
}

async function fetchJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: { accept: "application/json", ...init?.headers },
    signal: init?.signal ?? AbortSignal.timeout(10_000),
  });
  if (!response.ok) {
    const body = await response.json().catch(() => null) as { detail?: string } | null;
    throw new ApiError(body?.detail ?? "The request could not be completed", response.status);
  }
  return response.json() as Promise<T>;
}

function checkedAnalysisUrl(path: string): string {
  if (!path.startsWith("/api/v1/analyses/")) {
    throw new ApiError("Invalid analysis URL", 400);
  }
  return path;
}

export function fetchVersion(): Promise<VersionInfo> {
  return fetchJson("/api/v1/version");
}

export function releaseLabel(version: VersionInfo): string | null {
  const release = version.tag ?? (version.commit ? version.commit.slice(0, 7) : null);
  if (!release) return null;
  const model = version.model?.release ? ` · model ${version.model.release}` : "";
  return `Release ${release}${model}`;
}

export function fetchAtlases(): Promise<{ aois: AtlasListing[] }> {
  return fetchJson("/api/v1/aois");
}

export function fetchAoi(aoi: string): Promise<AoiSummary> {
  return fetchJson(`/api/v1/aois/${checkedAoi(aoi)}`);
}

export function fetchGraph(url: string): Promise<GeoJsonCollection> {
  if (!url.startsWith("/api/v1/aois/") && !url.startsWith("/api/v1/analyses/")) {
    throw new ApiError("Invalid graph URL", 400);
  }
  return fetchJson(url);
}

export function runSimulation(aoi: string, removedNodeIds: readonly number[]): Promise<SimulationResult> {
  const removed_node_ids = [...new Set(removedNodeIds.filter(Number.isInteger))].sort((a, b) => a - b);
  return fetchJson("/api/v1/simulations", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ aoi: checkedAoi(aoi), removed_node_ids }),
  });
}

export function runAnalysisSimulation(jobId: string, removedNodeIds: readonly number[]): Promise<SimulationResult> {
  return fetchJson(checkedAnalysisUrl(`/api/v1/analyses/${encodeURIComponent(jobId)}/simulations`), {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ removed_node_ids: [...new Set(removedNodeIds)].sort((a, b) => a - b) }),
  });
}

// The server answers only after the Modal GPU call: up to 3 attempts of 120 s
// plus 4.5 s backoff (src/app/modal_client.py), and cold starts alone routinely
// exceed the 10 s default used for other requests.
export const UPLOAD_TIMEOUT_MS = 390_000;

export function submitAnalysis(
  image: File,
  resolutionM: number,
  signal?: AbortSignal,
): Promise<AnalysisJob> {
  const body = new FormData();
  body.set("image", image);
  body.set("resolution_m", String(resolutionM));
  body.set("confirm_external_processing", "true");
  return fetchJson("/api/v1/analyses", {
    method: "POST",
    body,
    signal: signal ?? AbortSignal.timeout(UPLOAD_TIMEOUT_MS),
  });
}

export function fetchAnalysis(path: string, signal?: AbortSignal): Promise<AnalysisJob> {
  return fetchJson(checkedAnalysisUrl(path), { cache: "no-store", signal });
}

// A GeoTIFF upload in the atlas shape, so the studio can open it (#177).
export function fetchAnalysisAtlas(jobId: string): Promise<AoiSummary> {
  if (!/^[0-9a-f]{32}$/.test(jobId)) throw new ApiError("Invalid analysis identifier", 400);
  return fetchJson(`/api/v1/analyses/${jobId}/atlas`);
}

export function fetchAnalysisResult(path: string, signal?: AbortSignal): Promise<AnalysisResult> {
  return fetchJson(checkedAnalysisUrl(path), { cache: "no-store", signal });
}
