import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";

const nodes = [
  { node_id: 278, rank: 1, betweenness: .331, is_critical: true, is_articulation: true, x: 73.824, y: 15.5 },
  { node_id: 261, rank: 2, betweenness: .264, is_critical: true, is_articulation: false, x: 73.834, y: 15.49 },
];
const graph = {
  type: "FeatureCollection",
  features: [
    ...nodes.map((node) => ({ type: "Feature", geometry: { type: "Point", coordinates: [node.x, node.y] }, properties: { feature_type: "node", ...node } })),
    { type: "Feature", geometry: { type: "LineString", coordinates: [[73.824, 15.5], [73.834, 15.49]] }, properties: { feature_type: "edge", u: 278, v: 261, is_bridged: false } },
  ],
};
const summary = {
  aoi: "pune_shivajinagar_osm", label: "Shivajinagar, Pune", coordinate_system: "EPSG:4326",
  bounds: [73.82, 15.48, 73.84, 15.51], node_count: 364, edge_count: 535,
  critical_count: 2, baseline_efficiency: .001, graph_url: "/api/v1/aois/pune_shivajinagar_osm/graph",
  critical_nodes: nodes,
  resilience_curve: [
    { n_removed: 0, targeted_resilience_index: 1, random_resilience_index: 1 },
    { n_removed: 1, targeted_resilience_index: .8, random_resilience_index: .96 },
  ],
  evidence: {},
};

const GEO_JOB = "b".repeat(32);

async function mockApi(page: Page) {
  let statusCalls = 0;
  await page.route("https://tiles.openfreemap.org/styles/positron", (route) => route.fulfill({
    json: { version: 8, sources: {}, layers: [{ id: "background", type: "background", paint: { "background-color": "#dfe7e1" } }] },
  }));
  await page.route("**/api/v1/**", async (route) => {
    const { pathname } = new URL(route.request().url());
    if (pathname === "/api/v1/aois") return route.fulfill({ json: { aois: [
      { aoi: "pune_shivajinagar_osm", area: "pune_shivajinagar", label: "Shivajinagar, Pune", region: "IN-MH", source: "osm", model: null, seen_in_training: null, node_count: 364, edge_count: 535, critical_count: 2, worst_single_loss: .2 },
      { aoi: "delhi_cp_imagery", area: "delhi_cp", label: "Connaught Place, Delhi", region: "IN-DL", source: "imagery", model: { release: "a4-roadseg-v4", checkpoint: "road_v4.pt", sha256: "x" }, seen_in_training: false, node_count: 414, edge_count: 500, critical_count: 41, worst_single_loss: .138 },
    ] } });
    if (pathname === "/api/v1/aois/pune_shivajinagar_osm") return route.fulfill({ json: summary });
    if (pathname === "/api/v1/aois/pune_shivajinagar_osm/graph") return route.fulfill({ json: graph });
    if (pathname === "/api/v1/simulations") return route.fulfill({ json: {
      aoi: "pune_shivajinagar_osm", removed_node_ids: [278], resilience_index: .8, efficiency_loss: .2,
      largest_cc_fraction: .76, active_largest_cc_fraction: .76,
      representative_route: { origin: 10, destination: 11, baseline_length_m: 100, rerouted_length_m: 145, travel_time_delta_pct: 45, disconnected: false },
    } });
    if (pathname === "/api/v1/analyses" && route.request().method() === "POST") return route.fulfill({ status: 202, json: {
      id: "a".repeat(32), job_id: "a".repeat(32), status: "queued", position: 0,
      status_url: `/api/v1/analyses/${"a".repeat(32)}`, result_url: `/api/v1/analyses/${"a".repeat(32)}/result`,
    } });
    if (pathname === `/api/v1/analyses/${"a".repeat(32)}`) {
      statusCalls += 1;
      return route.fulfill({ json: { id: "a".repeat(32), job_id: "a".repeat(32), status: statusCalls > 0 ? "done" : "running", position: 0, result_url: `/api/v1/analyses/${"a".repeat(32)}/result` } });
    }
    if (pathname.endsWith("/result")) return route.fulfill({ json: {
      id: "a".repeat(32), status: "done", n_nodes: 42, n_edges: 57, resolution_m: .5,
      resilience_index: .812, top_node: 7, summary: { critical_junctions: 4, articulation_points: 2 },
      criticality: [{ node_id: 7, rank: 1, betweenness: .4, is_critical: true, is_articulation: true, x: 0, y: 0 }], graph_url: `/api/v1/analyses/${"a".repeat(32)}/graph`,
      exports: { json: `/api/v1/analyses/${"a".repeat(32)}/result`, geojson: `/api/v1/analyses/${"a".repeat(32)}/graph` },
    } });
    if (pathname === `/api/v1/analyses/${"a".repeat(32)}/simulations`) return route.fulfill({ json: {
      removed_node_ids: [7], resilience_index: .66, efficiency_loss: .34, largest_cc_fraction: .7, active_largest_cc_fraction: .7,
    } });
    if (pathname === `/api/v1/analyses/${GEO_JOB}/atlas`) return route.fulfill({ json: {
      ...summary, aoi: `analysis-${GEO_JOB}`, label: "Your uploaded GeoTIFF", source: "imagery", region: null,
      model: { release: "a4-roadseg-v4", checkpoint: null, sha256: "x" }, note: "Deleted 24 hours after upload.",
      resilience_curve: [], graph_url: "/api/v1/aois/pune_shivajinagar_osm/graph",
    } });
    if (pathname === `/api/v1/analyses/${GEO_JOB}/simulations`) return route.fulfill({ json: {
      removed_node_ids: [278], resilience_index: .7, efficiency_loss: .3, largest_cc_fraction: .7, active_largest_cc_fraction: .7,
    } });
    if (pathname.endsWith("/graph")) return route.fulfill({ json: { type: "FeatureCollection", features: [] } });
    return route.abort();
  });
}

test.beforeEach(async ({ page }) => {
  await mockApi(page);
  await page.goto("/?city=pune_shivajinagar_osm");
  await expect(page.getByRole("heading", { name: "Shivajinagar, Pune" })).toBeVisible();
});

test("the landing page lists cities by source and opens one", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Which junction would break the city?" })).toBeVisible();
  await expect(page.getByText("Extracted from imagery · a4-roadseg-v4")).toBeVisible();
  await expect(page.getByText("Area unseen by the model")).toBeVisible();
  await page.getByRole("link", { name: /OpenStreetMap roads/ }).click();
  await expect(page).toHaveURL(/city=pune_shivajinagar_osm/);
  await expect(page.getByRole("heading", { name: "Shivajinagar, Pune" })).toBeVisible();
});

test("keyboard modes, failure simulation, export and accessibility", async ({ page }) => {
  const explore = page.getByRole("tab", { name: /Explore/ });
  await explore.focus();
  await page.keyboard.press("ArrowRight");
  await expect(page.getByRole("tab", { name: /Stress/ })).toHaveAttribute("aria-selected", "true");
  await page.getByRole("button", { name: "Add selected failure" }).click();
  await page.getByRole("button", { name: "Run stress test" }).click();
  await expect(page.getByText("20.0% efficiency lost")).toBeVisible();

  await page.getByText("Export", { exact: true }).click();
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: /GeoJSON/ }).click();
  expect((await download).suggestedFilename()).toContain("scenario.geojson");

  const violations = await new AxeBuilder({ page }).analyze();
  expect(violations.violations.filter((item) => ["serious", "critical"].includes(item.impact ?? ""))).toEqual([]);
});

test("upload dialog supports Escape and completes the queued workflow", async ({ page }) => {
  await page.getByRole("button", { name: /Analyze imagery/ }).click();
  await expect(page.getByRole("dialog")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("dialog")).toBeHidden();

  await page.getByRole("button", { name: /Analyze imagery/ }).click();
  await page.getByLabel(/Choose a satellite image/).setInputFiles({
    name: "roads.png", mimeType: "image/png",
    buffer: Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=", "base64"),
  });
  await page.getByLabel(/I confirm I may process/).check();
  await page.getByRole("button", { name: "Extract road network" }).click();
  await expect(page.getByText("Worst single failure · RI")).toBeVisible({ timeout: 10_000 });
  await expect(page.getByText("0.812")).toBeVisible();

  await page.getByRole("button", { name: "J-7" }).click();
  await expect(page.getByText(/Failing J-7 costs 34.0% of network efficiency/)).toBeVisible();
});

test("reflows without horizontal overflow at target widths", async ({ page }) => {
  for (const width of [375, 768, 1024, 1440]) {
    await page.setViewportSize({ width, height: width === 375 ? 812 : 900 });
    await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  }
});

test("map canvas fills its frame", async ({ page }) => {
  const frame = await page.locator(".map-frame").boundingBox();
  const map = await page.locator(".network-map").boundingBox();

  expect(frame).not.toBeNull();
  expect(map).not.toBeNull();
  expect(frame!.height).toBeGreaterThan(0);
  expect(map!.height).toBeCloseTo(frame!.height, 1);
  await expect(page.getByText("Drawing the road network")).toBeHidden();
  await expect(page.getByText("This browser cannot draw the map")).toHaveCount(0);
});

test("a shared scenario URL shows its metrics without pressing Run", async ({ page }) => {
  await page.goto("/?city=pune_shivajinagar_osm&mode=stress&junction=278&failed=278");
  await expect(page.getByText("20.0% efficiency lost")).toBeVisible();
});

test("the network still draws when the basemap style fails", async ({ page }) => {
  await page.route("https://tiles.openfreemap.org/styles/positron", (route) => route.fulfill({ status: 503, body: "" }));
  await page.reload();
  await expect(page.getByText("Basemap tiles are unavailable")).toBeVisible();
  await expect(page.getByText("Drawing the road network")).toBeHidden();
  await expect(page.getByText("This browser cannot draw the map")).toHaveCount(0);
});

test("on a phone the scenario controls come before the map", async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 812 });
  await page.goto("/?city=pune_shivajinagar_osm&mode=stress");
  const run = await page.getByRole("button", { name: "Run stress test" }).boundingBox();
  const map = await page.locator(".map-stage").boundingBox();
  expect(run!.y + run!.height).toBeLessThan(map!.y);
  await expect(page.getByRole("link", { name: "Method" })).toBeVisible();
  await expect(page.getByRole("button", { name: /Analyze imagery/ })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
});

test("a georeferenced upload opens in the studio and can be stress-tested", async ({ page }) => {
  await page.goto(`/?analysis=${GEO_JOB}&mode=stress&junction=278`);
  await expect(page.getByRole("heading", { name: "Your uploaded GeoTIFF" })).toBeVisible();
  await expect(page.getByText("Uploaded networks have no precomputed failure curve")).toBeVisible();
  await page.getByRole("button", { name: "Add selected failure" }).click();
  await page.getByRole("button", { name: "Run stress test" }).click();
  await expect(page.getByText("30.0% efficiency lost")).toBeVisible();
  expect(new URL(page.url()).searchParams.get("analysis")).toBe(GEO_JOB);
});
