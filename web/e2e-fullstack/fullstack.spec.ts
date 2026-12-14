// Journeys against the real FastAPI app serving the real static export (#182):
// no API mocks, the real CSP and cache headers, a committed OSM atlas. Any CSP
// violation fails the test. With LIVE_BASE_URL set, the same journeys run as a
// post-deploy smoke test against that site.
import { expect, test, type Page } from "@playwright/test";

const CITY = "delhi_cp_osm";

async function watchCsp(page: Page) {
  await page.addInitScript(() => {
    (window as unknown as { cspViolations: string[] }).cspViolations = [];
    document.addEventListener("securitypolicyviolation", (event) => {
      (window as unknown as { cspViolations: string[] }).cspViolations.push(
        `${event.violatedDirective} ${event.blockedURI}`,
      );
    });
  });
}

async function cspViolations(page: Page): Promise<string[]> {
  return page.evaluate(() => (window as unknown as { cspViolations: string[] }).cspViolations);
}

test.beforeEach(async ({ page }) => {
  await watchCsp(page);
  if (!process.env.LIVE_BASE_URL) {
    // Keep CI independent of the third-party basemap; the map has a fallback style.
    await page.route("https://tiles.openfreemap.org/**", (route) => route.fulfill({ status: 503, body: "" }));
  }
});

test.afterEach(async ({ page }) => {
  expect(await cspViolations(page)).toEqual([]);
});

test("the served site sends a strict CSP and versioned graph caching", async ({ page, request }) => {
  const response = await page.goto("/");
  const csp = response!.headers()["content-security-policy"];
  expect(csp).toMatch(/script-src 'self'( 'sha256-[^']+')+;/);
  expect(csp).not.toMatch(/script-src[^;]*'unsafe-inline'/);
  const summary = await (await request.get(`/api/v1/aois/${CITY}`)).json();
  expect(summary.graph_url).toMatch(/\?v=[0-9a-f]{16}$/);
  const graph = await request.get(summary.graph_url);
  expect(graph.headers()["cache-control"]).toContain("immutable");
});

test("picker to studio to a stress test and an export, with no mocks", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Which junction would break the city?" })).toBeVisible();
  await page.locator(`a[href="/?city=${CITY}"]`).click();
  await expect(page.getByRole("heading", { name: "Connaught Place, Delhi" })).toBeVisible();
  await expect(page.getByText("Drawing the road network")).toBeHidden({ timeout: 20_000 });

  await page.getByRole("tab", { name: /Stress/ }).click();
  await page.getByRole("button", { name: "Add selected failure" }).click();
  await page.getByRole("button", { name: "Run stress test" }).click();
  await expect(page.getByText(/% efficiency lost/)).toBeVisible({ timeout: 20_000 });

  await page.getByText("Export", { exact: true }).click();
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: /GeoJSON/ }).click();
  expect((await download).suggestedFilename()).toContain("scenario.geojson");
});

test("a shared scenario URL reproduces the worst single failure", async ({ page }) => {
  await page.goto(`/?city=${CITY}&mode=stress&junction=207&failed=207`);
  // J-207 is Delhi CP's true worst single failure (#163): about 10.7% lost.
  await expect(page.getByText(/10\.\d% efficiency lost/)).toBeVisible({ timeout: 20_000 });
  // The route that crossed J-207 is drawn on the map (#194).
  await expect(page.getByLabel("Map legend").getByText("Original route")).toBeVisible();
});

test("an area failure fails every junction in the radius and survives a reload", async ({ page }) => {
  await page.goto(`/?city=${CITY}&mode=stress&junction=207`);
  const area = page.getByRole("group", { name: "Area failure" });
  await area.getByLabel(/Radius around J-207/).selectOption("200");
  const fail = area.getByRole("button", { name: /^Fail all \d+ within 200 m$/ });
  const count = Number((await fail.textContent())?.match(/\d+/)?.[0]);
  expect(count).toBeGreaterThan(1);
  await fail.click();
  await expect(page.getByLabel("Failed junctions").getByRole("button", { name: /^J-\d+/ })).toHaveCount(count);
  await page.getByRole("button", { name: "Run stress test" }).click();
  await expect(page.getByText(/% efficiency lost/)).toBeVisible({ timeout: 20_000 });

  await expect.poll(() => new URL(page.url()).searchParams.get("failed")?.split(",").length).toBe(count);
  await page.reload();
  await expect(page.getByText(/% efficiency lost/)).toBeVisible({ timeout: 20_000 });
});

test("drawing an area on the map fails the junctions inside it", async ({ page }) => {
  await page.goto(`/?city=${CITY}&mode=stress`);
  await expect(page.getByText("Drawing the road network")).toBeHidden({ timeout: 20_000 });
  await page.getByRole("button", { name: "Draw an area on the map" }).click();
  await expect(page.getByText("Click the map to place corners (0 of at least 3).")).toBeVisible();
  // The drawing prompt grows the side rail, so let the page and map settle before
  // clicking, as a person would.
  await page.waitForTimeout(500);
  const box = (await page.locator(".network-map").boundingBox())!;
  const cx = box.x + box.width / 2;
  const cy = box.y + box.height / 2;
  // Wide enough to reach past the junction-free park at the centre of Connaught Place,
  // and below the metric strip that overlays the top of the map.
  for (const [dx, dy] of [[-110, -80], [110, -80], [110, 110], [-110, 110]]) {
    await page.mouse.click(cx + dx, cy + dy);
  }
  const fail = page.getByRole("button", { name: /^Fail all \d+ inside$/ });
  await expect(fail).toBeEnabled();
  const count = Number((await fail.textContent())?.match(/\d+/)?.[0]);
  expect(count).toBeGreaterThan(0);
  await fail.click();
  await expect(page.getByLabel("Failed junctions").getByRole("button", { name: /^J-\d+/ })).toHaveCount(count);
  await expect(page.getByRole("button", { name: "Draw an area on the map" })).toBeVisible();
});
