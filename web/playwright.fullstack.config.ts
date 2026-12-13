import { defineConfig, devices } from "@playwright/test";

// Full-stack journeys (#182): FastAPI serves the built static export (run
// `npm run build` first) and the real API on a committed OSM atlas. Set
// LIVE_BASE_URL=https://trace.tiwaribabu.in to smoke-test a deployment instead.
const live = process.env.LIVE_BASE_URL;
const python = process.env.PYTHON ?? "python";

export default defineConfig({
  testDir: "./e2e-fullstack",
  forbidOnly: Boolean(process.env.CI),
  retries: process.env.CI ? 1 : 0,
  workers: 1,
  reporter: [["line"]],
  outputDir: "test-results-fullstack",
  use: {
    baseURL: live ?? "http://127.0.0.1:8010",
    trace: "off",
    screenshot: "only-on-failure",
  },
  projects: [{ name: "fullstack-chromium", use: { ...devices["Desktop Chrome"] } }],
  webServer: live ? undefined : {
    command: `${python} -m uvicorn src.app.api:app --host 127.0.0.1 --port 8010`,
    cwd: "..",
    url: "http://127.0.0.1:8010/healthz",
    env: { TRACE_WEB_OUT: "web/out" },
    reuseExistingServer: !process.env.CI,
    timeout: 120_000,
  },
});
