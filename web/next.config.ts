import { readFileSync } from "node:fs";

import type { NextConfig } from "next";

// network-map.tsx loads maplibre-gl at runtime from public/maplibre/<version>/
// (copied by scripts/copy-maplibre-worker.mjs), so the map and its worker share
// one cached copy of maplibre's shared module instead of bundling a second one.
const { version: maplibreVersion } = JSON.parse(
  readFileSync(new URL("./node_modules/maplibre-gl/package.json", import.meta.url), "utf8"),
) as { version: string };

const nextConfig: NextConfig = {
  env: { NEXT_PUBLIC_MAPLIBRE_VERSION: maplibreVersion },
  output: "export",
  trailingSlash: true,
  poweredByHeader: false,
  reactStrictMode: true,
  images: { unoptimized: true },
};

export default nextConfig;
