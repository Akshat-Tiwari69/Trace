// Hash every inline <script> in the static export so the API's CSP can allow
// exactly those scripts instead of 'unsafe-inline' (#184). Writes
// out/csp-hashes.json, which src/app/api.py reads at startup.
import { createHash } from "node:crypto";
import { readFileSync, readdirSync, statSync, writeFileSync } from "node:fs";
import { extname, join, resolve } from "node:path";

const OUT = resolve("out");

function files(dir) {
  return readdirSync(dir).flatMap((name) => {
    const path = join(dir, name);
    return statSync(path).isDirectory() ? files(path) : [path];
  });
}

const hashes = new Set();
for (const path of files(OUT).filter((file) => extname(file) === ".html")) {
  const html = readFileSync(path, "utf8");
  // An inline script has no src attribute; its body is hashed byte for byte.
  for (const match of html.matchAll(/<script(?![^>]*\bsrc=)[^>]*>([\s\S]*?)<\/script>/gi)) {
    if (!match[1]) continue;
    hashes.add(`'sha256-${createHash("sha256").update(match[1], "utf8").digest("base64")}'`);
  }
}
const sorted = [...hashes].sort();
writeFileSync(join(OUT, "csp-hashes.json"), `${JSON.stringify({ "script-src": sorted }, null, 2)}\n`);
console.log(`Hashed ${sorted.length} inline scripts into out/csp-hashes.json.`);
