# TRACE — Route Resilience

**Find the road junctions a city can least afford to lose.**

TRACE converts satellite imagery into a routable road graph, flags inferred/healed links, ranks structural chokepoints and shows how junction or area failures change routing and global efficiency.

[Open the public dashboard](https://trace.tiwaribabu.in) · [Setup](SETUP.md) · [Evaluation](docs/Evaluation.md) · [Current work](docs/Tracker.md)

| City picker | Stress test |
|---|---|
| ![The city picker lists 13 areas with their worst single-junction loss](docs/images/picker.png) | ![Failing a junction in Delhi Connaught Place and the efficiency it costs](docs/images/stress.png) |

> **Status (2026-12-13):** the Next.js/React field atlas and thin FastAPI boundary are live on Oracle at `30bf745`, with segmentation model `a4-roadseg-v4` on Modal (rollback `a4-roadseg-v3.3`). The app opens on a city picker over 13 areas, each with an OpenStreetMap atlas and a v4 imagery atlas, and uploaded images can be stress-tested. What is left before the project is called complete is tracked in the [v2.0.0 milestone](https://github.com/Akshat-Tiwari69/Trace/milestone/1).

## What it does

```mermaid
flowchart LR
    A[Imagery] --> B["P1 · road evidence"]
    B --> C["P2 · MultiGraph + explicit healing"]
    C --> D["P3 · criticality + resilience"]
    D --> E["P4 · Next.js field atlas + FastAPI"]
```

- **P1:** pretrained PyTorch road segmentation with tiled/Hann inference, GeoTIFF/PAN reading, optional probability maps and provenance.
- **P2:** skeletonization, parallel-edge-preserving MultiGraph extraction, simplification and probability/geometry-aware gap healing.
- **P3:** betweenness, articulation points/bridges and global-efficiency failure analysis.
- **P4:** a responsive MapLibre field atlas with Explore/Stress/Compare/Recover modes, rerouting, exports, methodology, and queued imagery analysis.

The system is designed to recover useful continuity under occlusion and fragmentation, but it does not claim literal knowledge of every hidden road. Inferred links are marked and model evidence is reported with its limitations.

## Current evidence

### Mask-model development evidence

SpaceNet-5 Mumbai has been repeatedly consulted, so these are **development-benchmark**, not untouched-test, results. RGB→gray is a PAN proxy, not real Cartosat PAN.

| Checkpoint | Development-selected threshold | RGB IoU | Gray-proxy IoU | Legacy tile-mask APLS |
|---|---:|---:|---:|---:|
| **v4** `road_v4.pt` (deployed) | 0.55 | **0.5256** | **0.5152** | — |
| v3.3 `road_v3_3.pt` | 0.50 | 0.4699 | 0.4461 | — |
| v3.2 `road_pan.pt` | 0.52 | 0.4594 | 0.4177 | 0.4987 |
| v3/v3.1 weights | 0.50 | 0.4493 | 0.4046 | 0.4374 |
| v1 weights | 0.50 sweep result | 0.3993 | 0.3447 | 0.4198 |

v3.3 was scored with the current evaluation code, under which v3.2 measures 0.4564 RGB / 0.4158 gray; on the 127-chip common-unit APLS gate v3.3 scores 0.3375 vs v3.2's 0.2821 (+0.0555, 95% CI [+0.0371, +0.0755]). The released v1 deploy threshold is `0.44`; its row above is a development sweep at `0.50`, not the v1 release protocol. Exact fixed-threshold tables and source JSON are in [Evaluation.md](docs/Evaluation.md).

### Graph-first research evidence

On the strict common-unit chip/vector-GT gate (127/127 chips), A18-LoRA raw APLS was `0.1051` vs v3.2 `0.0121`; the paired delta was `+0.0930`, CI `[+0.0782,+0.1095]`. Normalized by each chip’s GT-self ceiling, A18-LoRA captured about **18%** of achievable routing—roughly twice the frozen A18 result, but still far below deploy quality.

Do not compare those absolute chip scores to the legacy tile-mask APLS column above; they use different units and ground truth.

### City atlases

The picker serves 13 neighbourhood-scale areas, one per corpus city. Each has a committed OpenStreetMap atlas in `data/atlas/` (graph, criticality ranking, failure curve and an `_atlas.json` record) that anyone can rebuild with `python -m src.pipeline.build_city_atlas --source osm`; the v4 imagery atlases are built from provider imagery and stay on the host. Each record stores the **worst single failure**, found by failing every junction once: for example Delhi Connaught Place loses 10.7% efficiency when J-207 fails, although its most-central junction costs only 3.4%. See [Evaluation.md](docs/Evaluation.md).

### Batch/test fixture: the Panaji sample

The committed `data/sample/panaji_demo_*` files (573 nodes / 828 edges) are no longer in the app. They remain the fixture for the batch pipeline, the evidence reports below and the tests; their graph, resilience, flood and percolation evidence is fingerprinted in `data/sample/panaji_demo_evidence_manifest.json`.

## Quickstart — city atlases

Python 3.11 and Node.js 22:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip==24.2
python -m pip install -r deploy/requirements-app.txt
cd web
npm ci
npm run build
cd ..
python -m uvicorn src.app.api:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. The committed OSM city atlases need no model, GPU, or Modal secret. **Analyze imagery** requires `MODAL_SEG_URL` and `MODAL_SEG_KEY`. It takes a PNG, JPEG or GeoTIFF; a GeoTIFF (north-up, an EPSG-coded UTM/metric or geographic CRS, 8-bit RGB/grey or 16-bit grey) is measured in true metres and opens in the studio.

## Run your own image through P1→P3

Install the full environment from [SETUP.md](SETUP.md) and download `road_v4.pt` from the [`a4-roadseg-v4` model release](https://github.com/Akshat-Tiwari69/Trace/releases/tag/a4-roadseg-v4) into ignored `models/`.

```bash
python -m src.pipeline.run_pipeline \
  --image data/raw/your_tile.tif \
  --checkpoint models/road_v4.pt \
  --aoi your_area \
  --resolution-m 1.0 \
  --postprocess
```

Blended Hann inference is the default. GeoTIFF CRS/transform is carried into metric graph construction. For PNG/JPEG or another non-georeferenced source, `--resolution-m` is the ground-sample-distance assumption and currently defaults to `1.0` m/px; set it explicitly when real metric lengths matter.

Stage CLIs:

```bash
python -m src.pipeline.p1_segment.predict --help
python -m src.pipeline.p2_graph.build_graph --help
python -m src.pipeline.p3_analysis.analyze --help
```

## Evaluation entry points

```bash
# Mumbai mask-model development benchmark
python -m src.pipeline.p1_segment.eval_spacenet --help

# Legacy tile mask→graph APLS
python -m src.pipeline.p1_segment.apls_eval --help

# Strict same-chip v3.2 vs graph-first promotion gate
python -m src.pipeline.p1_segment.chip_apls_eval --help

# Committed Panaji sample reports
python -m src.pipeline.p3_analysis.evaluate --aoi panaji_demo --sample-dir data/sample
python -m src.pipeline.p3_analysis.apls --aoi panaji_demo --sample-dir data/sample
```

Read [Evaluation.md](docs/Evaluation.md) before comparing outputs.

## Repository map

```text
src/pipeline/p1_segment/   model, inference, data, training and evaluation
src/pipeline/p2_graph/     skeleton/MultiGraph, simplification, healing and IO
src/pipeline/p3_analysis/  criticality, resilience, APLS and scenarios
src/pipeline/run_pipeline.py
src/app/                   FastAPI, domain service, Modal client and upload queue/analysis
web/                       Next.js/React/MapLibre field atlas and browser tests
data/atlas/                committed OSM city atlases served by the app
data/sample/               Panaji batch/test fixture and its evidence
deploy/                    Oracle/Modal/Caddy/systemd configuration
docs/                      product, architecture, evidence, research and coordination
tests/                     CPU/unit/contract/application tests
```

## Product boundaries

- Next.js/React owns presentation; FastAPI exposes the maintained Python domain pipeline and serves the static export.
- No database or user-login product without a separate demonstrated need.
- PyTorch and pretrained fine-tuning only.
- Resilience is based on global efficiency and must preserve the baseline node universe.
- P2/P3/dashboard remain CPU-capable; training/hosted P1 may use GPU.
- Raw/provider imagery, restricted data, secrets and checkpoints are not committed.
- Negative results and benchmark limits are recorded rather than hidden.

## Tests

```bash
python -m pytest tests/ -q
```

CI runs the Python tests with coverage, `ruff` and `mypy`, a production dependency smoke, `pip-audit` and `npm audit`, CodeQL, and the web gates: TypeScript, lint, unit tests, static build, bundle budgets, Playwright journeys with axe checks in Chromium, Firefox, WebKit and Mobile Safari, full-stack journeys against the real API, and Lighthouse.

## Current roadmap

1. **A44 (complete):** reconcile documentation and evidence.
2. **A45 (complete):** fix resilience/inference protocol correctness, simplify code and measure performance.
3. **A46 (complete):** graph-first candidate passed the routing gate but was blocked from deployment by its missing upstream license.
4. **F9 (complete):** the Next.js/React/MapLibre experience and FastAPI replacement are live.
5. **O1 → X1 (complete):** the final backup demo was captured from the approved release on 2026-09-29.
6. **C1–C5, U1, R34 (complete):** city atlases and picker, upload stress tests, and the `a4-roadseg-v4` model are live.
7. **v2.0.0 (active):** close the [completion milestone](https://github.com/Akshat-Tiwari69/Trace/milestone/1) and tag the release.

See [Tracker.md](docs/Tracker.md) for status. Open issues live in [GitHub Issues](https://github.com/Akshat-Tiwari69/Trace/issues); [bugs.md](bugs.md) keeps the closed findings.

## Licensing and data

OSM, DeepGlobe, SpaceNet, Esri/provider imagery, Cartosat and any upstream model code each have separate terms. Raw/provider imagery is not redistributed; dataset use and limitations are recorded in [Research.md](docs/Research.md).

This repository currently has **no top-level code license**, so do not assume permission to reuse or redistribute the project code. Selecting a code license is tracked in [#171](https://github.com/Akshat-Tiwari69/Trace/issues/171).
