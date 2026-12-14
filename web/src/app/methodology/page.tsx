import type { Metadata } from "next";
import Link from "next/link";

export const metadata: Metadata = {
  title: "Methodology",
  description: "How TRACE detects roads, builds the network graph and measures resilience, with the model, data sources and limits.",
  alternates: { canonical: "/methodology/" },
};

export default function MethodologyPage() {
  return (
    <main className="method-page">
      <header>
        <Link href="/" className="back-link">← Return to field atlas</Link>
        <span className="brand-mark">TRACE</span>
        <p className="eyebrow">Methodology · evidence · limits</p>
        <h1>A network claim should survive the route.</h1>
        <p className="method-intro">
          TRACE converts aligned road detections into a routable MultiGraph, identifies high-dependency junctions, and measures what remains reachable when those junctions fail.
        </p>
      </header>
      <section className="method-grid">
        <article>
          <span>01</span><h2>Detect</h2>
          <p>A PyTorch segmentation endpoint produces a binary road mask. The public host never runs the GPU model; authenticated Modal is the only hosted inference boundary.</p>
        </article>
        <article>
          <span>02</span><h2>Build</h2>
          <p>The mask is skeletonized into a keyed MultiGraph. Metric geometry, parallel links, inferred repairs and coordinate provenance remain explicit.</p>
        </article>
        <article>
          <span>03</span><h2>Stress</h2>
          <p>Failures isolate nodes inside the original baseline universe. This prevents the denominator from shrinking and making a damaged network look healthier.</p>
        </article>
        <article>
          <span>04</span><h2>Measure</h2>
          <p>Resilience is perturbed global efficiency divided by baseline global efficiency. Disconnected pairs contribute zero, so the index stays finite in [0, 1].</p>
        </article>
      </section>
      <section className="formula-card">
        <p className="eyebrow">Locked project metric</p>
        <div className="formula">RI = E(G<sub>perturbed</sub>) / E(G<sub>baseline</sub>)</div>
        <p>Global efficiency averages inverse shortest-path distance. It is not a raw average-path-length ratio.</p>
      </section>
      <section className="limits-section">
        <div><p className="eyebrow">The deployed model</p><h2>One fine-tuned segmentation model, with a rollback.</h2></div>
        <ul>
          <li>Uploads run <strong>a4-roadseg-v4</strong>: a U-Net with a MiT-B5 encoder, fine-tuned in PyTorch from ImageNet weights, thresholded at 0.55. The site shows its release and checkpoint fingerprint under the map rail.</li>
          <li>It was trained on DeepGlobe, SpaceNet-5 Mumbai and road tiles from eleven Indian cities. On 127 frozen Mumbai chips it scores APLS 0.384; on unseen Kolkata and Hyderabad tiles, 0.412 and 0.507.</li>
          <li>Mumbai was consulted repeatedly while choosing models, so it is a development benchmark, not an untouched test. The license review of the training corpus is still open.</li>
          <li>The previous release, a4-roadseg-v3.3, is kept as the rollback. Full numbers, protocol and limits are in the <a href="https://github.com/Akshat-Tiwari69/Trace/blob/dev/docs/ModelCard.md">model card</a> and <a href="https://github.com/Akshat-Tiwari69/Trace/blob/dev/docs/Evaluation.md">evaluation record</a>.</li>
        </ul>
      </section>
      <section className="limits-section">
        <div><p className="eyebrow">Reading the map</p><h2>What the highlighted junctions and links mean.</h2></div>
        <ul>
          <li><strong>Critical junctions</strong> are the top 10% by betweenness: how often a junction lies on the shortest route between other junctions, with routes measured in metres.</li>
          <li><strong>Single points of failure</strong> are articulation points: junctions whose loss alone splits the network in two. A <strong>structural bridge</strong> is a road whose loss does the same.</li>
          <li><strong>Inferred links</strong> (dashed) close gaps the model left, for example under trees. A gap is bridged only if it is under 40 m, the road would turn less than 60°, and the model saw some road-like signal along it. They are guesses and are drawn differently for that reason.</li>
          <li><strong>Worst single failure</strong> is the one junction whose loss costs the most efficiency, found by failing every junction once. It is often not the busiest junction: a modest cut vertex can isolate a whole district. Uploads check the 20 busiest junctions and 20 cut vertices to stay within the shared CPU budget.</li>
        </ul>
      </section>
      <section className="limits-section">
        <div><p className="eyebrow">Sampling and limits</p><h2>Exact where it is cheap, sampled where it is not.</h2></div>
        <ul>
          <li>Efficiency is exact up to 256 junctions. Larger networks average over 256 fixed source junctions (seed 42). On the calibration curves this kept the resilience index within 0.018 of the exact value.</li>
          <li>OpenStreetMap city atlases and their analysis artifacts are committed and reproducible; imagery atlases record the model release and checkpoint that produced them.</li>
          <li>No claim of live traffic, universal city generalization, or authoritative emergency routing is made.</li>
          <li>Graph-first research candidates stay out of production until metrics, provenance, licensing and deployment checks all pass.</li>
        </ul>
      </section>
      <section className="limits-section">
        <div><p className="eyebrow">Data and privacy</p><h2>Where the data comes from, and how long uploads stay.</h2></div>
        <ul>
          <li>City atlases are built from OpenStreetMap data, © OpenStreetMap contributors, available under the Open Database License. The basemap is served by OpenFreeMap.</li>
          <li>Training imagery came from DeepGlobe, SpaceNet and commercial provider tiles. Provider imagery is never redistributed.</li>
          <li>Uploads may be PNG, JPEG or GeoTIFF. A GeoTIFF must be north-up with an EPSG-coded coordinate system, either metric (such as UTM) or latitude/longitude, in 8-bit RGB or grey or 16-bit grey. It is measured in metres and opens on the map; a PNG or JPEG stays in image space at the scale you give.</li>
          <li>An uploaded image is sent to a private GPU endpoint and is not stored. Its road mask is deleted once the analysis finishes, and the results are deleted 24 hours after upload.</li>
        </ul>
      </section>
      <footer><span>TRACE — Route Resilience</span><Link href="/">Open the atlas →</Link></footer>
    </main>
  );
}
