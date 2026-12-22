/**
 * Inline script for the root layout. It asks the server for this page's headers every
 * 15 seconds while the tab is in front, and once when it is left, so the access log shows
 * how long a visit lasted. Sends no other data. Inline because a client component costs
 * 3.8 KiB of the JavaScript budget in framework chunks.
 */
export const STAY_TIMER_SCRIPT = `(() => {
  const ping = () => { fetch(location.pathname, { method: "HEAD", cache: "no-store", credentials: "omit", keepalive: true }).catch(() => {}); };
  setInterval(() => { if (!document.hidden) ping(); }, 15000);
  document.addEventListener("visibilitychange", () => { if (document.hidden) ping(); });
})();`;
