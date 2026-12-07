/* Web Mercator normalized world coordinates, with wrapping at the dateline. */
const geometry = (() => {
const LIMIT = 85.05112878;
const RADIUS = 6378137;
const clamp = (n, lo, hi) => Math.min(hi, Math.max(lo, n));
const wrap = x => ((x % 1) + 1) % 1;
const wrappedDelta = x => wrap(x + .5) - .5;

function project(lat, lon) {
  const radians = clamp(lat, -LIMIT, LIMIT) * Math.PI / 180;
  return { x: wrap((lon + 180) / 360),
    y: clamp((1 - Math.asinh(Math.tan(radians)) / Math.PI) / 2, 0, 1) };
}

function unproject({ x, y }) {
  return { lon: wrap(x) * 360 - 180,
    lat: Math.atan(Math.sinh(Math.PI * (1 - 2 * clamp(y, 0, 1)))) * 180 / Math.PI };
}

function metresPerPixel(lat, size) {
  return 2 * Math.PI * RADIUS * Math.cos(lat * Math.PI / 180) / size;
}

function distance(a, b) {
  const p = unproject(a), q = unproject(b);
  const rad = Math.PI / 180;
  const partial = Math.sin((p.lat - q.lat) * rad / 2) ** 2 +
    Math.cos(p.lat * rad) * Math.cos(q.lat * rad) * Math.sin((p.lon - q.lon) * rad / 2) ** 2;
  return 2 * RADIUS * Math.asin(Math.sqrt(clamp(partial, 0, 1)));
}

function scanRows(a, b, spacing) {
  const x2 = a.x + wrappedDelta(b.x - a.x);
  const west = Math.min(a.x, x2), east = Math.max(a.x, x2);
  const north = Math.min(a.y, b.y), south = Math.max(a.y, b.y);
  const height = distance({ x: west, y: north }, { x: west, y: south });
  const count = clamp(Math.ceil(height / spacing), 1, 30);
  return Array.from({ length: count }, (_, i) => {
    const y = north + (south - north) * (i + .5) / count;
    return i % 2 ? [{ x: east, y }, { x: west, y }] : [{ x: west, y }, { x: east, y }];
  }).flat();
}

return { LIMIT, clamp, wrap, wrappedDelta, project, unproject, metresPerPixel, distance, scanRows };
})();
if (typeof module !== 'undefined') module.exports = geometry;
