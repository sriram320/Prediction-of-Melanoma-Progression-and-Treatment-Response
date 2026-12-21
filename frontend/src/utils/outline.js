// Turns a lesion mask (white lesion on black) into a transparent picture of its outline: a dark line with a light
// core, so it shows on both light skin and dark lesions. Drawn in the browser; the mask itself is the model's output.
const cache = new Map(); // url -> Promise<dataURL>

const INK = [31, 36, 33, 255];
const LIGHT = [248, 248, 245, 255];

export function outlineFromUrl(url, width = 720) {
  const key = `${url}|${width}`;
  if (!cache.has(key)) {
    const promise = build(url, width);
    promise.catch(() => cache.delete(key));
    cache.set(key, promise);
  }
  return cache.get(key);
}

async function build(url, width) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`mask ${res.status}`);
  const bitmap = await createImageBitmap(await res.blob());
  const w = Math.max(1, Math.min(width, bitmap.width));
  const h = Math.max(1, Math.round((bitmap.height * w) / bitmap.width));
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(bitmap, 0, 0, w, h);
  bitmap.close?.();
  const src = ctx.getImageData(0, 0, w, h).data;

  const on = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i += 1) on[i] = src[i * 4] + src[i * 4 + 1] + src[i * 4 + 2] > 382 && src[i * 4 + 3] > 127 ? 1 : 0;
  const edges = [];
  for (let y = 0; y < h; y += 1) {
    for (let x = 0; x < w; x += 1) {
      const i = y * w + x;
      if (on[i] && (x === 0 || y === 0 || x === w - 1 || y === h - 1 || !on[i - 1] || !on[i + 1] || !on[i - w] || !on[i + w])) {
        edges.push(i);
      }
    }
  }
  if (!edges.length) throw new Error("empty mask");

  const out = ctx.createImageData(w, h);
  const paint = (radius, rgba) => {
    for (const i of edges) {
      const ex = i % w;
      const ey = (i - ex) / w;
      for (let dy = -radius; dy <= radius; dy += 1) {
        for (let dx = -radius; dx <= radius; dx += 1) {
          if (dx * dx + dy * dy > radius * radius + 1) continue;
          const x = ex + dx;
          const y = ey + dy;
          if (x < 0 || y < 0 || x >= w || y >= h) continue;
          out.data.set(rgba, (y * w + x) * 4);
        }
      }
    }
  };
  paint(2, INK);
  paint(1, LIGHT);
  ctx.putImageData(out, 0, 0);
  return canvas.toDataURL("image/png");
}
