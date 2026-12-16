// Surface patterns: seeded canvas textures for MeshStandardMaterial({map}). Optional help, not a
// catalogue: four generic painters cover most surfaces, and you can write your own painter
// (ctx, size, rng) => {...} with the same canvasTexture. Copied into program/ once; it is yours to
// edit. Deterministic: every texture is painted from its own seed.
//
//   import {canvasTexture, speckle, streaks, boards, tiles} from './patterns.js';
//   const map = canvasTexture(256, speckle('#62676a', ['#4f5458', '#777c7e'], 3000, 0.7, 4), [2, 2], 9);
//   new THREE.MeshStandardMaterial({color: '#ffffff', map, roughness: 1});
//
// A texture multiplies `color`: keep color white and put the measured colour in the painter's base,
// or keep the measured colour and paint a light grey pattern.
import * as THREE from './vendor/three.module.js';

export function rng(seed) {
  return function () {
    seed |= 0; seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function canvasTexture(size, paint, repeat = [1, 1], seed = 1) {
  const c = document.createElement('canvas');
  c.width = c.height = size;
  paint(c.getContext('2d'), size, rng(seed));
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.repeat.set(...repeat);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

// Scattered round spots over a base colour (ground, gravel, stone, moss, foam on water).
export const speckle = (base, dots, n, rmin, rmax, alpha = [0.25, 0.75]) => (ctx, s, r) => {
  ctx.fillStyle = base; ctx.fillRect(0, 0, s, s);
  for (let i = 0; i < n; i++) {
    ctx.fillStyle = dots[Math.floor(r() * dots.length)];
    ctx.globalAlpha = alpha[0] + (alpha[1] - alpha[0]) * r();
    const x = r() * s, y = r() * s, rad = rmin + r() * (rmax - rmin);
    for (const [ox, oy] of [[0, 0], [s, 0], [-s, 0], [0, s], [0, -s]]) {
      ctx.beginPath(); ctx.arc(x + ox, y + oy, rad, 0, Math.PI * 2); ctx.fill();
    }
  }
  ctx.globalAlpha = 1;
};

// Short vertical strips (fibrous or grooved surfaces; rotate the texture for horizontal ones).
export const streaks = (base, dark, light, n = 260) => (ctx, s, r) => {
  ctx.fillStyle = base; ctx.fillRect(0, 0, s, s);
  for (let i = 0; i < n; i++) {
    const x = r() * s, w = 2 + r() * 7, y = r() * s, h = 12 + r() * 60;
    ctx.globalAlpha = 0.25 + 0.45 * r();
    ctx.fillStyle = r() < 0.55 ? dark : light;
    ctx.fillRect(x, y, w, h); ctx.fillRect(x - s, y, w, h); ctx.fillRect(x, y - s, w, h);
  }
  ctx.globalAlpha = 1;
};

// Parallel boards with seams and fine grain.
export const boards = (base, seam, dark, light, rows = 8) => (ctx, s, r) => {
  ctx.fillStyle = base; ctx.fillRect(0, 0, s, s);
  for (let y = 0; y < s; y += s / rows) {
    ctx.globalAlpha = 0.18 + 0.2 * r(); ctx.fillStyle = r() < 0.5 ? dark : light;
    ctx.fillRect(0, y, s, s / rows);
    ctx.globalAlpha = 1; ctx.fillStyle = seam; ctx.fillRect(0, y, s, 2);
    for (let k = 0; k < 26; k++) {
      ctx.globalAlpha = 0.15; ctx.fillStyle = r() < 0.5 ? dark : light;
      ctx.fillRect(r() * s, y + 3 + r() * (s / rows - 6), 14 + r() * 80, 1);
    }
  }
  ctx.globalAlpha = 1;
};

// Staggered rectangular units with joints (tiled, slatted or block surfaces).
export const tiles = (base, joint, dark, light, rows = 8, cols = 6) => (ctx, s, r) => {
  ctx.fillStyle = base; ctx.fillRect(0, 0, s, s);
  for (let j = 0; j < rows; j++) {
    const y = j * s / rows, off = (j % 2) * s / cols / 2;
    for (let i = -1; i <= cols; i++) {
      const x = i * s / cols + off;
      ctx.fillStyle = r() < 0.5 ? dark : light; ctx.globalAlpha = 0.25 + 0.35 * r();
      ctx.fillRect(x + 1, y + 1, s / cols - 2, s / rows - 2);
      ctx.globalAlpha = 0.9; ctx.fillStyle = joint; ctx.fillRect(x, y, 2, s / rows);
    }
    ctx.globalAlpha = 1; ctx.fillStyle = joint; ctx.fillRect(0, y + s / rows - 3, s, 3);
  }
};
