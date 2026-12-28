/** Viridis colormap and colorbar rendering. */
import { chartTheme } from '../../lib/chart-theme';

// Viridis LUT (256 entries, sampled from matplotlib)
const VIRIDIS_DATA: [number, number, number][] = [
  [0.267,0.004,0.329],[0.269,0.010,0.341],[0.271,0.019,0.353],[0.273,0.028,0.365],
  [0.275,0.038,0.377],[0.276,0.048,0.388],[0.277,0.059,0.399],[0.277,0.069,0.410],
  [0.277,0.080,0.420],[0.277,0.091,0.430],[0.276,0.101,0.439],[0.275,0.112,0.448],
  [0.273,0.122,0.457],[0.271,0.132,0.465],[0.269,0.143,0.472],[0.266,0.153,0.479],
  [0.263,0.163,0.486],[0.259,0.173,0.492],[0.255,0.183,0.497],[0.251,0.193,0.502],
  [0.247,0.202,0.506],[0.242,0.212,0.510],[0.237,0.221,0.514],[0.232,0.231,0.517],
  [0.227,0.240,0.519],[0.221,0.249,0.521],[0.216,0.258,0.522],[0.210,0.267,0.523],
  [0.205,0.276,0.524],[0.199,0.285,0.524],[0.194,0.294,0.524],[0.188,0.302,0.523],
  [0.183,0.311,0.522],[0.177,0.319,0.521],[0.172,0.328,0.519],[0.167,0.336,0.517],
  [0.162,0.344,0.515],[0.157,0.353,0.512],[0.152,0.361,0.509],[0.148,0.369,0.506],
  [0.144,0.377,0.502],[0.140,0.385,0.498],[0.137,0.393,0.494],[0.134,0.401,0.489],
  [0.132,0.409,0.484],[0.130,0.417,0.479],[0.129,0.425,0.473],[0.129,0.433,0.467],
  [0.130,0.440,0.461],[0.132,0.448,0.454],[0.135,0.456,0.447],[0.139,0.463,0.440],
  [0.144,0.471,0.432],[0.151,0.478,0.424],[0.159,0.485,0.416],[0.168,0.492,0.407],
  [0.179,0.499,0.398],[0.191,0.506,0.388],[0.204,0.513,0.378],[0.218,0.520,0.367],
  [0.234,0.527,0.356],[0.250,0.533,0.344],[0.267,0.539,0.332],[0.285,0.545,0.320],
  [0.304,0.551,0.307],[0.323,0.557,0.293],[0.343,0.562,0.279],[0.363,0.567,0.264],
  [0.384,0.572,0.249],[0.405,0.577,0.234],[0.426,0.582,0.218],[0.448,0.586,0.201],
  [0.469,0.590,0.184],[0.491,0.594,0.167],[0.513,0.597,0.149],[0.535,0.600,0.131],
  [0.557,0.603,0.113],[0.579,0.606,0.094],[0.601,0.608,0.076],[0.623,0.610,0.058],
  [0.645,0.612,0.042],[0.667,0.614,0.031],[0.688,0.616,0.027],[0.709,0.617,0.030],
  [0.730,0.618,0.039],[0.750,0.620,0.053],[0.770,0.621,0.071],[0.789,0.622,0.092],
  [0.808,0.623,0.115],[0.826,0.624,0.140],[0.843,0.626,0.166],[0.860,0.627,0.193],
  [0.876,0.629,0.220],[0.891,0.631,0.248],[0.906,0.633,0.276],[0.919,0.636,0.304],
];

/** Map a normalized value t ∈ [0,1] to an RGB triplet via viridis. */
export function viridis(t: number): [number, number, number] {
  const n = VIRIDIS_DATA.length;
  const i = Math.max(0, Math.min(n - 1, Math.floor(t * (n - 1))));
  return VIRIDIS_DATA[i];
}

/** Draw a vertical colorbar on a canvas element. */
export function drawColorbar(
  canvas: HTMLCanvasElement,
  min: number,
  max: number,
  label: string,
): void {
  const ctx = canvas.getContext('2d')!;
  const w = 104, h = 260;   // CSS px
  const dpr = Math.max(window.devicePixelRatio || 1, 1);
  canvas.style.width = `${w}px`;
  canvas.style.height = `${h}px`;
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  ctx.scale(dpr, dpr);
  const barW = 20;
  const barX = 10;
  const barTop = 30;
  const barBot = h - 30;
  const barH = barBot - barTop;


  // Draw color gradient
  for (let y = 0; y < barH; y++) {
    const t = 1 - y / barH;  // top = max, bottom = min
    const [r, g, b] = viridis(t);
    ctx.fillStyle = `rgb(${r * 255},${g * 255},${b * 255})`;
    ctx.fillRect(barX, barTop + y, barW, 1);
  }

  const ct = chartTheme();

  // Border
  ctx.strokeStyle = ct.textSoft;
  ctx.strokeRect(barX, barTop, barW, barH);

  // Labels
  ctx.fillStyle = ct.text;
  ctx.font = '11px Inter, system-ui';
  ctx.textAlign = 'left';
  for (const t of [0, 0.5, 1]) {
    ctx.fillText((min + t * (max - min)).toPrecision(3), barX + barW + 5, barBot - t * barH + 4);
  }

  // Title
  ctx.fillText(label, barX, 15);
}
