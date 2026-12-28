/** The cross-section chart of the BEM page, drawn at the resolution of the screen. */
import { chartTheme } from '../../lib/chart-theme';
import type { Spectrum } from './model';

export interface ChartData {
  spectrum: Spectrum;
  range: [number, number];   // nm, of the whole sweep, so that the axis does not move while it fills
  title: string;
  peak: number | null;       // index
  selected: number | null;   // index
}

export const SERIES = [
  { key: 'extinction', color: '#6366f1', label: 'Extinction' },
  { key: 'scattering', color: '#06b6d4', label: 'Scattering' },
  { key: 'absorption', color: '#f59e0b', label: 'Absorption' },
] as const;

const HEIGHT = 380;   // CSS px
const PAD = { top: 58, right: 20, bottom: 44, left: 72 };

/** 1, 2 or 5 times a power of ten, giving at most `count` intervals. */
export function niceStep(span: number, count: number): number {
  const raw = span / count;
  const base = 10 ** Math.floor(Math.log10(raw));
  return base * ([1, 2, 5, 10].find(m => m * base >= raw * (1 - 1e-9)) ?? 10);
}

export function drawSpectrum(canvas: HTMLCanvasElement, data: ChartData | null): void {
  const w = canvas.clientWidth || 1200, h = HEIGHT;
  const narrow = w < 360;
  const top = narrow ? 88 : PAD.top;
  const dpr = Math.max(window.devicePixelRatio || 1, 1);
  canvas.style.height = `${h}px`;
  canvas.width = Math.round(w * dpr);
  canvas.height = h * dpr;
  const ctx = canvas.getContext('2d')!;
  ctx.scale(dpr, dpr);

  const ct = chartTheme();
  const font = (px: number, weight = 400) => `${weight} ${px}px Inter, system-ui, sans-serif`;
  ctx.fillStyle = ct.bg;
  ctx.fillRect(0, 0, w, h);
  if (!data) {
    ctx.fillStyle = ct.textSoft;
    ctx.font = font(13);
    ctx.textAlign = 'center';
    ctx.fillText('The spectrum appears here, one wavelength at a time.', w / 2, h / 2);
    return;
  }

  const { spectrum, range: [xMin, xMax] } = data;
  const lams = spectrum.wavelengths;
  const yMax = Math.max(...spectrum.extinction, ...spectrum.scattering, ...spectrum.absorption, 1e-12) * 1.12;
  const toX = (v: number) => PAD.left + (v - xMin) / (xMax - xMin) * (w - PAD.left - PAD.right);
  const toY = (v: number) => h - PAD.bottom - v / yMax * (h - top - PAD.bottom);

  // Title and legend
  ctx.textAlign = 'left';
  ctx.fillStyle = ct.text;
  ctx.font = font(12, 600);
  const split = data.title.indexOf('. ');
  if (narrow && split > 0) {
    ctx.fillText(data.title.slice(0, split), 12, 17, w - 24);
    ctx.fillText(data.title.slice(split + 2), 12, 33, w - 24);
  } else ctx.fillText(data.title, 12, 18, w - 24);
  ctx.font = font(12);
  let lx = 12, ly = narrow ? 51 : 39;
  for (const s of SERIES) {
    if (lx + 20 + ctx.measureText(s.label).width > w - 6) {
      lx = 12;
      ly += 17;
    }
    ctx.fillStyle = s.color;
    ctx.fillRect(lx, ly - 5, 14, 3);
    ctx.fillStyle = ct.text;
    ctx.fillText(s.label, lx + 20, ly);
    lx += ctx.measureText(s.label).width + 38;
  }

  // Grid and ticks
  ctx.font = font(11);
  ctx.lineWidth = 1;
  ctx.strokeStyle = ct.grid;
  const yStep = niceStep(yMax, 5);
  ctx.textAlign = 'right';
  for (let i = 0; i * yStep <= yMax; i++) {
    const y = toY(i * yStep);
    ctx.beginPath(); ctx.moveTo(PAD.left, y); ctx.lineTo(w - PAD.right, y); ctx.stroke();
    ctx.fillStyle = ct.textSoft;
    ctx.fillText(tick(i * yStep), PAD.left - 8, y + 4);
  }
  ctx.textAlign = 'center';
  const xStep = niceStep(xMax - xMin, Math.max(2, Math.floor((w - PAD.left - PAD.right) / 80)));
  for (let i = Math.ceil(xMin / xStep); i * xStep <= xMax + 1e-9; i++) {
    const x = toX(i * xStep);
    ctx.beginPath(); ctx.moveTo(x, h - PAD.bottom); ctx.lineTo(x, h - PAD.bottom + 5); ctx.stroke();
    ctx.fillText(tick(i * xStep), x, h - PAD.bottom + 18);
  }

  // Axes
  ctx.strokeStyle = ct.textMuted;
  ctx.beginPath();
  ctx.moveTo(PAD.left, top);
  ctx.lineTo(PAD.left, h - PAD.bottom);
  ctx.lineTo(w - PAD.right, h - PAD.bottom);
  ctx.stroke();
  ctx.fillStyle = ct.text;
  ctx.font = font(12);
  ctx.fillText('Wavelength in vacuum (nm)', PAD.left + (w - PAD.left - PAD.right) / 2, h - 8);
  ctx.save();
  ctx.translate(14, top + (h - top - PAD.bottom) / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText('Cross-section (nm²)', 0, 0);
  ctx.restore();

  // Selected wavelength
  if (data.selected !== null) {
    const x = toX(lams[data.selected]);
    ctx.strokeStyle = '#f43f5e';
    ctx.lineWidth = 1.5;
    ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, h - PAD.bottom); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = ct.text;
    ctx.font = font(11, 600);
    const nearRight = x > (w + PAD.left - PAD.right) / 2;
    ctx.textAlign = nearRight ? 'right' : 'left';
    const label = `${tick(lams[data.selected])} nm${data.selected === data.peak ? ' (max)' : ''}`;
    ctx.fillText(label, x + (nearRight ? -6 : 6), top + 8, Math.max(50, (w - PAD.left - PAD.right) / 2 - 6));
  }

  for (const s of SERIES) {
    const values = spectrum[s.key];
    ctx.strokeStyle = ctx.fillStyle = s.color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    values.forEach((v, i) => (i === 0 ? ctx.moveTo(toX(lams[i]), toY(v)) : ctx.lineTo(toX(lams[i]), toY(v))));
    ctx.stroke();
    values.forEach((v, i) => {
      ctx.beginPath();
      ctx.arc(toX(lams[i]), toY(v), i === data.selected ? 4.5 : 2.5, 0, Math.PI * 2);
      ctx.fill();
    });
  }

  // Ring on the extinction peak
  if (data.peak !== null) {
    ctx.strokeStyle = ct.text;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(toX(lams[data.peak]), toY(spectrum.extinction[data.peak]), 7, 0, Math.PI * 2);
    ctx.stroke();
  }
}

/** Wavelength under the pointer, or null outside the axes. */
export function wavelengthAt(canvas: HTMLCanvasElement, clientX: number, [xMin, xMax]: [number, number]): number | null {
  const rect = canvas.getBoundingClientRect();
  const t = (clientX - rect.left - PAD.left) / (rect.width - PAD.left - PAD.right);
  return t < -0.02 || t > 1.02 ? null : xMin + t * (xMax - xMin);
}

function tick(v: number): string {
  if (v >= 1e6) return v.toExponential(1).replace('e+', 'e');
  return String(Number(v.toPrecision(4)));
}
