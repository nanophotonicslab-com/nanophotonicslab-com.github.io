/** Inputs in display units, ordered from core to outer surface. */
export const thermalKeys = ['kappa', 'g', 'G'] as const;
type Key = typeof thermalKeys[number];
export type ThermalLayer = Record<Key, number> & { metal: boolean };

export function validThermalValue(key: Key, v: number): boolean {
  const scale = { kappa: 1, g: 1e16, G: 1e6 };
  return Number.isFinite(v * scale[key]) && v >= { kappa: 0.01, g: 0, G: 1 }[key];
}

export function storeLayer(p: URLSearchParams, i: number, defaults: ThermalLayer, values: Record<Key, number>) {
  for (const key of thermalKeys) {
    const v = values[key];
    if (key === 'g' && !defaults.metal) continue;
    if (validThermalValue(key, v) && v !== defaults[key]) p.set(`t${i}${key}`, String(v));
  }
}

export function readLayer(p: URLSearchParams, i: number, defaults: ThermalLayer) {
  const values = { ...defaults };
  for (const key of thermalKeys) {
    if (key === 'g' && !defaults.metal) continue;
    const raw = p.getAll(`t${i}${key}`);
    if (raw.length !== 1 || !/^-?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(raw[0])) continue;
    const v = Number(raw[0]);
    if (validThermalValue(key, v)) values[key] = v;
  }
  return values;
}

// Optical loss sets the source, not the existence of an electron bath.
// Custom materials opt in with g. Omit Te for transparent layers.
export function electronLayer(eligible: boolean, g: number, loss: number): boolean {
  return eligible && Number.isFinite(g) && g > 0 && Number.isFinite(loss) && loss > 0;
}

// A screening rule for the supplied water settings, not a phase diagram.
// Check the host side of the interface, not the hotter particle or a grid sample.
export function outsideAmbientWater(n: number, kappa: number, ambientC: number, surfaceC: number) {
  return n === 1.33 && kappa === 0.6 && (ambientC <= 0 || surfaceC >= 100);
}
