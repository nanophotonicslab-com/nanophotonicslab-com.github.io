// Empirical order check for passive 1D rectangular gratings. Agreement of
// truncations is not a bound on the error relative to Maxwell's equations.
export type Flux = { R: number; T: number };
export type Check = Flux & {
  order: 51 | 101;
  d51: number;
  d101?: number;
  status: 'consistent' | 'unresolved' | 'refine' | 'nonphysical';
};

type Medium = { lossless: boolean; metalTM: boolean };

function passive({ R, T }: Flux, medium: Medium) {
  const tol = 1e-7;
  return Number.isFinite(R) && Number.isFinite(T) &&
    R >= -tol && T >= -tol && R + T <= 1 + tol && (!medium.lossless || Math.abs(R + T - 1) <= tol);
}

const delta = (a: Flux, b: Flux) => Math.max(Math.abs(a.R - b.R), Math.abs(a.T - b.T));

export function compare51(low: Flux, mid: Flux, medium: Medium): Check {
  const d51 = delta(low, mid);
  const status = !passive(low, medium) || !passive(mid, medium) ? 'nonphysical'
    : d51 <= 0.002 && !medium.metalTM ? 'consistent' : d51 <= 0.005 ? 'refine' : 'unresolved';
  return { ...mid, order: 51, d51, status };
}

export function compare101(mid: Check, high: Flux, medium: Medium): Check {
  if (mid.status !== 'refine') throw new Error('Unexpected refinement');
  const d101 = delta(mid, high);
  const status = !passive(high, medium) ? 'nonphysical'
    : d101 <= Math.max(0.0003, 0.35 * mid.d51) ? 'consistent' : 'unresolved';
  return { ...high, order: 101, d51: mid.d51, d101, status };
}

// Retain the original grid indices when only a subset needs 101 harmonics.
export class OrderCheck {
  private low: Flux[] = [];
  private refine: number[] = [];
  checks: Check[] = [];
  order: 25 | 51 | 101 = 25;
  constructor(readonly grid: number[], private medium: Medium) {}

  consume(R: number[], T: number[]): number[] | null {
    if (R.length !== (this.order === 101 ? this.refine.length : this.grid.length)
        || R.length !== T.length) throw new Error('Incomplete RCWA sweep');
    const flux = R.map((r, i) => ({ R: r, T: T[i] }));
    if (this.order === 25) {
      this.low = flux;
      this.order = 51;
      return this.grid;
    }
    if (this.order === 51) {
      this.checks = flux.map((f, i) => compare51(this.low[i], f, this.medium));
      this.refine = this.checks.flatMap((c, i) => c.status === 'refine' ? [i] : []);
      if (this.refine.length) {
        this.order = 101;
        return this.refine.map(i => this.grid[i]);
      }
    } else {
      this.refine.forEach((i, j) => { this.checks[i] = compare101(this.checks[i], flux[j], this.medium); });
    }
    return null;
  }
}
