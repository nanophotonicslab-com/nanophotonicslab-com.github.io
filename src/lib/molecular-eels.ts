/** Local molecular EELS prototype. Atomic units internally, energies in eV at the UI. */
export type Mode = 'causal' | 'quadratic' | 'legacy';
export interface Maps {
  name: string;
  nx: number; ny: number; x0: number; y0: number; step: number;
  energy: number[]; states: number[]; speed: number;
  // Row-major [energy, beam, impact1, impact2, transition], |A_s|² before broadening.
  power: Float32Array;
}
export const HARTREE = 27.211; // match the archived conversion

export function weights(energy: number, states: number[], width: number, speed: number, mode: Mode) {
  if (![energy,width,speed,...states].every(v => Number.isFinite(v) && v > 0)) throw Error('Expected finite positive inputs');
  const eta = width / (2 * HARTREE);
  return states.map(state => {
    const d = (energy-state)/HARTREE;
    const s = (energy+state)/HARTREE;
    const a = d*d+eta*eta, b = s*s+eta*eta;
    // Difference of the two retarded poles. Evaluate without cancellation.
    const response = mode === 'causal' ? 4*energy*state/(HARTREE*HARTREE*a*b) : 1/a + 1/b;
    return eta * response / (Math.PI*speed*speed);
  });
}

export function frame(m: Maps, index: number, axis: number, width: number, mode: Mode): Float64Array {
  if (!Number.isInteger(axis) || axis<0 || axis>2 || !Number.isInteger(index) || index<0 || index>=m.energy.length)
    throw Error('Invalid energy or axis');
  const f = weights(m.energy[index],m.states,width,m.speed,mode);
  const values = new Float64Array(m.nx*m.ny);
  let p = (3*index+axis)*values.length*f.length;
  for (let i=0;i<values.length;i++) {
    for (const w of f) {
      const square = m.power[p++];
      values[i] += w*(mode === 'legacy' ? square*square : square);
    }
  }
  return values;
}

// For the synthetic point pair only. K0(x) = -(log(x/2)+EulerGamma) I0(x)
// + sum H_k (x/2)^(2k)/(k!)². The demonstration uses x below 0.05.
export function k0small(x: number) {
  if (!(x > 0 && x <= 0.1)) throw Error('Outside the demo kernel range');
  let i0=1, h=0, term=1, sum=0;
  for (let k=1;k<=8;k++) {
    h+=1/k;
    term*=x*x/(4*k*k);
    i0+=term;
    sum+=term*h;
  }
  return sum-(Math.log(x/2)+0.5772156649015329)*i0;
}

export function demo(): Maps {
  const n=64, step=0.25, origin=-step*(n-1)/2;
  const speed=68.5, energy=Array.from({length:41},(_,i)=>2+i/20);
  const power=new Float32Array(n*n*3*energy.length);
  let p=0;
  for (const e of energy) {
    const u=e/(HARTREE*speed);
    for (let a=0;a<3;a++) for (let i=0;i<n;i++) for (let j=0;j<n;j++) {
      const x=origin+i*step, y=origin+j*step;
      // Opposite transition charges ±0.2 separated by four bohr along x.
      const amp=a===0 ? 0.8*Math.sin(2*u)*k0small(u*Math.hypot(x,y))
        : 0.4*(k0small(u*Math.hypot(x-2,y))-k0small(u*Math.hypot(x+2,y)));
      power[p++]=amp*amp;
    }
  }
  return {name:'Neutral point pair',nx:n,ny:n,x0:origin,y0:origin,step,speed,energy,states:[3],power};
}

export const MAX_BYTES=64*1024*1024;
export async function decode(data: ArrayBuffer): Promise<Maps> {
  const bad = () => Error('Invalid MEL1 map file');
  const text=new TextDecoder('utf-8',{fatal:true});
  if (data.byteLength<12 || data.byteLength>MAX_BYTES || text.decode(new Uint8Array(data,0,4))!=='MEL1') throw bad();
  const length=new DataView(data).getUint32(4,true);
  if (!length || length%4 || length>32768 || length+8>=data.byteLength) throw bad();
  const meta=JSON.parse(text.decode(new Uint8Array(data,8,length)));
  if (!meta || typeof meta.name!=='string' || !meta.name.trim() || meta.name.length>128) throw bad();
  const {name,nx,ny,x0,y0,step,speed,energy,states,sha256}=meta;
  const valid=(x:unknown)=>typeof x==='number' && Number.isFinite(x) && x>0 && x<10000;
  if (![nx,ny].every(n=>Number.isInteger(n) && n>=2 && n<=512) ||
      ![x0,y0].every(v=>Number.isFinite(v) && Math.abs(v)<10000) || !valid(step) || !valid(speed) || speed>=137 ||
      ![energy,states].every(arr=>Array.isArray(arr) && arr.length>0 && arr.length<=512 && arr.every(valid)) ||
      energy.some((v:number,i:number)=>i>0 && v<=energy[i-1])) throw bad();
  const size=nx*ny*3*energy.length*states.length;
  if (size*4!==data.byteLength-length-8 || new Uint8Array(new Uint16Array([1]).buffer)[0]!==1) throw bad();
  const power=new Float32Array(data,8+length,size);
  if (!power.every(v=>Number.isFinite(v) && v>=0)) throw bad();
  const hash=await crypto.subtle.digest('SHA-256',new Uint8Array(data,8+length));
  const hex=Array.from(new Uint8Array(hash),v=>v.toString(16).padStart(2,'0')).join('');
  if (hex!==sha256) throw Error('Map payload checksum mismatch');
  return {name,nx,ny,x0,y0,step,speed,energy,states,power};
}
