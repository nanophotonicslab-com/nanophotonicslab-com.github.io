import { describe, expect, it } from 'vitest';
import { decode, demo, frame, HARTREE, k0small, weights, type Maps } from './molecular-eels';

function mock(powers:number[]): Maps {
  return {name:'fixture',nx:1,ny:1,x0:0,y0:0,step:1,speed:68.5,energy:[3],
    states:powers.map(()=>3),power:new Float32Array(powers)};
}

describe('molecular EELS preview',()=>{
  it('uses the retarded difference of Lorentzians with a half-width of Γ/2',()=>{
    for(const energy of [1.5,3,4.4]){
      const e=energy/HARTREE, s=3/HARTREE, g=.1/HARTREE;
      const ratio=g/(Math.PI*68.5**2);
      const ref=ratio*(1/((e-s)**2+g*g)-1/((e+s)**2+g*g));
      expect(weights(energy,[3],.2,68.5,'causal')[0]).toBeCloseTo(ref,14);
    }
  });
  it('linear response scales quadratically in transition density',()=>{
    const a=frame(mock([1]),0,0,.2,'causal')[0];
    expect(frame(mock([4]),0,0,.2,'causal')[0]).toBeCloseTo(4*a,14);
    const b=frame(mock([1]),0,0,.2,'legacy')[0];
    expect(frame(mock([4]),0,0,.2,'legacy')[0]).toBeCloseTo(16*b,14);
  });
  it('survives rotations within a degenerate subspace, unlike the fourth power',()=>{
    for(const mode of ['causal','quadratic','legacy'] as const){
      const initial=frame(mock([1,0]),0,0,.2,mode)[0];
      const rotated=frame(mock([.5,.5]),0,0,.2,mode)[0];
      expect(rotated/initial).toBeCloseTo(mode==='legacy'?.5:1,14);
    }
  });
  it('matches reference K0 values and rejects its singular point',()=>{
    expect(k0small(.01)).toBeCloseTo(4.721244730161095,13);
    expect(k0small(.1)).toBeCloseTo(2.4270690247020164,13);
    expect(()=>k0small(0)).toThrow();
    expect(()=>k0small(1)).toThrow();
  });
  it('preserves the equal transverse responses of the point pair',()=>{
    const m=demo();
    const y=frame(m,20,1,.2,'causal'), z=frame(m,20,2,.2,'causal');
    expect(y).toEqual(z);
    expect(Math.max(...y)).toBeGreaterThan(0);
    expect(y[0]).toBe(y[y.length-1]);
  });
  it('rejects invalid inputs',async()=>{
    expect(()=>frame(mock([1]),0,0,0,'causal')).toThrow();
    expect(()=>frame(mock([1]),0,3,.2,'causal')).toThrow();
    await expect(decode(new ArrayBuffer(16))).rejects.toThrow();
  });
});
