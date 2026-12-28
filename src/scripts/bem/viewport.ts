/** Three.js 3D viewport for BEM mesh visualization. */

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { viridis } from './colormap';
import { maxOf, minOf, type MeshData, type Polarization } from './model';

const MATERIAL_COLORS: Record<string, [number, number, number]> = {
  au: [0.83, 0.69, 0.22],   // gold
  ag: [0.75, 0.75, 0.78],   // silver
};

export class BEMViewport {
  private renderer: THREE.WebGLRenderer;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private controls: OrbitControls;
  // Keep the illustrative metal lighting out of quantitative surface maps.
  private readonly fieldMaterial = new THREE.MeshBasicMaterial({
    vertexColors: true, side: THREE.DoubleSide, toneMapped: false,
  });
  private readonly metalMaterial = new THREE.MeshPhongMaterial({
    vertexColors: true, side: THREE.DoubleSide, flatShading: true,
  });
  private meshObj: THREE.Mesh | null = null;
  private wireframe: THREE.LineSegments | null = null;
  private grid: THREE.GridHelper;
  private axes: THREE.AxesHelper;
  /** Direction of the wave (k, along z) and its electric field, beside the particle. */
  private wave = new THREE.Group();
  private polarization: Polarization = 'x';
  private meshData: MeshData | null = null;
  private showWireframe = false;
  private materialKey = 'au';

  constructor(container: HTMLElement) {
    const w = container.clientWidth;
    const h = container.clientHeight;

    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setSize(w, h, false);
    this.renderer.setPixelRatio(window.devicePixelRatio);
    this.updateClearColor();
    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();

    this.camera = new THREE.PerspectiveCamera(45, w / h, 0.1, 10000);
    this.camera.position.set(80, 60, 80);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.1;

    // Lighting
    this.scene.add(new THREE.AmbientLight(0xffffff, 0.6));
    const dir = new THREE.DirectionalLight(0xffffff, 0.8);
    dir.position.set(50, 80, 60);
    this.scene.add(dir);

    // Grid and axes — will be rescaled when mesh is set
    this.grid = new THREE.GridHelper(200, 20, 0xa5b4fc, 0xf1f0fb);
    this.grid.rotation.x = Math.PI / 2;
    this.grid.material.transparent = true;
    this.grid.material.opacity = 0.18;
    this.scene.add(this.grid);
    this.axes = new THREE.AxesHelper(40);
    this.scene.add(this.axes);
    this.scene.add(this.wave);

    // Resize observer
    const ro = new ResizeObserver(() => requestAnimationFrame(() => this.resize()));
    ro.observe(container);

    // Listen for theme changes
    window.addEventListener('themechange', () => this.updateClearColor());
    window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => this.updateClearColor());

    this.animate();
  }

  private updateClearColor(): void {
    const bgSoft = getComputedStyle(document.documentElement).getPropertyValue('--bg-soft').trim() || '#F8F7FF';
    this.renderer.setClearColor(bgSoft);
  }

  /** Show a mesh in the plain colour of its metal. The camera moves only if the size changes. */
  setMesh(mesh: MeshData, material: string): void {
    this.materialKey = material;
    if (mesh === this.meshData) {
      this.clearField();
      return;
    }
    this.meshData = mesh;
    const { vertices, faces, nFaces } = mesh;
    const previousRadius = this.meshObj?.geometry.boundingSphere?.radius ?? 0;

    // Remove old mesh
    for (const old of [this.meshObj, this.wireframe]) {
      if (!old) continue;
      this.scene.remove(old);
      old.geometry.dispose();
      if (old === this.wireframe) (old.material as THREE.Material).dispose();
    }

    // Build non-indexed geometry (for per-face coloring)
    const positions = new Float32Array(nFaces * 3 * 3);
    const colors = new Float32Array(nFaces * 3 * 3);

    for (let f = 0; f < nFaces; f++) {
      const i0 = faces[f * 3], i1 = faces[f * 3 + 1], i2 = faces[f * 3 + 2];
      for (let v = 0; v < 3; v++) {
        const vi = [i0, i1, i2][v];
        positions[f * 9 + v * 3 + 0] = vertices[vi * 3 + 0];
        positions[f * 9 + v * 3 + 1] = vertices[vi * 3 + 1];
        positions[f * 9 + v * 3 + 2] = vertices[vi * 3 + 2];
        const [cr, cg, cb] = MATERIAL_COLORS[this.materialKey] ?? MATERIAL_COLORS.au;
        colors[f * 9 + v * 3 + 0] = cr;
        colors[f * 9 + v * 3 + 1] = cg;
        colors[f * 9 + v * 3 + 2] = cb;
      }
    }

    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geom.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    geom.computeVertexNormals();

    this.meshObj = new THREE.Mesh(geom, this.metalMaterial);
    this.grid.visible = true;
    this.scene.add(this.meshObj);

    // Wireframe overlay
    const wireGeom = new THREE.WireframeGeometry(geom);
    const wireMat = new THREE.LineBasicMaterial({ color: 0x4f46e5, opacity: 0.3, transparent: true });
    this.wireframe = new THREE.LineSegments(wireGeom, wireMat);
    this.wireframe.visible = this.showWireframe;
    this.scene.add(this.wireframe);

    geom.computeBoundingSphere();
    const r = geom.boundingSphere?.radius ?? 50;
    if (Math.abs(r - previousRadius) < 0.01 * r) return;

    // Rescale grid, axes and arrows to the particle
    this.scene.remove(this.grid);
    this.scene.remove(this.axes);
    const gridSize = Math.ceil(r / 10) * 20;
    this.grid = new THREE.GridHelper(gridSize, 20, 0xa5b4fc, 0xf1f0fb);
    this.grid.rotation.x = Math.PI / 2;
    this.grid.material.transparent = true;
    this.grid.material.opacity = 0.18;
    this.scene.add(this.grid);
    this.axes = new THREE.AxesHelper(gridSize * 0.7);
    this.scene.add(this.axes);
    this.drawWave();
    this.resetView();
  }

  setPolarization(pol: Polarization): void {
    this.polarization = pol;
    this.drawWave();
  }

  /** k in indigo, pointing to the particle from below; E in rose, along each polarization. */
  private drawWave(): void {
    this.wave.children.forEach(c => (c as THREE.ArrowHelper).dispose());
    this.wave.clear();
    const r = this.meshObj?.geometry.boundingSphere?.radius ?? 50;
    const origin = new THREE.Vector3(0, 0, -1.9 * r);
    const arrow = (x: number, y: number, z: number, length: number, color: number) =>
      this.wave.add(new THREE.ArrowHelper(new THREE.Vector3(x, y, z), origin, length * r, color, 0.16 * r, 0.1 * r));
    arrow(0, 0, 1, 0.75, 0x6366f1);
    if (this.polarization !== 'y') arrow(1, 0, 0, 0.5, 0xf43f5e);
    if (this.polarization !== 'x') arrow(0, 1, 0, 0.5, 0xf43f5e);
  }

  /** Colour every face by its field, between the smallest and the largest value. */
  setFaceColors(enhancement: Float64Array): void {
    if (!this.meshObj) return;

    this.meshObj.material = this.fieldMaterial;
    this.grid.visible = false;
    const geom = this.meshObj.geometry;
    const colors = geom.getAttribute('color') as THREE.BufferAttribute;
    const nFaces = enhancement.length;

    const eMin = minOf(enhancement);
    const eMax = maxOf(enhancement);
    const range = Math.max(eMax - eMin, 1e-10);

    for (let f = 0; f < nFaces; f++) {
      const t = (enhancement[f] - eMin) / range;
      const rgb = viridis(Math.max(0, Math.min(1, t)));
      const { r, g, b } = new THREE.Color().setRGB(...rgb, THREE.SRGBColorSpace);
      for (let v = 0; v < 3; v++) {
        colors.setXYZ(f * 3 + v, r, g, b);
      }
    }
    colors.needsUpdate = true;
  }

  /** Back to the plain colour of the metal. */
  clearField(): void {
    if (!this.meshObj) return;
    this.meshObj.material = this.metalMaterial;
    this.grid.visible = true;
    const colors = this.meshObj.geometry.getAttribute('color') as THREE.BufferAttribute;
    const [cr, cg, cb] = MATERIAL_COLORS[this.materialKey] ?? MATERIAL_COLORS.au;
    for (let i = 0; i < colors.count; i++) {
      colors.setXYZ(i, cr, cg, cb);
    }
    colors.needsUpdate = true;
  }

  toggleWireframe(): boolean {
    this.showWireframe = !this.showWireframe;
    if (this.wireframe) this.wireframe.visible = this.showWireframe;
    return this.showWireframe;
  }

  resetView(): void {
    const r = this.meshObj?.geometry.boundingSphere?.radius ?? 50;
    const d = r * 3.5 / Math.min(1, this.camera.aspect);
    this.camera.position.set(d * 0.7, d * 0.5, d * 0.7);
    this.camera.near = r * 0.01;
    this.camera.far = r * 100;
    this.camera.updateProjectionMatrix();
    this.controls.target.set(0, 0, 0);
    this.controls.update();
  }

  /** The 3D canvas, just rendered so that its pixels can be copied. */
  snapshot(): HTMLCanvasElement {
    this.renderer.render(this.scene, this.camera);
    return this.renderer.domElement;
  }

  private resize(): void {
    const container = this.renderer.domElement.parentElement;
    if (!container) return;
    const w = container.clientWidth;
    const h = container.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    // Keep the framing and the user's orbit when the limiting dimension changes.
    const ratio = Math.min(1, this.camera.aspect) / Math.min(1, w / h);
    const target = this.controls.target;
    this.camera.position.sub(target).multiplyScalar(ratio).add(target);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  private animate = (): void => {
    requestAnimationFrame(this.animate);
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  };
}
