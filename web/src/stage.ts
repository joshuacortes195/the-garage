import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { paintsOf, type Build, type Paint, type View } from './catalog.ts';

// the garage: a bright room with light panels on the ceiling, a smooth floor, one car, and a camera that glides around it

const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
const files = new Map<string, Promise<THREE.Group>>();
// each file loads once. a failed one is forgotten so it can be tried again
function load(name: string): Promise<THREE.Group> {
  let found = files.get(name);
  if (!found) {
    found = loader.loadAsync(`./models/${name}.glb`).then(({ scene }) => {
      // the part's name rides on its material, then the page paints it
      scene.traverse((o) => { if (o instanceof THREE.Mesh) { o.name = (o.material as THREE.Material).name; o.material = new THREE.MeshPhysicalMaterial({ vertexColors: true }); } });
      return scene;
    });
    found.catch(() => files.delete(name));
    files.set(name, found);
  }
  return found;
}

const FLOOR = new THREE.Color('#b9b6af');
// draws the lights once and turns them into the picture the paint reflects
function bakeRoom(renderer: THREE.WebGLRenderer): THREE.Texture {
  const room = new THREE.Scene();
  room.background = new THREE.Color(0.52, 0.52, 0.51);
  const card = (x: number, y: number, z: number, w: number, h: number, power: number, soft = 1, flat = false) => {
    const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.ShaderMaterial({
      side: THREE.DoubleSide, uniforms: { power: { value: power }, soft: { value: soft } },
      vertexShader: 'varying vec2 u; void main() { u = uv * 2.0 - 1.0; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
      fragmentShader: 'varying vec2 u; uniform float power, soft; void main() { vec2 e = smoothstep(vec2(1.0), vec2(1.0 - 0.35 * soft), abs(u)); gl_FragColor = vec4(vec3(power * e.x * e.y), 1.0); }',
      transparent: true, blending: THREE.AdditiveBlending, depthWrite: false,
    }));
    m.position.set(x, y, z);
    if (flat) m.rotation.x = Math.PI / 2; else m.lookAt(0, 0.5, 0);
    room.add(m);
  };
  // long panels on the ceiling running front to back, then softer ones on the walls
  for (const z of [-4.2, 0, 4.2]) card(0, 6, z, 15, 1.5, 9, 0.5, true);
  card(0, 3.2, 11, 20, 3.4, 1.5, 2); card(0, 3.2, -11, 20, 3.4, 1.5, 2); card(12, 3, 0, 9, 4, 2.2, 1.6); card(-12, 3, 0, 9, 4, 2.2, 1.6);
  // the floor, and the darker line where the walls meet it
  const ground = new THREE.Mesh(new THREE.CircleGeometry(40, 48).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial({ color: new THREE.Color(0.30, 0.295, 0.28) }));
  ground.position.y = -1.2;
  room.add(ground);
  const pmrem = new THREE.PMREMGenerator(renderer);
  const tex = pmrem.fromScene(room, 0, 0.1, 100, { size: 1024 }).texture;
  pmrem.dispose();
  room.traverse((o) => { if (o instanceof THREE.Mesh) { o.geometry.dispose(); (o.material as THREE.Material).dispose(); } });
  return tex;
}

export class Stage {
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene = new THREE.Scene();
  private readonly camera = new THREE.PerspectiveCamera(26, 1, 0.05, 80);
  private readonly holder = new THREE.Group();
  private readonly shadow: THREE.Mesh<THREE.PlaneGeometry, THREE.ShaderMaterial>;
  private wanted = '';
  private readonly at = new THREE.Vector3(0, 0.9, 0);
  private readonly wantAt = new THREE.Vector3(0, 0.9, 0);
  private span = 7; private wantSpan = 5.4;
  private yaw = 0.9; private wantYaw = 0.9;
  private pitch = 0.12; private wantPitch = 0.12;
  // how much of the top and bottom of the screen the controls cover
  private covered: [number, number] = [0, 0];
  private last = 0; private frame = 0;
  private readonly still = matchMedia('(prefers-reduced-motion: reduce)');
  private readonly tidy: (() => void)[] = [];

  constructor(private readonly canvas: HTMLCanvasElement) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    this.renderer.toneMapping = THREE.NeutralToneMapping;
    this.scene.environment = bakeRoom(this.renderer);
    // the floor is a big disc that fades into the page, darker under the car and its tires
    this.shadow = new THREE.Mesh(new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2), new THREE.ShaderMaterial({
      transparent: true, depthWrite: false,
      uniforms: { box: { value: new THREE.Vector4(0, 0, 2.4, 0.95) }, axles: { value: new THREE.Vector3(1.4, -1.4, 0.85) }, tone: { value: FLOOR } },
      vertexShader: 'varying vec2 p; void main() { vec4 w = modelMatrix * vec4(position, 1.0); p = w.xz; gl_Position = projectionMatrix * viewMatrix * w; }',
      fragmentShader: `varying vec2 p; uniform vec4 box; uniform vec3 axles, tone;
        float slab(vec2 q, vec2 h, float r) { vec2 d = abs(q) - h; return length(max(d, 0.0)) + min(max(d.x, d.y), 0.0) - r; }
        void main() {
          float d = slab(p - box.xy, box.zw - 0.35, 0.3);
          float dark = 0.86 * smoothstep(0.75, -0.55, d);
          // each tire presses its own small dark patch into the floor
          for (int i = 0; i < 4; i++) {
            vec2 c = vec2(i < 2 ? axles.x : axles.y, (i == 0 || i == 2) ? axles.z : -axles.z);
            dark = max(dark, 0.95 * smoothstep(0.22, -0.05, slab(p - c, vec2(0.09, 0.11), 0.03)));
          }
          float edge = smoothstep(9.0, 2.5, length(p));
          gl_FragColor = vec4(tone * (1.0 - dark) , max(dark, 0.55 * edge));
          #include <colorspace_fragment>
        }`,
    }));
    this.shadow.scale.set(20, 1, 20);
    this.scene.add(this.shadow, this.holder);
    this.listen();
    this.frame = requestAnimationFrame(this.tick);
  }

  // puts a build in the garage. says false when a file couldn't load
  async show(build: Build): Promise<boolean> {
    const { car, wheel, paint } = paintsOf(build);
    const key = this.wanted = JSON.stringify(build);
    try {
      const [body, one] = await Promise.all([load(car.file), load(wheel.file)]);
      if (this.wanted !== key) return true;
      this.holder.clear();
      this.holder.add(body);
      for (const x of car.axles) for (const side of [1, -1]) {
        const w = one.clone();
        w.position.set(x, car.hub, car.out * side);
        // the far side is the same wheel turned around
        w.rotation.y = side > 0 ? 0 : Math.PI;
        this.holder.add(w);
      }
      if (car.spare) {
        const w = one.clone();
        w.position.set(...car.spare);
        w.rotation.y = -Math.PI / 2;
        this.holder.add(w);
      }
      for (const group of [body, one]) group.traverse((o) => { if (o instanceof THREE.Mesh) dress(o.material as THREE.MeshPhysicalMaterial, paint[o.name], o.name); });
      const box = new THREE.Box3().setFromObject(body);
      const u = this.shadow.material.uniforms;
      (u.box.value as THREE.Vector4).set((box.min.x + box.max.x) / 2, 0, (box.max.x - box.min.x) / 2, (box.max.z - box.min.z) / 2);
      (u.axles.value as THREE.Vector3).set(car.axles[0], car.axles[1], car.out);
      return true;
    } catch { return false; }
  }

  // glides to a spot. jump goes there right away
  look(v: View, jump = false) {
    this.wantAt.set(...v.at);
    this.wantSpan = v.span;
    const turn = v.yaw - this.wantYaw;
    this.wantYaw += Math.atan2(Math.sin(turn), Math.cos(turn));
    this.wantPitch = v.pitch;
    if (jump || this.still.matches) { this.at.copy(this.wantAt); this.span = this.wantSpan * (jump && !this.still.matches ? 1.25 : 1); this.yaw = this.wantYaw; this.pitch = this.wantPitch; }
  }
  turn(dx: number, dy: number) {
    this.wantYaw -= dx * 0.006;
    // never below the floor
    this.wantPitch = Math.min(1.3, Math.max(0.015, this.wantPitch + dy * 0.005));
  }
  zoom(k: number) { this.wantSpan = Math.min(9, Math.max(0.8, this.wantSpan * k)); }
  setCovered(top: number, bottom: number) { this.covered = [top, bottom]; }

  private listen() {
    const { canvas } = this;
    const on = <K extends keyof HTMLElementEventMap>(name: K, fn: (e: HTMLElementEventMap[K]) => void) => {
      canvas.addEventListener(name, fn, { passive: false });
      this.tidy.push(() => canvas.removeEventListener(name, fn));
    };
    const fingers = new Map<number, [number, number]>();
    on('pointerdown', (e) => { canvas.setPointerCapture(e.pointerId); fingers.set(e.pointerId, [e.clientX, e.clientY]); });
    on('pointermove', (e) => {
      const was = fingers.get(e.pointerId);
      if (!was) return;
      if (fingers.size === 1) this.turn(e.clientX - was[0], e.clientY - was[1]);
      else {
        // two fingers: spreading them zooms in
        const other = [...fingers].find(([id]) => id !== e.pointerId)![1];
        const a = Math.hypot(was[0] - other[0], was[1] - other[1]), b = Math.hypot(e.clientX - other[0], e.clientY - other[1]);
        if (a > 0 && b > 0) this.zoom(a / b);
      }
      fingers.set(e.pointerId, [e.clientX, e.clientY]);
    });
    for (const name of ['pointerup', 'pointercancel'] as const) on(name, (e) => fingers.delete(e.pointerId));
    on('wheel', (e) => { e.preventDefault(); this.zoom(Math.exp(e.deltaY * 0.0012)); });
    on('keydown', (e) => {
      const step = { ArrowLeft: [-30, 0], ArrowRight: [30, 0], ArrowUp: [0, -30], ArrowDown: [0, 30] }[e.key];
      if (step) this.turn(step[0], step[1]);
      else if (e.key === '+' || e.key === '=') this.zoom(0.85);
      else if (e.key === '-') this.zoom(1.18);
      else return;
      e.preventDefault();
    });
  }

  private readonly tick = (now: number) => {
    this.frame = requestAnimationFrame(this.tick);
    const dt = Math.min(0.1, (now - this.last) / 1000);
    this.last = now;
    const { canvas, camera, renderer } = this, w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    const dots = Math.min(devicePixelRatio, 2);
    if (canvas.width !== Math.floor(w * dots) || canvas.height !== Math.floor(h * dots)) { renderer.setPixelRatio(dots); renderer.setSize(w, h, false); }
    const k = this.still.matches ? 1 : 1 - Math.exp(-dt / 0.16);
    this.at.lerp(this.wantAt, k);
    this.span += (this.wantSpan - this.span) * k;
    this.yaw += (this.wantYaw - this.yaw) * k;
    this.pitch += (this.wantPitch - this.pitch) * k;
    const [top, bottom] = this.covered, aspect = w / h, high = 1 - top - bottom;
    // far enough back that the view fits the part of the screen nothing covers
    const d = this.span / 2 / Math.tan((camera.fov * Math.PI) / 360) / Math.min(aspect, high * 2.1);
    camera.position.set(this.at.x + Math.sin(this.yaw) * Math.cos(this.pitch) * d, Math.max(0.12, this.at.y + Math.sin(this.pitch) * d), this.at.z + Math.cos(this.yaw) * Math.cos(this.pitch) * d);
    camera.lookAt(this.at);
    camera.aspect = aspect;
    camera.setViewOffset(1000 * aspect, 1000, 0, (bottom - top) * 500, 1000 * aspect, 1000);
    renderer.render(this.scene, camera);
  };

  dispose() {
    cancelAnimationFrame(this.frame);
    for (const f of this.tidy) f();
    this.scene.environment?.dispose();
    this.renderer.dispose();
  }
}

function dress(m: THREE.MeshPhysicalMaterial, p: Paint | undefined, name: string) {
  const [color, rough, metal, coat = 0] = p ?? ['#808080', 0.5, 0];
  m.color.set(color);
  m.roughness = rough;
  m.metalness = metal;
  m.clearcoat = coat;
  m.clearcoatRoughness = 0.025;
  // plain paint only shines through its clear coat, so the color stays deep
  m.specularIntensity = coat && !metal ? 0.2 : 1;
  if (name === 'lamp') { m.emissive.set('#ffffff'); m.emissiveIntensity = 1.4; }
  if (name === 'red') { m.emissive.set('#5a0008'); m.emissiveIntensity = 0.7; }
}
