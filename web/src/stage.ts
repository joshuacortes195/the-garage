import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { PAINT, STUFF, paintsOf, picksOf, type Build, type Paint, type View } from './catalog.ts';
import { BAY, Drive, ENGINE, LANDED, LIGHTS, MELT, OUT, PIPES, PISTONS } from './drive.ts';
import { Film } from './film.ts';
import { Floor } from './floor.ts';
import { ended, frame, step } from './loading.ts';
import { openRoom, type Room } from './room.ts';
import { made, plateWords, tireWords } from './surface.ts';

// the garage: a real shop around one car, and a camera that glides around it

const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
const files = new Map<string, Promise<THREE.Group>>();
// each file loads once. a failed one is forgotten so it can be tried again
function load(name: string): Promise<THREE.Group> {
  let found = files.get(name);
  if (!found) {
    step(name, 0);
    found = loader.loadAsync(`./models/${name}.glb`, (e) => step(name, e.loaded, e.total)).then(({ scene }) => {
      ended(name);
      const done = new THREE.Group(), parts: THREE.Mesh[] = [];
      scene.updateMatrixWorld(true);
      scene.traverse((o) => { if (o instanceof THREE.Mesh) parts.push(o); });
      for (const o of parts) {
        // the part's name rides on its material
        // ones you can swap have their spot in front, like hood:paint
        const [part, spot = ''] = (o.material as THREE.Material).name.split(':').reverse(), stuff = STUFF[part] ?? 'plain';
        const look: Look = { flake: { value: 0 }, tint: { value: part === 'cover' ? 0.03 : part === 'beam' ? 0.16 : 0.3 }, ring: { value: new THREE.Vector2(0.2, 0.35) }, words: { value: new THREE.Texture() } };
        const m = new THREE.Mesh(metres(o.geometry, o.matrixWorld), made(stuff, look));
        m.userData.look = look;
        m.name = part;
        m.userData.spot = spot;
        if (stuff === 'glass' || stuff === 'ribbed') m.renderOrder = 2;
        done.add(m);
      }
      return done;
    });
    found.catch(() => files.delete(name));
    files.set(name, found);
  }
  return found;
}

// spots come packed small. this puts them back in real metres, so grain and flakes come out the right size
function metres(from: THREE.BufferGeometry, by: THREE.Matrix4): THREE.BufferGeometry {
  const old = from.attributes.position, spots = new Float32Array(old.count * 3), v = new THREE.Vector3();
  for (let i = 0; i < old.count; i++) v.fromBufferAttribute(old, i).applyMatrix4(by).toArray(spots, i * 3);
  const g = from.clone();
  g.setAttribute('position', new THREE.BufferAttribute(spots, 3));
  g.computeBoundingBox(); g.computeBoundingSphere();
  return g;
}
// the soft shadow under each car, worked out ahead of time. it covers this much floor
const SHADE = [0, 0, 3.6, 2.2] as const;
// the normal lens, and the furthest the camera can stand without backing through a wall
const LENS = 26, FAR = 8.6;

// how many pictures go into a view that holds still
const STACK = 16;

export class Stage {
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene = new THREE.Scene();
  private readonly camera = new THREE.PerspectiveCamera(LENS, 1, 0.05, 80);
  private readonly holder = new THREE.Group();
  private readonly room: Promise<Room>;
  private dome: Room['dome'] | null = null;
  private readonly shades = new Map<string, THREE.Texture>();
  private readonly words = new Map<string, THREE.Texture>();
  private wanted = '';
  private readonly at = new THREE.Vector3(0, 0.9, 0);
  private readonly wantAt = new THREE.Vector3(0, 0.9, 0);
  private span = 7; private wantSpan = 5.4;
  private yaw = 0.9; private wantYaw = 0.9;
  private pitch = 0.12; private wantPitch = 0.12;
  // how much of the right, top and bottom of the screen the controls cover
  private covered: [number, number, number] = [0, 0, 0];
  // the way in: the engine on its way, the film, and how far into it we are
  private engine: Promise<THREE.Group[]> | null = null; private film: Drive | null = null; private time = 0; private rolling = false; private paused = false; private reel: HTMLVideoElement | null = null; private wheels: THREE.Object3D[] = [];
  private last = 0; private frame = 0;
  // the film everything is drawn on, the mirror in the floor, and what the camera saw last frame, for motion blur
  private readonly shots: Film; private readonly floor = new Floor();
  private readonly was = new THREE.Matrix4(); private fresh = true; private cutAt = -1; private beat = false;
  // frames still to draw before it can rest, and how sharp it draws while moving
  private wake = 9; private held = 0; private sharp = 1; private slow = 0; private size = '';
  private readonly still = matchMedia('(prefers-reduced-motion: reduce)');
  private readonly tidy: (() => void)[] = [];

  constructor(private readonly canvas: HTMLCanvasElement) {
    this.renderer = new THREE.WebGLRenderer({ canvas });
    this.renderer.toneMapping = THREE.NoToneMapping;
    this.shots = new Film(this.renderer);
    this.renderer.localClippingEnabled = true;
    this.scene.add(this.holder);
    this.room = openRoom(this.renderer).then((r) => { this.scene.environment = r.light; this.dome = r.dome; this.scene.add(r.dome); this.wake = 9; return r; });
    this.room.catch(() => {});
    this.listen();
    this.frame = requestAnimationFrame(this.tick);
  }

  // puts a build in the garage. says false when a file couldn't load
  async show(build: Build): Promise<boolean> {
    const { car, wheel, paint } = paintsOf(build);
    const key = this.wanted = JSON.stringify(build), picks = picksOf(car, build.fit);
    try {
      const [body, one, shade, room, ...extra] = await Promise.all([load(car.file), load(wheel.file), this.shade(car.file), this.room, ...picks.flatMap((p) => (p.file ? [load(p.file)] : []))]);
      if (this.wanted !== key) return true;
      this.holder.clear();
      this.floor.stale();
      this.wheels = [];
      this.wake = 9;
      this.holder.add(body, ...extra);
      // the factory part steps aside when something else is in its spot
      const taken = (car.kit ?? []).filter((s, i) => picks[i] !== s.picks[0]).map((s) => s.id);
      for (const o of body.children) o.visible = !taken.includes(o.userData.spot as string);
      for (const x of car.axles) for (const side of [1, -1]) {
        const w = one.clone();
        w.position.set(x, car.hub, car.out * side);
        // some cars have smaller wheels in front
        if (car.front && x > 0) { w.position.y = car.front.hub; w.scale.setScalar(car.front.size); }
        // the far side is the same wheel turned around
        w.rotation.y = side > 0 ? 0 : Math.PI;
        this.holder.add(w);
        this.wheels.push(w);
      }
      if (car.spare) {
        const w = one.clone();
        w.position.set(...car.spare);
        w.rotation.y = -Math.PI / 2;
        this.holder.add(w);
      }
      for (const group of [body, one, ...extra]) for (const o of group.children) dress(o as THREE.Mesh, paint[o.name]);
      // the size on the side of the tire, stretched between the rim and the tread
      for (const o of one.children) if (o.name === 'tire') {
        const u = lookOf(o), g = (o as THREE.Mesh).geometry.boundingBox!;
        if (!this.words.has(car.tire)) this.words.set(car.tire, tireWords(car.tire));
        u.words!.value = this.words.get(car.tire)!;
        u.ring!.value.set(car.bead, g.max.x);
      }
      // its word goes on both plates, wherever they sit
      for (const o of body.children) if (o.name === 'plate') {
        const u = lookOf(o), p = (o as THREE.Mesh).geometry.attributes.position, tall = [9, -9, 9, -9];
        for (let i = 0; i < p.count; i++) { const k = p.getX(i) > 0 ? 0 : 2, y = p.getY(i); tall[k] = Math.min(tall[k], y); tall[k + 1] = Math.max(tall[k + 1], y); }
        if (!this.words.has(car.plate)) this.words.set(car.plate, plateWords(car.plate));
        u.words!.value = this.words.get(car.plate)!;
        u.ring!.value.set((tall[0] + tall[1]) / 2, (tall[2] + tall[3]) / 2);
      }
      const u = room.dome.material.uniforms;
      u.shade.value = shade; u.shaded.value = 1;
      u.box.value.set(...SHADE);
      // the first car also gets its engine, when the film is on
      if (this.engine && !this.film) {
        const coming = this.engine, parts = await coming;
        if ((this.engine as unknown) === coming && this.wanted === key) {
          for (const p of parts) for (const o of p.children) dress(o as THREE.Mesh, PAINT[o.name]);
          this.film = new Drive(parts, body, this.wheels);
          this.scene.add(this.film.group);
          await this.renderer.compileAsync(this.scene, this.camera);
        }
      }
      return true;
    } catch { return false; }
  }

  private async shade(name: string): Promise<THREE.Texture> {
    const t = this.shades.get(name) ?? await new THREE.TextureLoader().loadAsync(`./models/${name}-shade.png`);
    t.flipY = false;
    this.shades.set(name, t);
    return t;
  }

  // the film: load its engine, roll it once everything is here, and cut to the page at any moment
  load() { this.engine = Promise.all(ENGINE.map(load)); this.engine.catch(() => { this.engine = null; }); }
  // draws one picture of every shot behind the loading screen, so the graphics card has it all ready.
  // the first time something is drawn is always slow, and this way nobody sees it
  async warm(film: boolean): Promise<void> {
    const spots = film && this.film ? [0.6, PIPES + 0.3, BAY + 0.3, BAY + 1, PISTONS + 0.3, PISTONS + 1.2, OUT + 0.3, OUT + 0.9, LIGHTS + 0.4, LANDED - 0.6] : [];
    step('warm', 0, 8e5);
    const start = performance.now();
    for (const [i, t] of spots.entries()) { this.rolling = true; this.time = t; await frame(); await frame(); step('warm', (6e5 * (i + 1)) / spots.length, 8e5); }
    // then the busiest shot a few more times, with fewer dots until this machine keeps up
    for (let i = 0; i < 4 && spots.length; i++) {
      const from = performance.now();
      for (let k = 0; k < 4; k++) { this.time = LIGHTS + 0.4; await frame(); }
      this.settle();
      if ((performance.now() - from) / 4 < 24 || this.sharp <= 0.5) break;
      this.sharp -= 0.125;
    }
    this.rolling = false;
    if (this.dome) this.dome.material.uniforms.lit.value = 1;
    this.scene.environmentIntensity = 1;
    // the page after the film has fewer lights, which makes every shader a different one, so that gets drawn too
    if (this.film) this.film.group.visible = false;
    // then it waits for a few smooth frames in a row, but not forever
    this.wake = 2; this.fresh = true;
    for (let good = 0, was = performance.now(); (good < 5 || this.held < 3) && performance.now() - start < 6000;) { await frame(); const now = performance.now(); good = now - was < 60 ? good + 1 : 0; was = now; }
    this.settle();
    if (this.film) this.film.group.visible = true;
    // the film starts on a card with nothing else left to do
    this.paused = spots.length > 0;
    ended('warm');
  }
  // waits until the graphics card has drawn everything it was handed. asking it for one dot does that
  private settle() { const gl = this.renderer.getContext(); gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4)); }
  // with a reel, the ray traced film plays on top and the live one only joins in for the end
  roll(reel: HTMLVideoElement | null) { this.time = 0; this.paused = false; this.reel = reel; this.rolling = !!this.film; return this.rolling; }
  cut() { this.paused = false; this.film?.done(); this.film = null; this.engine = null; this.reel = null; this.rolling = false; this.wake = 9; if (this.dome) this.dome.material.uniforms.lit.value = 1; this.scene.environmentIntensity = 1; }
  // glides to a spot. jump goes there right away, and wakes the picture up since nothing is left to glide
  look(v: View, jump = false) {
    this.wantAt.set(...v.at);
    this.wantSpan = v.span;
    const turn = v.yaw - this.wantYaw;
    this.wantYaw += Math.atan2(Math.sin(turn), Math.cos(turn));
    this.wantPitch = v.pitch;
    if (jump || this.still.matches) { this.at.copy(this.wantAt); this.span = this.wantSpan * (jump && !this.still.matches ? 1.25 : 1); this.yaw = this.wantYaw; this.pitch = this.wantPitch; this.wake = 3; }
  }
  turn(dx: number, dy: number) {
    this.wantYaw -= dx * 0.006;
    // never below the floor
    this.wantPitch = Math.min(1.3, Math.max(0.015, this.wantPitch + dy * 0.005));
  }
  zoom(k: number) { this.wantSpan = Math.min(9, Math.max(0.8, this.wantSpan * k)); }
  setCovered(right: number, top: number, bottom: number) { this.covered = [right, top, bottom]; this.wake = 9; }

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
    if (!w || !h || this.paused) return;
    if (this.reel) {
      // nothing to draw while the reel covers it
      if (this.rolling && this.reel.currentTime < MELT - 0.35) return;
      if (!this.time) this.fresh = true;
    }
    // still gliding, or something just changed. otherwise the picture on screen is already right
    const far = Math.abs(this.wantYaw - this.yaw) + Math.abs(this.wantPitch - this.pitch) + Math.abs(this.wantSpan - this.span) + this.at.distanceTo(this.wantAt), moving = far > 0.0012 || (this.rolling && !!this.film);
    if (moving) {
      this.wake = 3; this.held = 0;
      // a slow machine draws fewer dots while things move
      this.slow = dt > 0.026 ? this.slow + 1 : Math.max(0, this.slow - 1);
      if (this.slow > 8 && this.sharp > 0.5) { this.sharp -= 0.125; this.slow = 0; }
    } else this.slow = 0;
    const full = Math.min(devicePixelRatio, 2), dots = full, size = `${w} ${h} ${dots}`;
    if (size !== this.size) { this.size = size; this.wake = Math.max(this.wake, 1); renderer.setPixelRatio(dots); renderer.setSize(w, h, false); }
    // once it rests, a stack of pictures, each moved by part of a dot, melts into one with clean edges
    const calm = this.wake <= 0;
    if (calm && this.held >= STACK) return;
    if (!calm) { this.wake--; this.held = 0; }
    const k = this.still.matches || !moving ? 1 : 1 - Math.exp(-dt / 0.16);
    this.at.lerp(this.wantAt, k);
    this.span += (this.wantSpan - this.span) * k;
    this.yaw += (this.wantYaw - this.yaw) * k;
    this.pitch += (this.wantPitch - this.pitch) * k;
    const [right, top, bottom] = this.covered, aspect = w / h, high = 1 - top - bottom;
    // far enough back that the view fits the part of the screen nothing covers. when the walls are in the way, a wider lens does the rest
    const need = this.span / 2 / Math.max(0.2, Math.min(aspect * (1 - right), high * 2.4));
    const d = Math.min(FAR, need / Math.tan((LENS * Math.PI) / 360));
    camera.fov = (Math.atan(need / d) * 360) / Math.PI;
    camera.position.set(this.at.x + Math.sin(this.yaw) * Math.cos(this.pitch) * d, Math.max(0.12, this.at.y + Math.sin(this.pitch) * d), this.at.z + Math.cos(this.yaw) * Math.cos(this.pitch) * d);
    camera.lookAt(this.at);
    camera.aspect = aspect;
    const nudge = (b: number) => { let f = 1, r = 0, i = this.held + 1; while (i > 0) { f /= b; r += f * (i % b); i = Math.floor(i / b); } return calm ? ((r - 0.5) * 1000) / canvas.height : 0; };
    camera.setViewOffset(1000 * aspect, 1000, right * 500 * aspect + nudge(2), (bottom - top) * 500 + nudge(3), 1000 * aspect, 1000);
    if (this.film && this.rolling) {
      this.wake = 9;
      // in step with the reel as long as there is one
      this.time = this.reel && !this.reel.ended ? this.reel.currentTime : this.time + dt;
      const pose = this.film.play(this.time, { at: camera.position.clone(), to: this.at.clone(), fov: camera.fov }), lit = this.film.lights(this.time), shift = Math.max(0, (this.time - LANDED + 1) / 1);
      camera.position.copy(pose.at); camera.lookAt(pose.to); camera.fov = pose.fov;
      camera.near = this.time < LANDED - 1 ? 0.02 : 0.05;
      const slide = Math.min(1, shift) ** 2 * (3 - 2 * Math.min(1, shift));
      camera.setViewOffset(1000 * aspect, 1000, right * 500 * aspect * slide, (bottom - top) * 500 * slide, 1000 * aspect, 1000);
      this.scene.environmentIntensity = lit;
      if (this.dome) this.dome.material.uniforms.lit.value = this.film.walls(this.time);
      if (this.time > LANDED) this.cut();
    }
    if (this.dome) this.dome.material.uniforms.pixel.value = (camera.fov * Math.PI) / 180 / canvas.height;
    camera.updateMatrixWorld(); camera.updateProjectionMatrix();
    // only so many dots per frame while things move, all of them once it rests
    const small = moving ? Math.min(1, Math.sqrt((1.15e6 * this.sharp) / (canvas.width * canvas.height))) : 1;
    const { shots } = this, W = Math.round(canvas.width * small), H = Math.round(canvas.height * small), shown = this.film && this.rolling;
    // under the lid and in the cabin the floor is out of sight, so its mirror can wait
    // and while turning it's drawn every other frame, which nobody can see in a blurry floor
    this.beat = !this.beat;
    if (this.dome && (!moving || this.beat || this.fresh) && !(shown && this.time > BAY && this.time < OUT + 1)) this.floor.reflect(renderer, this.scene, camera, W, H, this.dome, !!shown, shown ? this.film!.group : null);
    shots.fit(W, H);
    renderer.setRenderTarget(shots.shot); renderer.clear(); renderer.render(this.scene, camera);
    // how the view moved since the last frame. a hard cut has no smear
    const now_ = camera.projectionMatrix.clone().multiply(camera.matrixWorldInverse), shot = shown ? [PIPES, BAY, PISTONS].filter((s) => this.time >= s).length : -1;
    if (this.fresh || (shot !== this.cutAt && this.cutAt >= 0 && shot >= 0)) { this.was.copy(now_); this.fresh = false; }
    this.cutAt = shot;
    // the walls are about this far away, which is all their blur needs
    const p = camera.projectionMatrix.elements, away = 7, flat = new THREE.Matrix4().set(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, (-p[10] * away + p[14]) / away, 0, 0, 0, 1);
    const move = this.was.clone().multiply(now_.clone().invert());
    shots.finish({ was: move, back: move.clone().multiply(flat) }, this.still.matches || !moving ? 0 : 0.55 * Math.min(1, 16.7 / Math.max(1, dt * 1000)), now / 1000, 1.85, calm ? this.held++ : -1);
    this.was.copy(now_);
  };

  dispose() {
    cancelAnimationFrame(this.frame);
    for (const f of this.tidy) f();
    void this.room.then((r) => r.dispose(), () => {});
    for (const t of [...this.shades.values(), ...this.words.values()]) t.dispose();
    this.shots.dispose(); this.floor.dispose();
    this.renderer.dispose();
  }
}

type Look = Parameters<typeof made>[1];
const lookOf = (o: THREE.Object3D) => (o as THREE.Mesh).userData.look as Look;
function dress(o: THREE.Mesh, p: Paint | undefined) {
  const m = o.material as THREE.MeshPhysicalMaterial, name = o.name;
  const [color, rough, metal, coat = 0] = p ?? ['#808080', 0.5, 0];
  m.color.set(color);
  m.roughness = rough;
  m.metalness = metal;
  m.clearcoat = coat;
  m.clearcoatRoughness = 0.02;
  lookOf(o).flake.value = metal > 0.3 && metal < 0.9 ? 1 : 0;
  // plain paint only shines through its clear coat, so the color stays deep
  m.specularIntensity = coat && !metal ? 0.2 : 1;
  if (name === 'lamp') { m.emissive.set('#ffffff'); m.emissiveIntensity = 0.5; }
  if (name === 'led') { m.emissive.set('#e8f1ff'); m.emissiveIntensity = 5; }
  if (name === 'gauge') { m.emissive.set('#c9d6e6'); m.emissiveIntensity = 0.12; }
  if (name === 'screen') { m.emissive.set('#3b6ea8'); m.emissiveIntensity = 0.35; }
  if (name === 'red') { m.emissive.set('#ff0008'); m.emissiveIntensity = 0.8; }
}
