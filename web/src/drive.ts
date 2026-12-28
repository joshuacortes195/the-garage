import * as THREE from 'three';
import { Beams, Smoke, Sparks } from './air.ts';

// the way in, as a short film in the same shop with its lights down: a wheel spinning over a red hot brake, the pipes shaking,
// across the top of the engine, the pistons firing, then straight back out through the cabin and the windshield

// when each shot starts, in seconds
export const PIPES = 2.1, BAY = 3.4, PISTONS = 5.2, OUT = 7.3, LANDED = 10.6;
// when the lights come up and when the controls may show
export const LIGHTS = 8.5;
// the ray traced film melts into the live one here, while both look at the same spot
export const MELT = 8.7;
export const ENGINE = ['flat6-block', 'flat6-top', 'flat6-crank', 'flat6-piston', 'flat6-rod'] as const;

// the same numbers the engine was carved with, in metres
const Y = 0.4, THROW = 0.0405, ROD = 0.14, DECK = 0.214, MID = -1.695;
const RIGHT = [-1.56, -1.678, -1.796], LEFT = [-1.594, -1.712, -1.83];
const ANGLES = [0, (2 * Math.PI) / 3, (4 * Math.PI) / 3];

const smooth = (a: number, b: number, v: number) => { const k = Math.min(1, Math.max(0, (v - a) / (b - a))); return k * k * (3 - 2 * k); };
const mix = (a: number, b: number, k: number) => a + (b - a) * k;

// where a piston's pin is along its cylinder, and how far its rod leans, for a crank angle
export function slide(turn: number): { pin: number; lean: number } {
  return { pin: THROW * Math.sin(turn) + Math.sqrt(ROD ** 2 - (THROW * Math.cos(turn)) ** 2), lean: Math.asin((THROW * Math.cos(turn)) / ROD) };
}
// how bright a cylinder burns: it lights right after its piston reaches the top, on every other turn
export function burn(turn: number, late: boolean): number {
  const since = (((turn - Math.PI / 2 + (late ? 2 * Math.PI : 0)) % (4 * Math.PI)) + 4 * Math.PI) % (4 * Math.PI);
  return since < 2.4 ? Math.exp(-since * 1.9) : 0;
}

type Cylinder = { piston: THREE.Object3D; rod: THREE.Object3D; fire: THREE.Mesh<THREE.BufferGeometry, THREE.ShaderMaterial>; at: number; late: boolean };
type Pose = { at: THREE.Vector3; to: THREE.Vector3; fov: number };

// a soft ball of flame
const flame = () => new THREE.ShaderMaterial({
  transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, uniforms: { heat: { value: 0 } },
  vertexShader: 'varying vec3 n, v; void main() { vec4 q = modelViewMatrix * vec4(position, 1.0); n = normalize(normalMatrix * normal); v = normalize(-q.xyz); gl_Position = projectionMatrix * q; }',
  fragmentShader: 'uniform float heat; varying vec3 n, v; void main() { float f = pow(max(dot(normalize(n), normalize(v)), 0.0), 3.4); gl_FragColor = vec4(mix(vec3(1.0, 0.22, 0.03), vec3(1.0, 0.86, 0.55), f * heat) * f * heat * 1.5, 1.0); }',
});

export class Drive {
  readonly group = new THREE.Group();
  private readonly crank = new THREE.Group();
  private readonly cylinders: Cylinder[] = [];
  private readonly top: THREE.Object3D;
  private readonly glow = new THREE.PointLight('#ff5a1a', 0, 1.6, 2);
  private readonly spark = new THREE.PointLight('#ff8a3a', 0, 1.4, 2);
  private readonly cabin = new THREE.PointLight('#fff1dc', 0, 3, 1.4);
  // what's in the air: sparks off the brake, tire smoke and the headlights' beams
  private readonly sparks = new Sparks(); private readonly smoke = new Smoke(); private readonly beams = new Beams();
  private readonly puffs: THREE.Mesh<THREE.BufferGeometry, THREE.ShaderMaterial>[] = [];
  // takes the lid off: only what's both high up and at the back gets cut away
  private readonly planes = [new THREE.Plane(new THREE.Vector3(0, -1, 0), 99), new THREE.Plane(new THREE.Vector3(1, 0, 0), 1.42)];
  private turn = 0; private roll = 0; private last = 0;

  constructor([block, top, crank, piston, rod]: THREE.Group[], private readonly car: THREE.Group, private readonly wheels: readonly THREE.Object3D[]) {
    this.top = top;
    this.crank.add(crank);
    this.crank.position.set(MID, Y, 0);
    this.group.add(block, top, this.crank);
    const ball = new THREE.SphereGeometry(1, 24, 16);
    // three on each side. the left bank is the right one turned over, so both sides run on the same sums
    for (const [way, spots] of [[1, RIGHT], [-1, LEFT]] as const) spots.forEach((x, i) => {
      const bank = new THREE.Group(), p = piston.clone(), r = rod.clone(), fire = new THREE.Mesh(ball, flame());
      bank.position.set(x, Y, 0);
      bank.rotation.x = way > 0 ? 0 : Math.PI;
      fire.position.z = DECK + 0.008; fire.scale.set(0.046, 0.046, 0.03);
      bank.add(p, r, fire);
      this.group.add(bank);
      this.cylinders.push({ piston: p, rod: r, fire, at: ANGLES[i], late: way < 0 });
    });
    for (const z of [0.546, 0.634]) {
      const puff = new THREE.Mesh(ball, flame());
      puff.position.set(-2.15, 0.352, z);
      this.puffs.push(puff);
      this.group.add(puff);
    }
    this.cabin.position.set(-0.1, 1.17, 0);
    this.group.add(this.glow, this.spark, this.cabin, this.sparks.points, this.smoke.points, this.beams.group);
    // the cut is there the whole time and only moves, so nothing has to be rebuilt halfway through
    for (const g of [car, ...wheels]) g.traverse((o) => { if (o instanceof THREE.Mesh) { o.material.clippingPlanes = this.planes; o.material.clipIntersection = true; } });
  }

  // sets everything for a moment, and says where the camera is. home is where the page itself wants it
  play(t: number, home: Pose): Pose {
    const dt = Math.min(0.05, Math.max(0, t - this.last)), { car, wheels } = this;
    this.last = t;
    const inside = t >= BAY && t < OUT + 0.62;
    // the engine only exists while you're looking at it
    for (const o of this.group.children) if (!(o instanceof THREE.PointLight)) o.visible = this.puffs.includes(o as never) ? t > PIPES && t < BAY : inside;
    this.top.visible = t >= BAY && t < PISTONS;
    const hub = this.wheels[0]?.position;
    this.sparks.points.visible = t < PIPES; this.sparks.at(t, hub?.x ?? 1.2, hub?.y ?? 0.36, 0.8);
    this.smoke.points.visible = t < BAY; this.smoke.at(t, t < PIPES ? 0 : 1);
    this.beams.group.visible = t > LIGHTS - 0.3; this.beams.at(t, smooth(LIGHTS - 0.2, LIGHTS + 0.5, t) * (1 - smooth(LANDED - 1.0, LANDED - 0.05, t)));
    this.planes[0].constant = inside ? 0.7 : 99;
    for (const o of car.children) if (o.name === 'dark') o.visible = !inside;

    // wheels speed up, and the discs glow hotter with them. the calipers stay put
    const speed = t < PIPES ? mix(4, 15, smooth(0, 1.6, t)) : t < OUT ? 15 : 15 * (1 - smooth(OUT, OUT + 0.8, t));
    this.roll += speed * dt;
    const heat = t < BAY ? 0.55 + 0.45 * smooth(0.1, 1.5, t) + 0.05 * Math.sin(t * 9) : 1 - smooth(OUT, LANDED, t);
    for (const w of wheels) for (const o of w.children) {
      if (o.name !== 'caliper') o.rotation.z = -this.roll * Math.cos(w.rotation.y);
      if (o.name === 'disc') { const m = (o as THREE.Mesh).material as THREE.MeshStandardMaterial; m.emissive.set('#ff2400'); m.emissiveIntensity = 0.62 * heat * heat; }
    }

    // the pipes rattle against the car, which shakes a little itself
    const rev = t < PIPES ? 0.3 : t < BAY ? 1 : t < OUT ? 0.4 : 0.4 * (1 - smooth(OUT, OUT + 1, t));
    const buzz = (f: number, p: number) => Math.sin(t * f + p) * 0.6 + Math.sin(t * f * 1.37 + p * 2.1) * 0.4;
    for (const o of car.children) if (o.name === 'pipe') o.position.set(0.0022 * rev * buzz(171, 1), 0.0036 * rev * buzz(187, 0), 0.0030 * rev * buzz(149, 2));
    car.position.y = 0.0009 * rev * buzz(113, 0.4);
    const pop = Math.max(...[2.45, 2.72, 3.02].map((s) => (t > s ? Math.exp(-(t - s) * 13) : 0)));
    this.puffs.forEach((p, i) => { p.material.uniforms.heat.value = pop * (0.8 + 0.2 * Math.sin(t * 90 + i * 2)); p.scale.set(0.05 + 0.10 * pop, 0.026 + 0.014 * pop, 0.026 + 0.014 * pop); p.position.x = -2.14 - 0.07 * pop; });

    // the crank drives everything else
    this.turn += dt * (t < PISTONS ? 20 : mix(9, 22, smooth(PISTONS, OUT, t)));
    this.crank.rotation.x = this.turn;
    let brightest = 0, where = 0;
    for (const c of this.cylinders) {
      const { pin, lean } = slide(this.turn + c.at), b = burn(this.turn + c.at, c.late), a = this.turn + c.at;
      c.piston.position.z = pin;
      c.rod.position.set(0, THROW * Math.cos(a), THROW * Math.sin(a));
      c.rod.rotation.x = lean;
      c.fire.material.uniforms.heat.value = b;
      // the fire fills the room the piston leaves behind it
      const room = DECK + 0.02 - (pin + 0.032);
      c.fire.position.z = DECK + 0.02 - room * 0.5;
      c.fire.scale.z = Math.max(0.012, room * 0.62);
      if (b > brightest) { brightest = b; where = (c.late ? -1 : 1) * DECK; }
    }

    // two small lights: hot metal, and whatever is burning
    if (t < PIPES) { this.glow.position.set(wheels[0]?.position.x ?? 1.2, 0.36, 0.62); this.glow.intensity = 1.5 * heat; }
    else if (t < BAY) { this.glow.position.set(-2.26, 0.36, 0.59); this.glow.intensity = 1.4 * pop; }
    else { this.glow.position.set(-1.9, 0.5, 0.45); this.glow.intensity = inside ? 0.5 : 0; }
    this.spark.position.set(-1.7, Y + 0.09, where); this.spark.intensity = t >= PISTONS && inside ? 1.6 * brightest : 0;

    // the roof light, on while you pass under it
    this.cabin.intensity = 15 * smooth(OUT + 0.1, OUT + 0.5, t) * (1 - smooth(LANDED - 1.4, LANDED - 0.4, t));

    return this.camera(t, home, rev, buzz);
  }

  private camera(t: number, home: Pose, rev: number, buzz: (f: number, p: number) => number): Pose {
    const v = (x: number, y: number, z: number) => new THREE.Vector3(x, y, z), at = v(0, 0, 0), to = v(0, 0, 0);
    let fov = 30;
    const move = (k: number, a: THREE.Vector3, b: THREE.Vector3, c: THREE.Vector3, d: THREE.Vector3) => { at.lerpVectors(a, b, k); to.lerpVectors(c, d, k); };
    if (t < PIPES) move(smooth(-0.6, PIPES + 0.6, t), v(1.78, 0.52, 1.74), v(1.5, 0.4, 1.62), v(1.2, 0.36, 0.8), v(1.17, 0.35, 0.8));
    else if (t < BAY) {
      move((t - PIPES) / (BAY - PIPES), v(-2.92, 0.5, 1.02), v(-2.78, 0.42, 0.92), v(-2.12, 0.36, 0.55), v(-2.12, 0.355, 0.57));
      fov = 27;
    } else if (t < PISTONS) {
      move(smooth(BAY - 0.3, PISTONS + 0.2, t), v(-2.42, 1.5, -0.86), v(-1.62, 1.42, 0.62), v(-1.8, 0.56, -0.08), v(-1.72, 0.54, 0.02));
      fov = 44;
    } else if (t < OUT) { move(smooth(PISTONS - 0.6, OUT + 0.4, t), v(-1.36, 0.92, 0.3), v(-1.3, 0.84, 0.02), v(-1.7, 0.4, 0.06), v(-1.71, 0.41, 0)); fov = 46; }
    else {
      // one move: back between the seats, out through the glass, and around to where the page wants to be
      const k = Math.min(1, (t - OUT) / (LANDED - OUT)), s = k < 0.5 ? 2.4 * k ** 1.7 / (2.4 * 0.5 ** 1.7) * 0.5 : k, path = new THREE.CatmullRomCurve3([v(-1.3, 0.84, 0.02), v(-0.92, 0.99, 0), v(-0.2, 0.95, 0), v(0.62, 0.95, 0), v(1.9, 1.12, 0.06), v(4.0, 0.98, 0.9), home.at.clone()], false, 'centripetal');
      const land = 1 - (1 - s) ** 1.5;
      at.copy(path.getPoint(land));
      to.lerpVectors(v(-1.71, 0.5, 0), home.to, smooth(0.25, 0.95, land));
      to.y += 0.34 * Math.sin(Math.PI * Math.min(1, land * 1.9)) * (land < 0.53 ? 1 : 0);
      fov = mix(mix(46, 58, smooth(0, 0.25, land)), home.fov, smooth(0.35, 1, land));
    }
    // hand held, and shaken by the engine
    const jolt = 0.0016 * rev * (t < PIPES ? 0.6 : 1);
    at.x += jolt * buzz(97, 3); at.y += jolt * buzz(121, 5);
    return { at, to, fov };
  }

  // how bright the shop is
  lights(t: number): number { return t < PIPES ? 0.24 : t < BAY ? 0.42 : Math.max(0.62, smooth(LIGHTS, LANDED - 0.5, t)); }
  // the walls stay darker than the car, so the car stands out until the lights come on
  walls(t: number): number { return 0.05 + 0.95 * smooth(LIGHTS, LANDED - 0.3, t); }

  // puts the car back the way it was
  done() {
    this.group.removeFromParent();
    for (const a of [this.sparks, this.smoke, this.beams]) a.dispose();
    this.planes[0].constant = 99;
    this.car.position.y = 0;
    for (const o of this.car.children) { if (o.name === 'dark') o.visible = true; if (o.name === 'pipe') o.position.set(0, 0, 0); }
    for (const w of this.wheels) for (const o of w.children) { o.rotation.z = 0; if (o.name === 'disc') ((o as THREE.Mesh).material as THREE.MeshStandardMaterial).emissiveIntensity = 0; }
  }
}
