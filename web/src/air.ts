import * as THREE from 'three';

// things in the air during the film. every spot is worked out from the clock, so any moment can be drawn on its own

const points = (count: number, uniforms: Record<string, THREE.IUniform>, vertexShader: string, fragmentShader: string, more: THREE.ShaderMaterialParameters = {}) => {
  const seeds = new Float32Array(count * 4).map(() => Math.random()), g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(count * 3), 3)).setAttribute('seed', new THREE.BufferAttribute(seeds, 4));
  const p = new THREE.Points(g, new THREE.ShaderMaterial({ uniforms, vertexShader, fragmentShader, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, ...more }));
  p.frustumCulled = false; p.renderOrder = 4;
  return p;
};
const free = (p: THREE.Points) => { p.geometry.dispose(); (p.material as THREE.Material).dispose(); };

// hot bits thrown off the brake, falling and cooling
export class Sparks {
  private readonly u = { clock: { value: 0 }, hub: { value: new THREE.Vector3() } };
  readonly points = points(150, this.u, `attribute vec4 seed; uniform float clock; uniform vec3 hub; varying float hot;
    void main() {
      float life = 0.35 + seed.x * 0.5, t = mod(clock + seed.y * 7.0, life + seed.z * 0.5), a = seed.w * 6.283, r = 0.19;
      vec3 p = hub + vec3(cos(a) * r, sin(a) * r, 0.0), v = vec3(-sin(a) * 1.5, cos(a) * 1.5 + 0.3, 0.35 + seed.z * 0.9);
      p += v * t * (0.6 + seed.y); p.y = max(p.y - 3.2 * t * t, 0.004);
      hot = t < life ? pow(1.0 - t / life, 1.5) * step(seed.x, 0.25 + clock) : 0.0;
      vec4 q = modelViewMatrix * vec4(p, 1.0); gl_Position = projectionMatrix * q; gl_PointSize = clamp((2.0 + 5.0 * seed.z) / -q.z, 1.0, 9.0);
    }`, 'varying float hot; void main() { float d = length(gl_PointCoord - 0.5) * 2.0; gl_FragColor = vec4(mix(vec3(1.0, 0.16, 0.02), vec3(1.0, 0.7, 0.3), hot) * hot * 9.0 * smoothstep(1.0, 0.2, d), 1.0); }');
  at(t: number, x: number, y: number, z: number) { this.u.clock.value = t; this.u.hub.value.set(x, y, z); }
  dispose() { free(this.points); }
}

// slow, soft clouds lit by whatever glows next to them
export class Smoke {
  private readonly u = { clock: { value: 0 }, place: { value: 0 } };
  readonly points = points(26, this.u, `attribute vec4 seed; uniform float clock, place; varying float thick, turn;
    void main() {
      float life = 1.8 + seed.x, t = mod(clock * (1.0 + place) + seed.y * life, life), k = t / life;
      vec3 p = place < 0.5 ? vec3(1.2 + (seed.z - 0.7) * 0.7 - k * 0.3, 0.03 + k * 0.42 * seed.w, 0.62 + seed.x * 0.25) : vec3(-2.16 - k * (0.5 + seed.z * 0.5), 0.35 + k * k * 0.28 + (seed.w - 0.5) * 0.05 * k, 0.59 + (seed.x - 0.5) * 0.3 * k);
      thick = smoothstep(0.0, 0.2, k) * (1.0 - smoothstep(0.4, 1.0, k)); turn = seed.w * 6.283 + k;
      vec4 q = modelViewMatrix * vec4(p, 1.0); gl_Position = projectionMatrix * q; gl_PointSize = (0.10 + 0.34 * k) * projectionMatrix[1][1] * 420.0 / max(0.4, -q.z);
    }`, `varying float thick, turn; uniform float place;
    float hash(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
    float grain(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f); return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y); }
    void main() {
      vec2 c = gl_PointCoord - 0.5, q = mat2(cos(turn), sin(turn), -sin(turn), cos(turn)) * c;
      float puff = grain(q * 5.0 + turn) * 0.6 + grain(q * 11.0 + turn * 3.0) * 0.4;
      gl_FragColor = vec4(mix(vec3(0.55, 0.22, 0.09), vec3(0.34, 0.27, 0.25), place) * thick * smoothstep(0.5, 0.05, length(c)) * smoothstep(0.25, 0.8, puff) * 0.11, 1.0);
    }`);
  at(t: number, place: number) { this.u.clock.value = t; this.u.place.value = place; }
  dispose() { free(this.points); }
}

// light you can see in the air in front of the headlights
export class Beams {
  readonly group = new THREE.Group();
  private readonly m = new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, uniforms: { power: { value: 0 }, clock: { value: 0 } },
    vertexShader: 'varying vec3 n, v, p; void main() { p = position; vec4 q = modelViewMatrix * vec4(position, 1.0); n = normalize(normalMatrix * normal); v = normalize(-q.xyz); gl_Position = projectionMatrix * q; }',
    fragmentShader: `uniform float power, clock; varying vec3 n, v, p;
      void main() { float k = p.x / 3.4, haze = 0.75 + 0.25 * sin(p.x * 5.0 - clock * 0.9 + p.y * 9.0) * sin(p.z * 7.0 + clock * 0.6);
        gl_FragColor = vec4(vec3(0.86, 0.93, 1.0) * pow(abs(dot(normalize(n), normalize(v))), 2.2) * pow(1.0 - k, 2.0) * smoothstep(0.0, 0.03, k) * haze * power * 0.42, 1.0); }`,
  });
  constructor() {
    // a cone that opens toward the front, lying on its side
    const g = new THREE.CylinderGeometry(0.62, 0.075, 3.4, 48, 1, true).rotateZ(-Math.PI / 2).translate(1.7, 0, 0);
    for (const z of [0.62, -0.62]) { const b = new THREE.Mesh(g, this.m); b.position.set(1.93, 0.66, z); b.rotation.z = -0.05; b.renderOrder = 5; this.group.add(b); }
  }
  at(t: number, power: number) { this.m.uniforms.clock.value = t; this.m.uniforms.power.value = power; }
  dispose() { (this.group.children[0] as THREE.Mesh).geometry.dispose(); this.m.dispose(); }
}
