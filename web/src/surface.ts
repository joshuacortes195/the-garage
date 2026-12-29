import * as THREE from 'three';

// what things are made of. every part gets the small flaws its real material has, drawn from where a spot is on the part, in metres

export type Stuff = 'paint' | 'plastic' | 'tire' | 'metal' | 'disc' | 'leather' | 'cloth' | 'glass' | 'ribbed' | 'lens' | 'plate' | 'carbon' | 'plain';
// how much light soaks in and comes back, tinted by what it went through
const DEEP: Partial<Record<Stuff, [number, number, number]>> = { tire: [0.1, 0.09, 0.085], leather: [0.3, 0.17, 0.11], cloth: [0.28, 0.23, 0.18], plastic: [0.1, 0.09, 0.09] };

const TOOLS = `
  varying vec3 vP;
  uniform float flake;
  float hash(vec3 p) { p = fract(p * vec3(0.1031, 0.1030, 0.0973)); p += dot(p, p.yxz + 33.33); return fract((p.x + p.y) * p.z); }
  float grain(vec3 p) {
    vec3 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(hash(i), hash(i + vec3(1, 0, 0)), f.x), mix(hash(i + vec3(0, 1, 0)), hash(i + vec3(1, 1, 0)), f.x), f.y),
      mix(mix(hash(i + vec3(0, 0, 1)), hash(i + vec3(1, 0, 1)), f.x), mix(hash(i + vec3(0, 1, 1)), hash(i + vec3(1, 1, 1)), f.x), f.y), f.z);
  }
  // little pebbles with creases between them, like molded plastic or leather
  float pebble(vec3 p) {
    vec3 i = floor(p), f = fract(p); float a = 9.0, b = 9.0;
    for (int x = -1; x <= 1; x++) for (int y = -1; y <= 1; y++) for (int z = -1; z <= 1; z++) {
      vec3 o = vec3(x, y, z), h = i + o, r = o + vec3(hash(h), hash(h + 17.3), hash(h + 41.7)) - f; float d = dot(r, r);
      if (d < a) { b = a; a = d; } else if (d < b) b = d;
    }
    return smoothstep(0.0, 0.35, sqrt(b) - sqrt(a));
  }
  // tilts a direction the way a small height would
  vec3 bumped(vec3 n, float h, float face) {
    vec3 x = dFdx(-vViewPosition), y = dFdy(-vViewPosition), r = cross(y, n), s = cross(n, x);
    float d = dot(x, r) * face;
    return normalize(abs(d) * n - sign(d) * (dFdx(h) * r + dFdy(h) * s));
  }
`;

// the shop is only a few metres around the car, so what a panel mirrors depends on where it sits.
// this follows each reflection to the wall, the floor or the lamps it really hits
const ROOMED = `varying vec3 vW;
  vec3 roomed(vec3 d) {
    vec3 far = (mix(vec3(-9.0, 0.0, -6.5), vec3(9.0, 3.3, 6.5), step(0.0, d)) - vW) / (sign(d) * max(abs(d), 1e-4));
    return normalize(vW + d * max(0.0, min(far.x, min(far.y, far.z))) - vec3(0.0, 0.8, 0.0));
  }
  ${THREE.ShaderChunk.envmap_physical_pars_fragment.replace('envMapRotation * reflectVec', 'envMapRotation * roomed(reflectVec)')}`;

// changes to the look before the light is worked out. px is how many metres one dot on the screen covers
const LOOK: Record<Stuff, string> = {
  plain: '',
  // metal flakes under the color, and a clear coat that isn't perfectly flat
  paint: `
    float size = 0.0004 * exp2(floor(log2(max(px * 0.8 / 0.0004, 1.0))));
    vec3 cell = floor(vP / size), jit = vec3(hash(cell), hash(cell + 7.7), hash(cell + 19.1)) - 0.5;
    normal = normalize(normal + jit * flake * 0.075 * min(1.0, 0.0012 / size));
    clearcoatNormal = bumped(clearcoatNormal, 7e-6 * grain(vP * 170.0) * (1.0 - smoothstep(0.0012, 0.003, px)), faceDirection);`,
  plastic: `
    float near = 1.0 - smoothstep(0.0003, 0.0010, px), wear = grain(vP * 23.0) * 0.6 + grain(vP * 71.0) * 0.4;
    normal = bumped(normal, 0.00007 * pebble(vP / 0.0011) * near, faceDirection);
    roughnessFactor = clamp(roughnessFactor + (wear - 0.5) * 0.22, 0.05, 1.0);
    diffuseColor.rgb *= 0.86 + 0.28 * wear;`,
  tire: `
    float r = length(vP.xy), wear = grain(vP * 31.0) * 0.6 + grain(vP * 130.0) * 0.4;
    float side = smoothstep(0.55, 0.9, abs(normalize(vObj).z));
    // words and rings pressed into the side
    vec2 at = vec2(atan(vP.y, vP.x) / 6.2831853 * (vP.z < 0.0 ? 1.0 : -1.0), (r - ring.x) / (ring.y - ring.x));
    float word = side * textureLod(words, at, log2(max(px * 652.0 / r, 1.0))).r;
    // slanted cuts across the tread, only on the round road tires
    float turn = atan(vP.y, vP.x) / 6.2831853 * 72.0 + abs(vP.z) * 14.0 + (vP.z < 0.0 ? 0.5 : 0.0), wide = 0.09 + fwidth(turn);
    float slit = (1.0 - side) * smoothstep(0.03, 0.05, abs(vP.z)) * (1.0 - smoothstep(0.05, wide, abs(fract(turn) - 0.5))) * 0.05 / max(0.05, fwidth(turn));
    diffuseColor.rgb *= 1.0 - 0.8 * min(1.0, slit) * (1.0 - step(0.36, fwidth(turn)));
    normal = bumped(normal, 0.0011 * word + 0.00005 * grain(vP * 900.0) * (1.0 - smoothstep(0.0004, 0.0012, px)), faceDirection);
    // a little road dust, mostly where the tire meets the ground
    float dust = smoothstep(0.35, 0.8, wear) * 0.5 + 0.5 * (1.0 - side);
    diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.052, 0.049, 0.045), 0.55 * dust) * (1.0 + 0.5 * word);
    roughnessFactor = clamp(roughnessFactor + (wear - 0.5) * 0.2 - 0.1 * word, 0.3, 1.0);`,
  // woven threads under a clear coat, each one shines along its own way
  carbon: `
    vec3 way = abs(normalize(vObj)); vec2 at = way.y > 0.6 ? vP.xz : way.x > way.z ? vP.zy : vP.xy;
    vec2 cell = floor(at / 0.0026), in_ = fract(at / 0.0026) - 0.5;
    float over = step(2.0, mod(cell.x + cell.y, 4.0)), near = 1.0 - smoothstep(0.0009, 0.0028, px);
    vec3 along = (viewMatrix * vec4(way.x > 0.6 ? 0.0 : 1.0, 0.0, way.x > 0.6 ? 1.0 : 0.0, 0.0)).xyz, over_ = (viewMatrix * vec4(0.0, way.y > 0.6 ? 0.0 : 1.0, way.y > 0.6 ? 1.0 : 0.0, 0.0)).xyz;
    normal = normalize(normal + near * (over > 0.5 ? over_ * (0.18 + 0.5 * in_.y) : along * (0.18 + 0.5 * in_.x)) * 0.8);
    diffuseColor.rgb *= mix(1.0, over > 0.5 ? 1.5 : 0.6, near);`,
  metal: `
    float wear = grain(vP * 40.0) * 0.6 + grain(vP * 160.0) * 0.4;
    roughnessFactor = clamp(roughnessFactor * (0.8 + 0.4 * wear), 0.02, 1.0);`,
  // turned on a lathe, then polished by the pads
  disc: `
    float r = length(vP.xy), ring_ = grain(vec3(r * 2600.0, 3.0, vP.z * 9.0)) * 0.6 + grain(vec3(r * 700.0, 9.0, 1.0)) * 0.4;
    roughnessFactor = clamp(0.2 + 0.36 * ring_, 0.05, 1.0);
    diffuseColor.rgb *= 0.72 + 0.4 * ring_;
    // when it's hot it glows, most where the pads run
    totalEmissiveRadiance *= smoothstep(0.085, 0.15, r) * (0.55 + 0.75 * ring_) * mix(vec3(0.7, 0.5, 0.0), vec3(1.5, 9.0, 0.0), smoothstep(0.125, 0.20, r) * (0.7 + 0.5 * ring_));
    normal = bumped(normal, 0.00002 * ring_ * (1.0 - smoothstep(0.0004, 0.002, px)), faceDirection);`,
  leather: `
    float near = 1.0 - smoothstep(0.0006, 0.0025, px), wear = grain(vP * 17.0);
    normal = bumped(normal, 0.00018 * pebble(vP / 0.0026) * near, faceDirection);
    roughnessFactor = clamp(roughnessFactor + (wear - 0.5) * 0.18, 0.1, 1.0);`,
  cloth: `
    normal = bumped(normal, 0.0002 * grain(vP / 0.0011) * (1.0 - smoothstep(0.0004, 0.0014, px)), faceDirection);
    diffuseColor.rgb *= 0.85 + 0.3 * grain(vP / 0.0016);`,
  glass: '',
  // the upright ribs in an old headlight
  ribbed: `normal = bumped(normal, 0.0026 * abs(fract(vP.z / 0.0105) - 0.5), faceDirection);`,
  // rows of tiny prisms behind a smooth cover
  lens: `
    vec2 cell = abs(fract(vP.zy / 0.0062) - 0.5);
    float fine = 1.0 - smoothstep(0.0012, 0.0035, px);
    normal = bumped(normal, 0.0022 * max(cell.x, cell.y) * fine, faceDirection);
    diffuseColor.rgb *= mix(0.8, 0.55 + 1.0 * max(cell.x, cell.y), fine);`,
  // stamped letters
  plate: `
    vec2 at = vec2((vP.x > 0.0 ? -vP.z : vP.z) / 0.305 + 0.5, (vP.y - (vP.x > 0.0 ? ring.x : ring.y)) / 0.152 + 0.5);
    vec3 ink = texture2D(words, at).rgb;
    normal = bumped(normal, 0.0012 * (1.0 - ink.g), faceDirection);
    diffuseColor.rgb *= ink;`,
};

export type Extra = { flake: { value: number }; words?: { value: THREE.Texture }; ring?: { value: THREE.Vector2 }; tint?: { value: number } };

export function made(stuff: Stuff, extra: Extra): THREE.MeshPhysicalMaterial {
  const m = new THREE.MeshPhysicalMaterial({ vertexColors: true }), clear = stuff === 'glass' || stuff === 'ribbed';
  if (clear) {
    // you look through it, but its reflections stay at full strength
    m.transparent = true;
    m.depthWrite = false;
    m.blending = THREE.CustomBlending;
    m.blendSrc = THREE.OneFactor;
    m.blendDst = THREE.OneMinusSrcAlphaFactor;
  }
  m.onBeforeCompile = (s) => {
    Object.assign(s.uniforms, extra);
    s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nvarying vec3 vP, vObj, vW;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvP = position; vObj = normal; vW = (modelMatrix * vec4(position, 1.0)).xyz;');
    const swap = (from: string, to: string) => { s.fragmentShader = s.fragmentShader.replace(from, to); };
    swap('#include <clearcoat_pars_fragment>', `#include <clearcoat_pars_fragment>\n${TOOLS}\nvarying vec3 vObj;\n${stuff === 'tire' || stuff === 'plate' ? 'uniform sampler2D words; uniform vec2 ring;' : ''}${clear ? 'uniform float tint;' : ''}`);
    swap('#include <envmap_physical_pars_fragment>', ROOMED);
    // the baked shading blocks light, it isn't a color
    swap('#include <color_fragment>', '');
    swap('#include <clearcoat_normal_fragment_maps>', `float px = max(length(dFdx(vP)), length(dFdy(vP)));\n#ifndef USE_CLEARCOAT\nvec3 clearcoatNormal = nonPerturbedNormal;\n#endif\n{${LOOK[stuff]}}`);
    swap('#include <lights_fragment_maps>', `#include <lights_fragment_maps>
      float open_ = ${stuff === 'leather' || stuff === 'cloth' ? '0.1 + 0.9 * ' : ''}vColor.r, facing = saturate(dot(geometryNormal, geometryViewDir));
      float gleam = saturate(pow(facing + open_, exp2(-16.0 * material.roughness - 1.0)) - 1.0 + open_);
      irradiance *= open_${stuff === 'paint' ? ' * 0.62' : ''}; radiance *= gleam;${clear ? `
      // a ceiling lamp seen in a window glares, but it shouldn't turn the whole pane into white paint
      radiance /= 1.0 + 0.14 * max(radiance.r, max(radiance.g, radiance.b));` : ''}${DEEP[stuff] ? `
      // light that sinks into soft stuff and comes back out, from the far side and around the corner
      irradiance += (getIBLIrradiance(-geometryNormal) + getIBLIrradiance(normalize(geometryNormal + geometryViewDir))) * 0.5 * vec3(${DEEP[stuff]!.map((v) => v.toFixed(3)).join(', ')}) * open_;` : ''}
      #ifdef USE_CLEARCOAT
        clearcoatRadiance *= saturate(open_ * 1.35 - 0.1);
      #endif`);
    if (clear) swap('#include <opaque_fragment>', `
      float back_ = 0.04 + 0.96 * pow(1.0 - facing, 5.0);
      gl_FragColor = vec4(totalSpecular + totalDiffuse * tint + totalEmissiveRadiance, clamp(tint + back_, 0.0, 1.0));`);
  };
  m.customProgramCacheKey = () => stuff;
  return m;
}

// what's written on the side of a tire: its size, and the small print they all carry
export function tireWords(size: string): THREE.Texture {
  const c = document.createElement('canvas');
  c.width = 4096; c.height = 256;
  const g = c.getContext('2d')!;
  g.fillStyle = '#000'; g.fillRect(0, 0, c.width, c.height);
  // rings near the rim and the shoulder
  g.fillStyle = '#777';
  for (const y of [22, 30, 214, 222, 230]) g.fillRect(0, y, c.width, 3);
  // fine ribs under the words
  g.fillStyle = '#3a3a3a';
  for (let x = 0; x < c.width; x += 8) g.fillRect(x, 60, 3, 16);
  g.fillStyle = '#fff'; g.textBaseline = 'middle';
  const put = (text: string, x: number, y: number, font: string, wide: number) => { g.font = font; g.save(); g.translate(x, y); g.scale(wide, 1); g.fillText(text, 0, 0); g.restore(); };
  for (const x of [0, 2048]) {
    put(size, x + 120, 132, '700 78px "Barlow Semi Condensed", sans-serif', 1.5);
    put('RADIAL', x + 900, 132, '700 60px "Barlow Semi Condensed", sans-serif', 1.6);
    put('TUBELESS  STANDARD LOAD', x + 1240, 118, '600 26px "Barlow", sans-serif', 1.5);
    put('TREADWEAR 300  TRACTION AA', x + 1240, 152, '600 22px "Barlow", sans-serif', 1.5);
  }
  const t = new THREE.CanvasTexture(c);
  t.wrapS = THREE.RepeatWrapping;
  t.anisotropy = 8;
  return t;
}

// a made up plate with the car's own word on it
export function plateWords(word: string): THREE.Texture {
  const c = document.createElement('canvas');
  c.width = 1024; c.height = 512;
  const g = c.getContext('2d')!;
  g.fillStyle = '#f2f1ec'; g.fillRect(0, 0, 1024, 512);
  g.textAlign = 'center'; g.textBaseline = 'middle';
  g.fillStyle = '#8f1d22'; g.font = '700 74px "Barlow Semi Condensed", sans-serif'; g.fillText('THE GARAGE', 512, 74);
  g.fillStyle = '#1b2f5b'; g.font = '700 300px "Barlow Semi Condensed", sans-serif'; g.fillText(word, 512, 285, 900);
  // the bolts sit in their own holes
  g.fillStyle = '#444'; for (const x of [213, 811]) { g.beginPath(); g.ellipse(x, 48, 24, 13, 0, 0, 7); g.fill(); }
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 8;
  return t;
}
