import * as THREE from 'three';
import { ended, step } from './loading.ts';

// the room: a photo of a real auto shop wrapped around the car. the same photo lights the paint

// how high the photo was taken, how far the walls are, and which way the room is turned
const EYE = 1.65, WALL = 11, TURN = 2.5;
// the shop after hours: how dark the photo gets, and the long lamps over the car: middle x, middle z, half its length, half its width, and how bright
const DIM = 0.44, HIGH = 3.3, LAMPS = [[0.1, 1.55, 2.7, 0.16, 15], [0.1, -1.55, 2.7, 0.16, 15], [3.6, 0, 0.16, 1.5, 9], [-3.4, 0, 0.16, 1.5, 7]] as const;

export type Room = { dome: THREE.Mesh<THREE.BufferGeometry, THREE.ShaderMaterial>; light: THREE.Texture; dispose: () => void };

// a floor disc and a dome that share one photo
function shape(): THREE.BufferGeometry {
  const g = new THREE.SphereGeometry(WALL, 96, 64);
  const p = g.attributes.position;
  for (let i = 0; i < p.count; i++) {
    const y = p.getY(i);
    if (y >= 0) continue;
    // everything under the horizon gets pressed onto the floor, evenly spread
    const l = Math.hypot(p.getX(i), p.getZ(i)) || 1, r = WALL * (1 - Math.acos(Math.min(1, l / WALL)) / (Math.PI / 2));
    p.setXYZ(i, (p.getX(i) / l) * r, 0, (p.getZ(i) / l) * r);
  }
  return g;
}

export async function openRoom(renderer: THREE.WebGLRenderer): Promise<Room> {
  const [photo, grit] = await Promise.all(['./room.jpg', './floor.jpg'].map((url) => { step(url, 0); return new THREE.TextureLoader().loadAsync(url).then((t) => { ended(url); return t; }); }));
  photo.wrapS = grit.wrapS = grit.wrapT = THREE.RepeatWrapping;
  photo.generateMipmaps = true;
  photo.minFilter = THREE.LinearMipmapLinearFilter;
  grit.anisotropy = 8;
  const dome = new THREE.Mesh(shape(), new THREE.ShaderMaterial({
    side: THREE.DoubleSide, depthWrite: false, depthTest: false,
    uniforms: {
      photo: { value: photo }, grit: { value: grit }, shade: { value: null }, box: { value: new THREE.Vector4(0, 0, 1, 1) }, shaded: { value: 0 }, pixel: { value: 0.0005 }, soft: { value: 1 }, lit: { value: 1 },
      mirror: { value: null }, to: { value: new THREE.Matrix4() }, dot_: { value: new THREE.Vector2() }, shiny: { value: 0 },
    },
    vertexShader: 'varying vec3 p; void main() { p = (modelMatrix * vec4(position, 1.0)).xyz; gl_Position = projectionMatrix * viewMatrix * vec4(p, 1.0); }',
    fragmentShader: `
      uniform sampler2D photo, grit, shade; uniform vec4 box; uniform float pixel, soft, shaded, lit, shiny; uniform sampler2D mirror; uniform mat4 to; uniform vec2 dot_;
      varying vec3 p;
      // back from the squeezed jpg to real light
      vec3 open(vec2 u, float lod) { vec3 c = pow(textureLod(photo, u, lod).rgb, vec3(2.2)); return c / (1.004 - c); }
      void main() {
        vec3 d = normalize(p - vec3(0.0, ${EYE}, 0.0));
        vec2 u = vec2(atan(d.z, d.x) / 6.2831853 + ${(TURN / 6.2831853).toFixed(4)}, asin(clamp(d.y, -1.0, 1.0)) / 3.1415927 + 0.5);
        float floor_ = 1.0 - step(0.001, p.y);
        // the camera focuses on the car, so the walls go soft
        float away = smoothstep(2.2, 9.0, length(p.xz)) * soft;
        float blur = 0.0034 * away, lod = log2(max(max(pixel, blur * 1.5) * 652.0, 1.0));
        vec3 c = vec3(0.0); float sum = 0.0;
        for (int i = 0; i < 16; i++) {
          float a = float(i) * 2.399963, r = sqrt((float(i) + 0.5) / 16.0) * blur;
          vec3 s = open(u + vec2(cos(a) * r / max(0.2, sqrt(1.0 - d.y * d.y)) * 0.5, sin(a) * r), lod);
          c += s; sum += 1.0;
        }
        c /= sum;
        if (floor_ > 0.5) {
          // fine grit the photo is too coarse for, then the car's own shadow
          float g = texture2D(grit, p.xz * 0.42).r;
          c *= mix(1.0, 0.62 + 0.76 * g, 1.0 - 0.7 * away);
          // sealed concrete: a dull mirror that gets clearer the flatter you look across it
          if (shiny > 0.0) {
            vec4 m = to * vec4(p, 1.0), seen = vec4(0.0); float turn = fract(52.98 * fract(dot(gl_FragCoord.xy, vec2(0.0671, 0.00584)))) * 6.283;
            for (int i = 0; i < 14; i++) { float a = float(i) * 2.399963 + turn, r = sqrt((float(i) + 0.5) / 14.0) * (2.0 + 7.0 * g); seen += texture2D(mirror, m.xy / m.w + vec2(cos(a), sin(a) * 1.8) * r * dot_); }
            seen /= 14.0;
            // the lamps shine in the floor too, stretched out by its rough spots
            vec3 way = normalize(p - cameraPosition); way.y = -way.y; vec2 hit = p.xz + way.xz / max(way.y, 0.02) * ${HIGH.toFixed(2)}; float rough = 0.45 + 0.7 * g, lamps = 0.0;
            ${LAMPS.map(([x, z, l, w, b]) => `{ vec2 o = max(abs(hit - vec2(${x.toFixed(2)}, ${z.toFixed(2)})) - vec2(${l.toFixed(2)}, ${w.toFixed(2)}), 0.0); lamps += ${(b * 0.55).toFixed(2)} * exp(-dot(o, o) / (rough * rough)); }`).join(' ')}
            float flat_ = 1.0 - abs(normalize(cameraPosition - p).y), k = (0.16 + 0.66 * pow(flat_, 4.0)) * (1.2 - 0.6 * g) * shiny * (1.0 - smoothstep(6.0, 10.2, length(p.xz)));
            // the car hides the bright room where its image is, and adds its own light
            c = c * (1.0 - seen.a * k * 0.85) + (seen.rgb / max(lit, 0.05) + vec3(0.95, 0.98, 1.0) * lamps * 0.16 * pow(flat_, 1.5) * (1.0 - seen.a)) * k / ${DIM.toFixed(2)};
          }
          vec2 q = (p.xz - box.xy) / box.zw * 0.5 + 0.5;
          if (shaded > 0.5 && all(greaterThan(q, vec2(0.0))) && all(lessThan(q, vec2(1.0)))) c *= mix(vec3(1.0), vec3(0.015, 0.016, 0.018) + texture2D(shade, q).r, 1.0);
        }
        // dim, except where the lamps over the car reach
        float pool = soft > 0.0 ? ${DIM.toFixed(2)} * (floor_ > 0.5 ? mix(0.5 + 1.75 * exp(-dot(p.xz * vec2(0.8, 1.0), p.xz * vec2(0.8, 1.0)) * 0.11), 1.0, smoothstep(5.0, 10.4, length(p.xz))) : 1.0) : ${(DIM * 1.1).toFixed(2)};
        gl_FragColor = vec4(c * lit * pool, 1.0);
      }`,
  }));
  dome.renderOrder = -1;
  dome.frustumCulled = false;
  // the light, seen from about where the car's body is
  const pmrem = new THREE.PMREMGenerator(renderer), alone = new THREE.Scene();
  dome.material.uniforms.soft.value = 0;
  alone.add(dome);
  // the lamps go in the light only. they hang above what the camera shows
  const lamps = LAMPS.map(([x, z, l, w, b]) => { const m = new THREE.Mesh(new THREE.BoxGeometry(l * 2, 0.05, w * 2), new THREE.MeshBasicMaterial({ color: new THREE.Color('#f3f7ff').multiplyScalar(b), toneMapped: false })); m.position.set(x, HIGH, z); alone.add(m); return m; });
  // a long thin lamp far out on each side, and a dim wall of light under it, so the doors show their shape
  for (const z of [6.4, -6.4]) for (const [y, tall, b] of [[2.3, 0.22, 11], [1.35, 0.9, 0.7]]) { const m = new THREE.Mesh(new THREE.BoxGeometry(9, tall, 0.05), new THREE.MeshBasicMaterial({ color: new THREE.Color('#e6eeff').multiplyScalar(b), toneMapped: false })); m.position.set(0, y, z); alone.add(m); lamps.push(m); }
  const light = pmrem.fromScene(alone, 0, 0.1, 100, { size: matchMedia('(pointer: coarse)').matches ? 512 : 1024, position: new THREE.Vector3(0, 0.8, 0) }).texture;
  pmrem.dispose();
  for (const m of lamps) { m.geometry.dispose(); m.material.dispose(); }
  dome.material.uniforms.soft.value = 1;
  return { dome, light, dispose: () => { light.dispose(); photo.dispose(); grit.dispose(); dome.geometry.dispose(); dome.material.dispose(); } };
}
