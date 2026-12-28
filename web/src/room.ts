import * as THREE from 'three';

// the room: a photo of a real auto shop wrapped around the car. the same photo lights the paint

// how high the photo was taken, how far the walls are, and which way the room is turned
const EYE = 1.65, WALL = 11, TURN = 2.5;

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
  const [photo, grit] = await Promise.all(['./room.jpg', './floor.jpg'].map((url) => new THREE.TextureLoader().loadAsync(url)));
  photo.wrapS = grit.wrapS = grit.wrapT = THREE.RepeatWrapping;
  photo.generateMipmaps = true;
  photo.minFilter = THREE.LinearMipmapLinearFilter;
  grit.anisotropy = 8;
  const dome = new THREE.Mesh(shape(), new THREE.ShaderMaterial({
    side: THREE.DoubleSide, depthWrite: false, depthTest: false,
    uniforms: {
      photo: { value: photo }, grit: { value: grit }, shade: { value: null }, box: { value: new THREE.Vector4(0, 0, 1, 1) }, shaded: { value: 0 }, pixel: { value: 0.0005 }, soft: { value: 1 }, lit: { value: 1 },
    },
    vertexShader: 'varying vec3 p; void main() { p = (modelMatrix * vec4(position, 1.0)).xyz; gl_Position = projectionMatrix * viewMatrix * vec4(p, 1.0); }',
    fragmentShader: `
      uniform sampler2D photo, grit, shade; uniform vec4 box; uniform float pixel, soft, shaded, lit;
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
          vec2 q = (p.xz - box.xy) / box.zw * 0.5 + 0.5;
          if (shaded > 0.5 && all(greaterThan(q, vec2(0.0))) && all(lessThan(q, vec2(1.0)))) c *= mix(vec3(1.0), vec3(0.015, 0.016, 0.018) + texture2D(shade, q).r, 1.0);
        }
        gl_FragColor = vec4(c * lit, 1.0);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }`,
  }));
  dome.renderOrder = -1;
  dome.frustumCulled = false;
  // the light, seen from about where the car's body is
  const pmrem = new THREE.PMREMGenerator(renderer), alone = new THREE.Scene();
  dome.material.uniforms.soft.value = 0;
  alone.add(dome);
  const light = pmrem.fromScene(alone, 0, 0.1, 100, { size: 512, position: new THREE.Vector3(0, 0.8, 0) }).texture;
  pmrem.dispose();
  dome.material.uniforms.soft.value = 1;
  return { dome, light, dispose: () => { light.dispose(); photo.dispose(); grit.dispose(); dome.geometry.dispose(); dome.material.dispose(); } };
}
