// writes down where everything is in every frame of the film, for blender: node scripts/moves.mjs moves.json (with npm run dev on)
import { writeFileSync } from 'node:fs';
import { chromium } from 'playwright-core';

const [out, rate = '24', until = '9.4'] = process.argv.slice(2);
const browser = await chromium.launch({ channel: 'chrome' }), page = await browser.newPage({ viewport: { width: 1600, height: 900 } });
await page.goto(process.env.PAGE ?? 'http://localhost:4403/');
await page.waitForFunction(() => window.stage?.film, null, { timeout: 60000 });
const film = await page.evaluate(([rate, until]) => {
  const s = window.stage, f = s.film, { camera } = s;
  // stop the page's own clock and take over
  cancelAnimationFrame(s.frame); s.rolling = false;
  const home = { at: camera.position.clone(), to: s.at.clone(), fov: camera.fov }, frames = [];
  const [block, top] = f.group.children, car = f.car;
  const parts = [];
  const add = (file, group, extra = '') => group.traverse((o) => { if (o.isMesh) parts.push([`${file}|${o.name}|${extra}`, o]); });
  add('turbos', car); f.wheels.forEach((w, i) => add('turbos-wheel', w, i));
  add('flat6-block', block); add('flat6-top', top); add('flat6-crank', f.crank);
  f.cylinders.forEach((c, i) => { add('flat6-piston', c.piston, i); add('flat6-rod', c.rod, i); });
  const shown = (o) => { for (let p = o; p; p = p.parent) if (!p.visible) return false; return true; };
  const round = (m) => m.elements.map((v) => +v.toFixed(5));
  // small steps in between keep the wheels and pistons on the same path as on the page
  const sub = 4, n = Math.round(until * rate);
  for (let k = 0; k <= n * sub; k++) {
    const t = k / rate / sub, pose = f.play(t, home);
    if (k % sub) continue;
    camera.position.copy(pose.at); camera.lookAt(pose.to); camera.updateMatrixWorld(); s.scene.updateMatrixWorld(true);
    const lamp = (l) => [...l.getWorldPosition(l.position.clone()).toArray().map((v) => +v.toFixed(4)), +l.intensity.toFixed(4)];
    const ball = (b) => [round(b.matrixWorld), shown(b) ? +b.material.uniforms.heat.value.toFixed(4) : 0];
    frames.push({
      t, cam: round(camera.matrixWorld), fov: pose.fov, lit: f.lights(t), walls: f.walls(t), cut: f.planes[0].constant < 9,
      glow: lamp(f.glow), spark: lamp(f.spark), cabin: lamp(f.cabin), puffs: f.puffs.map(ball), fires: f.cylinders.map((c) => ball(c.fire)),
      disc: Math.max(...f.wheels.flatMap((w) => w.children.filter((o) => o.name === 'disc').map((o) => o.material.emissiveIntensity))),
      parts: parts.map(([, o]) => (shown(o) ? round(o.matrixWorld) : 0)),
    });
  }
  return { rate, names: parts.map(([n]) => n), frames };
}, [Number(rate), Number(until)]);
await browser.close();
// a part that never moves only gets written once
film.still = film.names.map((_, i) => { const all = film.frames.map((f) => f.parts[i]).filter(Boolean), first = JSON.stringify(all[0]); return all.every((m) => JSON.stringify(m) === first) ? all[0] ?? null : null; });
for (const f of film.frames) f.parts = f.parts.map((m, i) => (m && film.still[i] ? 1 : m));
writeFileSync(out, JSON.stringify(film));
console.log(film.frames.length, 'frames,', film.names.length, 'parts,', film.still.filter((v) => !v).length, 'of them move');
