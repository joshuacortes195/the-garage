import { existsSync, readFileSync, statSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { CARS, kinds, paintsOf, readBuild, startBuild, writeBuild } from '../src/catalog.ts';

// the names of the parts inside a .glb
const partsIn = (file: string) => {
  const raw = readFileSync(`public/models/${file}.glb`), doc = JSON.parse(raw.subarray(20, 20 + raw.readUInt32LE(12)).toString());
  return { names: doc.materials.map((n: { name: string }) => n.name) as string[], text: raw.toString('latin1') };
};

describe('the garage', () => {
  it('has a page behind the numbers and never repeats an id', () => {
    expect(new Set(CARS.map((c) => c.id)).size).toBe(CARS.length);
    for (const c of CARS) {
      expect(c.from.length).toBeGreaterThan(0);
      for (const f of c.from) expect(f.url).toMatch(/^https:\/\//);
      for (const list of [c.colors, c.wheels, c.trims, c.views]) expect(new Set(list.map((x) => x.id)).size).toBe(list.length);
      // the tabs send the camera to these two
      expect(c.views.map((v) => v.id)).toEqual(expect.arrayContaining(['front', 'wheel']));
    }
  });
  it.each(CARS.map((c) => c.id))('%s has its files, and paint for every part', (id) => {
    const c = CARS.find((x) => x.id === id)!;
    for (const w of c.wheels) {
      const { paint } = paintsOf({ ...startBuild(c), wheel: w.id });
      for (const file of [c.file, w.file]) {
        const { names, text } = partsIn(file);
        for (const n of names) expect(paint[n.split(':').at(-1)!], `${file} ${n}`).toBeDefined();
        expect(text).not.toMatch(/\/Users\//);
      }
    }
    // parts you can swap: the factory one is in the car's own file, the rest bring theirs
    // some spots start out empty, like a trunk with no spoiler, so the car's file only has pieces for the ones that swap something out
    const spots = [...new Set(partsIn(c.file).names.flatMap((n) => (n.includes(':') ? [n.split(':')[0]] : [])))];
    expect((c.kit ?? []).map((s) => s.id)).toEqual(expect.arrayContaining(spots));
    for (const s of c.kit ?? []) {
      expect(c.views.map((v) => v.id)).toContain(s.view);
      expect(s.picks[0].file).toBeUndefined();
      expect(s.picks.length).toBeGreaterThan(1);
      expect(new Set(s.picks.map((p) => p.id)).size).toBe(s.picks.length);
      // a switch that hides with a part has to exist, and a real part links the page I read
      for (const p of s.picks) {
        if (p.quiet) expect(c.trims.map((t) => t.id)).toContain(p.quiet);
        if (p.from) expect(p.from.url).toMatch(/^https:\/\//);
      }
      for (const p of s.picks) if (p.file) for (const n of partsIn(p.file).names) expect(paintsOf(startBuild(c)).paint[n], `${p.file} ${n}`).toBeDefined();
    }
    // the soft shadow it throws on the floor
    expect(existsSync(`public/models/${c.file}-shade.png`)).toBe(true);
    for (const t of c.trims) for (const p of t.parts) expect(partsIn(c.file).names.map((n) => n.split(':').at(-1))).toContain(p);
  });
  it('lists every car once, with a picture', () => {
    const listed = kinds().flatMap(([, cars]) => cars.map((c) => c.id));
    expect(listed.sort()).toEqual(CARS.map((c) => c.id).sort());
    // a blank one is under 1 kb
    for (const id of listed) expect(statSync(`public/pictures/${id}.webp`).size, id).toBeGreaterThan(2000);
  });
});

describe('a link to a build', () => {
  it('comes back the same', () => {
    for (const c of CARS) for (const color of c.colors) for (const wheel of c.wheels) for (const black of [[], c.trims.map((t) => t.id), c.trims.slice(0, 1).map((t) => t.id)]) {
      const b = { car: c.id, color: color.id, wheel: wheel.id, black, fit: startBuild(c).fit };
      expect(readBuild(writeBuild(b))).toEqual(b);
    }
  });
  it('keeps swapped parts, and drops ones the car never had', () => {
    const sky = readBuild('#car=skyline&fit=ztune.vented.gt');
    expect(sky.fit).toEqual(['ztune', 'vented', 'gt']);
    expect(readBuild(writeBuild(sky))).toEqual(sky);
    expect(readBuild('#car=skyline&fit=gt.what').fit).toEqual(['stock', 'stock', 'stock']);
    expect(readBuild('#car=g63&fit=ztune').fit).toEqual([]);
  });
  it('falls back when something in it is wrong', () => {
    expect(readBuild('')).toEqual(startBuild(CARS[0]));
    expect(readBuild('#car=g63&color=<script>&wheel=9&black=doors')).toEqual({ ...startBuild(CARS.find((c) => c.id === 'g63')!), black: [] });
  });
});
