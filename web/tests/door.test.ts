import { describe, expect, it } from 'vitest';
import { fit, wantsDoor } from '../src/door.ts';

const shelf = () => { const kept = new Map<string, string>(); return () => ({ getItem: (k: string) => kept.get(k) ?? null, setItem: (k: string, v: string) => void kept.set(k, v) }); };
const plain = { hash: '', still: false, hidden: false };

describe('the roll-up door', () => {
  it('shows once per session', () => {
    const s = shelf();
    expect(wantsDoor({ ...plain, shelf: s })).toBe(true);
    expect(wantsDoor({ ...plain, shelf: s })).toBe(false);
  });
  it('stays away from shared links, less motion and hidden tabs, and those visits don\'t use it up', () => {
    const s = shelf();
    expect(wantsDoor({ ...plain, hash: '#car=mustang', shelf: s })).toBe(false);
    expect(wantsDoor({ ...plain, still: true, shelf: s })).toBe(false);
    expect(wantsDoor({ ...plain, hidden: true, shelf: s })).toBe(false);
    expect(wantsDoor({ ...plain, shelf: s })).toBe(true);
  });
  it('never shows when the browser can\'t remember it', () => {
    expect(wantsDoor({ ...plain, shelf: () => { throw new Error('blocked'); } })).toBe(false);
    expect(wantsDoor({ ...plain, shelf: () => ({ getItem: () => null, setItem: () => {} }) })).toBe(false);
  });
});

describe('walking through the painted door', () => {
  const street = { w: 3061, h: 1312, cut: [1174, 512, 1900, 1046] };
  it('covers the screen and ends with the opening past every edge', () => {
    for (const [vw, vh] of [[1440, 900], [2560, 1080], [1024, 1366], [844, 390]]) {
      const f = fit(street, vw, vh);
      expect(f.left).toBeLessThanOrEqual(0.001); expect(f.top).toBeLessThanOrEqual(0.001);
      expect(f.left + f.w).toBeGreaterThanOrEqual(vw - 0.001); expect(f.top + f.h).toBeGreaterThanOrEqual(vh - 0.001);
      expect(f.x - (f.dw / 2) * f.grow).toBeLessThan(0); expect(f.x + (f.dw / 2) * f.grow).toBeGreaterThan(vw);
      expect(f.y - (f.dh / 2) * f.grow).toBeLessThan(0); expect(f.y + (f.dh / 2) * f.grow).toBeGreaterThan(vh);
    }
  });
});
