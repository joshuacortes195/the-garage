import { describe, expect, it } from 'vitest';
import { burn, slide } from '../src/drive.ts';
import { wantsWayIn } from '../src/wayin.ts';

const shelf = () => { const kept = new Map<string, string>(); return () => ({ getItem: (k: string) => kept.get(k) ?? null, setItem: (k: string, v: string) => void kept.set(k, v) }); };
const plain = { hash: '', plain: '#item=first', still: false, hidden: false };

describe('the way in', () => {
  it('shows once per session', () => {
    const s = shelf();
    // asking doesn't use it up, only playing does
    expect(wantsWayIn({ ...plain, shelf: s })).toBe(true);
    expect(wantsWayIn({ ...plain, shelf: s })).toBe(true);
    s().setItem('garage-drive', '1');
    expect(wantsWayIn({ ...plain, shelf: s })).toBe(false);
  });
  it('still shows when the address holds the build the page starts with', () => {
    expect(wantsWayIn({ ...plain, hash: '#item=first', shelf: shelf() })).toBe(true);
  });
  it('stays away from shared links, less motion and hidden tabs, and those visits don\'t use it up', () => {
    const s = shelf();
    expect(wantsWayIn({ ...plain, hash: '#car=mustang', shelf: s })).toBe(false);
    expect(wantsWayIn({ ...plain, still: true, shelf: s })).toBe(false);
    expect(wantsWayIn({ ...plain, hidden: true, shelf: s })).toBe(false);
    expect(wantsWayIn({ ...plain, shelf: s })).toBe(true);
  });
  it('never shows when the browser can\'t remember it', () => {
    expect(wantsWayIn({ ...plain, shelf: () => { throw new Error('blocked'); } })).toBe(false);
  });
});

describe('the engine', () => {
  it('moves each piston exactly one stroke, 81 mm', () => {
    const pins = Array.from({ length: 720 }, (_, i) => slide((i / 720) * 2 * Math.PI).pin);
    expect(Math.max(...pins) - Math.min(...pins)).toBeCloseTo(0.081, 5);
  });
  it('fires every cylinder once every two turns, right after the top', () => {
    for (const late of [false, true]) {
      const lit = Array.from({ length: 1440 }, (_, i) => burn((i / 1440) * 4 * Math.PI, late) > 0.98);
      expect(lit.filter((on, i) => on && !lit[(i + 1439) % 1440]).length).toBe(1);
    }
    expect(burn(Math.PI / 2 + 0.001, false)).toBeGreaterThan(0.99);
    expect(slide(Math.PI / 2).pin).toBeCloseTo(0.1805, 6);
  });
});
