import { describe, expect, it } from 'vitest';
import { wantsDoor } from '../src/door.ts';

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
