import { LANDED, LIGHTS, MELT } from './drive.ts';

// the way in: a short film with the car that's already on the floor. it's the real page the whole time, only with its controls put away

const SEEN = 'garage-drive';
// how long the screen may stay dark waiting for the car and the engine, and when it's over no matter what
const WAIT = 6000, LIMIT = WAIT + LANDED * 1000 + 600;
const SKIP_ON = ['pointerdown', 'wheel', 'keydown'] as const;

type Shelf = Pick<Storage, 'getItem' | 'setItem'>;
// what the 3d view does for it: load the engine too, roll the film, or be done with it
export type Film = { load(): void; roll(reel: HTMLVideoElement | null): boolean; cut(): void };

// only on the first visit of a session, on the plain address, to someone who's looking and didn't ask for less motion.
// a browser that can't remember it was shown never shows it
export function wantsWayIn(o: { hash: string; still: boolean; hidden: boolean; shelf: () => Shelf }): boolean {
  if (o.still || o.hidden || o.hash.length > 1) return false;
  try {
    if (o.shelf().getItem(SEEN) !== null) return false;
    o.shelf().setItem(SEEN, '1');
    return o.shelf().getItem(SEEN) !== null;
  } catch { return false; }
}

export class WayIn {
  private readonly page = document.documentElement;
  private readonly timers: ReturnType<typeof setTimeout>[] = [];
  private film: Film | null = null;
  private readonly hint = document.createElement('p');
  // the same film, ray traced ahead of time. it only plays when it's all here by the time the car is, otherwise the live one does
  private readonly reel = document.createElement('video');
  private going = false; private over = false;

  constructor() {
    this.page.classList.add('coming');
    this.hint.className = 'skip';
    this.hint.textContent = 'Tap or press any key to skip';
    this.hint.setAttribute('aria-hidden', 'true');
    Object.assign(this.reel, { src: './film.mp4', muted: true, playsInline: true, preload: 'auto', className: 'reel' });
    this.reel.setAttribute('aria-hidden', 'true');
    document.body.append(this.reel, this.hint);
    for (const e of SKIP_ON) addEventListener(e, this.end, { capture: true, passive: true });
    this.timers.push(setTimeout(this.end, WAIT), setTimeout(this.end, LIMIT));
  }

  use(film: Film) { if (!this.over) { this.film = film; film.load(); } }
  // the car and the engine are in place
  ready() { this.start(); }

  private readonly start = () => {
    if (this.going || this.over) return;
    this.going = true;
    // it got here in time, so the short limit is off
    clearTimeout(this.timers[0]);
    const traced = this.reel.readyState === HTMLMediaElement.HAVE_ENOUGH_DATA;
    if (!this.film?.roll(traced ? this.reel : null)) return this.end();
    if (traced) {
      this.page.classList.add('traced');
      // a browser may still refuse to play it, then the live one starts over
      this.reel.play().catch(() => { this.page.classList.remove('traced'); this.film?.roll(null); });
      this.timers.push(setTimeout(() => this.page.classList.add('melting'), MELT * 1000));
    }
    this.page.classList.add('rolling');
    // the controls come in with the lights
    this.timers.push(setTimeout(() => this.page.classList.add('arriving'), (LIGHTS + 0.9) * 1000), setTimeout(this.end, LANDED * 1000 + 200));
  };

  // done. also what any tap or key does, so nobody has to wait
  private readonly end = () => {
    if (this.over) return;
    this.over = true;
    for (const t of this.timers) clearTimeout(t);
    for (const e of SKIP_ON) removeEventListener(e, this.end, { capture: true });
    this.film?.cut();
    this.film = null;
    this.hint.remove();
    this.reel.removeAttribute('src');
    this.reel.load();
    this.reel.remove();
    this.page.classList.remove('coming', 'rolling', 'arriving', 'traced', 'melting');
  };
}
