import { LANDED, LIGHTS, MELT } from './drive.ts';

// the way in: a short film with the car that's already on the floor. it's the real page the whole time, only with its controls put away

const SEEN = 'garage-drive';
// checks that this browser can remember things at all
const TRY = 'garage-drive-try';
const SKIP_ON = ['pointerdown', 'keydown'] as const;
// keys that are half of a shortcut, like switching to another app
const HALF = ['Meta', 'Control', 'Alt', 'Shift', 'CapsLock'];

type Shelf = Pick<Storage, 'getItem' | 'setItem'>;
// what the 3d view does for it: load the engine too, roll the film, or be done with it
export type Film = { load(): void; roll(reel: HTMLVideoElement | null): boolean; cut(): void };

// on the first visit in a tab, whatever the address says, unless someone asked for less motion. a tab opened in the background
// waits behind its loading screen until it's looked at. a browser that can't remember it was shown never shows it
export function wantsWayIn(o: { still: boolean; shelf: () => Shelf }): boolean {
  if (o.still) return false;
  try {
    if (o.shelf().getItem(SEEN) !== null) return false;
    o.shelf().setItem(TRY, '1');
    return o.shelf().getItem(TRY) !== null;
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
  // what the page does when it's over
  private after: (() => void) | null = null;

  constructor() {
    this.page.classList.add('coming');
    this.hint.className = 'skip';
    this.hint.textContent = 'Tap or press any key to skip';
    this.hint.setAttribute('aria-hidden', 'true');
    Object.assign(this.reel, { src: './film.mp4', muted: true, playsInline: true, preload: 'auto', className: 'reel' });
    this.reel.setAttribute('aria-hidden', 'true');
    document.body.append(this.reel, this.hint);
  }

  whenOver(after: () => void) { this.after = after; }
  use(film: Film) { if (!this.over) { this.film = film; film.load(); } }
  // a small scroll on a trackpad happens by accident, so it doesn't end it. it doesn't reach the page either
  private readonly hush = (e: Event) => { e.preventDefault(); e.stopPropagation(); };
  private readonly skip = (e: Event) => { if (!(e instanceof KeyboardEvent && HALF.includes(e.key))) this.end(); };

  get waiting() { return !this.going && !this.over; }
  // everything is loaded and drawn once behind the loading screen, so nothing is left to stop it halfway
  ready() {
    if (!this.waiting) return;
    this.going = true;
    const traced = this.reel.readyState === HTMLMediaElement.HAVE_ENOUGH_DATA;
    if (!this.film?.roll(traced ? this.reel : null)) return this.end();
    if (traced) {
      this.page.classList.add('traced');
      // a browser may still refuse to play it, then the live one starts over
      this.reel.play().catch(() => { this.page.classList.remove('traced'); this.film?.roll(null); });
      this.timers.push(setTimeout(() => this.page.classList.add('melting'), MELT * 1000));
    }
    for (const e of SKIP_ON) addEventListener(e, this.skip, { capture: true, passive: true });
    addEventListener('wheel', this.hush, { capture: true, passive: false });
    // only now it counts as seen, so a refresh while it was loading doesn't use it up
    try { sessionStorage.setItem(SEEN, '1'); } catch { /* then it plays again next time */ }
    this.page.classList.add('rolling');
    // the controls come in with the lights
    this.timers.push(setTimeout(() => this.page.classList.add('arriving'), (LIGHTS + 0.9) * 1000), setTimeout(this.end, LANDED * 1000 + 200));
  }
  // something didn't load, so there's nothing to film
  drop() { this.end(); }

  // done. also what any tap or key does, so nobody has to wait
  private readonly end = () => {
    if (this.over) return;
    this.over = true;
    for (const t of this.timers) clearTimeout(t);
    for (const e of SKIP_ON) removeEventListener(e, this.skip, { capture: true });
    removeEventListener('wheel', this.hush, { capture: true });
    this.film?.cut();
    this.film = null;
    this.hint.remove();
    this.reel.removeAttribute('src');
    this.reel.load();
    this.reel.remove();
    this.page.classList.remove('coming', 'rolling', 'arriving', 'traced', 'melting');
    this.after?.();
  };
}
