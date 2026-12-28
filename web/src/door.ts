import wide from './street.webp';
import wideDoor from './street-door.webp';
import tall from './street-tall.webp';
import tallDoor from './street-tall-door.webp';

// the way in: a painted street at dusk with the shop in the middle. its door rolls up on the real page, which is already running
// behind the picture, and the camera walks in through the opening. when that's done there's nothing left to switch to

const SEEN = 'garage-opened';
// how long the street stays before the door may go, how long it waits for the car at most, how long the way in takes,
// and when it's all taken away no matter what
const LOOK = 750, WAIT = 1900, WALK = 1900, LIMIT = 5000;
const SKIP_ON = ['pointerdown', 'wheel', 'keydown'] as const;

// the two paintings: size, and where the door is cut out of each, in its own pixels
const STREETS = {
  wide: { wall: wide, door: wideDoor, w: 3061, h: 1312, cut: [1174, 512, 1900, 1046] },
  tall: { wall: tall, door: tallDoor, w: 1530, h: 2720, cut: [480, 1194, 1052, 1802] },
} as const;

type Shelf = Pick<Storage, 'getItem' | 'setItem'>;

// only on the first visit of a session, on the plain address, to someone who's looking and didn't ask for less motion.
// a browser that can't remember it was shown never shows it
export function wantsDoor(o: { hash: string; still: boolean; hidden: boolean; shelf: () => Shelf }): boolean {
  if (o.still || o.hidden || o.hash.length > 1) return false;
  try {
    if (o.shelf().getItem(SEEN) !== null) return false;
    o.shelf().setItem(SEEN, '1');
    return o.shelf().getItem(SEEN) !== null;
  } catch { return false; }
}

// lays a painting over the whole screen and says where the door lands, and how much bigger it has to get to be past every edge
export function fit(street: { w: number; h: number; cut: readonly number[] }, vw: number, vh: number) {
  const k = Math.max(vw / street.w, vh / street.h), [x0, y0, x1, y1] = street.cut;
  const w = street.w * k, h = street.h * k, left = (vw - w) / 2, top = (vh - h) / 2;
  const x = left + ((x0 + x1) / 2) * k, y = top + ((y0 + y1) / 2) * k, dw = (x1 - x0) * k, dh = (y1 - y0) * k;
  const grow = 1.06 * Math.max(x / (dw / 2), (vw - x) / (dw / 2), y / (dh / 2), (vh - y) / (dh / 2));
  return { w, h, left, top, x, y, dw, dh, grow };
}

export class Door {
  // runs when the door starts to go up, so the camera can walk in
  private onOpen: (() => void) | null = null;
  private readonly el = document.createElement('div');
  private readonly timers: ReturnType<typeof setTimeout>[] = [];
  private isReady = false; private looked = false; private going = false;

  constructor() {
    const street = innerWidth < innerHeight ? STREETS.tall : STREETS.wide, f = fit(street, innerWidth, innerHeight);
    this.el.className = 'way-in';
    this.el.setAttribute('aria-hidden', 'true');
    this.el.innerHTML = '<div class="street"><div class="opening"><div class="shutter"><b>The<br>Garage</b></div></div><div class="wall"></div></div>';
    const set = (at: string, css: Record<string, string>) => { for (const [k, v] of Object.entries(css)) this.el.querySelector<HTMLElement>(at)!.style.setProperty(k, v); };
    set('.street', { left: `${f.left}px`, top: `${f.top}px`, width: `${f.w}px`, height: `${f.h}px`, 'transform-origin': `${f.x - f.left}px ${f.y - f.top}px`, '--grow': `${f.grow}` });
    // the door hangs behind the wall and reaches a little past the hole, so no gap shows around it
    set('.opening', { left: `${f.x - f.left - f.dw / 2 - 1}px`, top: `${f.y - f.top - f.dh / 2 - 1}px`, width: `${f.dw + 2}px`, height: `${f.dh + 2}px`, '--door': `${f.dw}px` });
    document.body.append(this.el);
    for (const e of SKIP_ON) addEventListener(e, this.skip, { capture: true, passive: true });
    this.timers.push(setTimeout(() => this.open(), WAIT), setTimeout(this.remove, LIMIT));
    // both pictures and the font come in together, so nothing pops in on its own. if one never comes, the page just opens
    const load = (src: string) => { const i = new Image(); i.src = src; return i.decode(); };
    Promise.all([load(street.wall), load(street.door), document.fonts?.load("700 100px 'Barlow Semi Condensed'", 'The Garage')]).then(() => {
      if (this.going) return;
      set('.wall', { 'background-image': `url(${street.wall})` });
      set('.shutter', { 'background-image': `url(${street.door})` });
      this.el.classList.add('painted');
      this.timers.push(setTimeout(() => { this.looked = true; if (this.isReady) this.open(); }, LOOK));
    }).catch(this.remove);
  }

  whenOpen(run: () => void) { this.onOpen = run; }
  // the car is in place
  ready() { this.isReady = true; if (this.looked) this.open(); }

  private open(took = WALK) {
    if (this.going) return;
    this.going = true;
    this.onOpen?.();
    // no picture yet means nothing to walk through
    if (!this.el.classList.contains('painted')) return this.remove();
    this.el.style.setProperty('--walk', `${took}ms`);
    this.el.classList.add('open');
    this.timers.push(setTimeout(this.remove, took + 60));
  }

  // any tap or key gets you in right away
  private readonly skip = () => {
    if (!this.going) this.open(320);
    else { this.el.classList.add('gone'); this.timers.push(setTimeout(this.remove, 160)); }
  };

  private readonly remove = () => {
    for (const t of this.timers) clearTimeout(t);
    for (const e of SKIP_ON) removeEventListener(e, this.skip, { capture: true });
    this.going = true;
    this.el.remove();
    this.onOpen = null;
  };
}
