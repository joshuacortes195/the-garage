// the way in: a steel garage door that rolls up and shows the shop. the real page is already running behind it,
// so when the door is gone there's nothing left to switch to

const SEEN = 'garage-opened';
// how long the door may wait for the car, how long it takes to roll up, and when it's taken away no matter what
const WAIT = 1300, ROLL = 1150, LIMIT = 3400;
const SKIP_ON = ['pointerdown', 'wheel', 'keydown'] as const;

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

export class Door {
  // runs when the door starts to go up, so the camera can walk in
  private onOpen: (() => void) | null = null;
  private readonly el = document.createElement('div');
  private readonly timers: ReturnType<typeof setTimeout>[] = [];
  private isReady = false; private cracked = false; private going = false;

  constructor() {
    this.el.className = 'door';
    this.el.setAttribute('aria-hidden', 'true');
    this.el.innerHTML = '<div class="slats"><b>The<br>Garage</b></div><div class="rail"><i></i></div>';
    document.body.append(this.el);
    // the name shows once its font is here, so the letters never change shape on the door
    const paint = () => this.el.classList.add('painted');
    if (document.fonts) document.fonts.load("700 100px 'Barlow Semi Condensed'", 'The Garage').then(paint, paint); else paint();
    for (const e of SKIP_ON) addEventListener(e, this.skip, { capture: true, passive: true });
    // it comes off the floor a little first, and light falls out under it
    this.timers.push(setTimeout(() => this.el.classList.add('crack'), 180), setTimeout(() => { this.cracked = true; if (this.isReady) this.open(); }, 640), setTimeout(() => this.open(), WAIT), setTimeout(this.remove, LIMIT));
  }

  whenOpen(run: () => void) { this.onOpen = run; }
  // the car is in place
  ready() { this.isReady = true; if (this.cracked) this.open(); }

  private open(took = ROLL) {
    if (this.going) return;
    this.going = true;
    this.onOpen?.();
    this.el.style.setProperty('--roll', `${took}ms`);
    this.el.classList.add('open');
    this.timers.push(setTimeout(this.remove, took + 60));
  }

  // any tap or key sends it up quickly
  private readonly skip = () => {
    if (!this.going) this.open(260);
    else { this.el.style.setProperty('--roll', '160ms'); this.timers.push(setTimeout(this.remove, 200)); }
  };

  private readonly remove = () => {
    for (const t of this.timers) clearTimeout(t);
    for (const e of SKIP_ON) removeEventListener(e, this.skip, { capture: true });
    this.el.remove();
    this.onOpen = null;
  };
}
