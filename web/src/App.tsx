import { useCallback, useEffect, useRef, useState } from 'react';
import { kinds, paintsOf, picksOf, readBuild, startBuild, writeBuild, type Build, type Car } from './catalog.ts';
import { Stage } from './stage.ts';
import type { WayIn } from './wayin.ts';

const TABS = [['paint', 'Paint'], ['wheels', 'Wheels'], ['parts', 'Parts'], ['trim', 'Trim'], ['numbers', 'Numbers']] as const;
// a phone on its side: the controls sit on the right instead of along the bottom
const SIDEWAYS = matchMedia('(max-height: 520px) and (orientation: landscape)');
// a touch screen with a share menu of its own
const PHONE = 'share' in navigator && matchMedia('(pointer: coarse)').matches;
// the ray traced pictures every car has
const SHOTS = ['from the front', 'from the back', 'up close'];
// the cars whose pictures are done
const SHOT = ['turbos', 'porsche', 'corvette', 'mustang', 'm3', 'g63'];
type Tab = (typeof TABS)[number][0];

export function App({ wayIn }: { wayIn: WayIn | null }) {
  const [build, setBuild] = useState<Build>(() => readBuild(location.hash));
  const [state, setState] = useState<'loading' | 'ready' | 'failed'>('loading');
  const [tab, setTab] = useState<Tab>('paint');
  const [view, setView] = useState('front');
  const [said, setSaid] = useState('');
  // the photos only load once somebody opens them
  const [shown, setShown] = useState(false), [shot, setShot] = useState(0);
  const canvas = useRef<HTMLCanvasElement>(null), stage = useRef<Stage | null>(null), top = useRef<HTMLElement>(null), looks = useRef<HTMLDivElement>(null), work = useRef<HTMLDivElement>(null), list = useRef<HTMLDialogElement>(null), photos = useRef<HTMLDialogElement>(null), strip = useRef<HTMLDivElement>(null);
  const { car, color, wheel } = paintsOf(build), picks = picksOf(car, build.fit);

  // starts the 3d room once, and tells it how much the controls cover
  useEffect(() => {
    const s = stage.current = new Stage(canvas.current!);
    if (import.meta.env.DEV) Object.assign(window, { stage: s });
    const measure = () => s.setCovered(SIDEWAYS.matches ? 1 - work.current!.getBoundingClientRect().left / innerWidth : 0, top.current!.getBoundingClientRect().bottom / innerHeight, 1 - looks.current!.getBoundingClientRect().top / innerHeight);
    measure();
    wayIn?.use(s);
    const watch = new ResizeObserver(measure);
    watch.observe(work.current!);
    watch.observe(top.current!);
    addEventListener('resize', measure);
    // a pasted link changes the build without a reload
    const hash = () => { setBuild(readBuild(location.hash)); setView('front'); };
    addEventListener('hashchange', hash);
    return () => { watch.disconnect(); removeEventListener('resize', measure); removeEventListener('hashchange', hash); s.dispose(); stage.current = null; };
  }, [wayIn]);

  const put = useCallback(async (b: Build) => {
    const slow = setTimeout(() => setState('loading'), 150);
    const ok = await stage.current?.show(b);
    clearTimeout(slow);
    setState(ok ? 'ready' : 'failed');
    wayIn?.ready();
  }, [wayIn]);
  // the link in the address bar always matches the car on the floor
  useEffect(() => { void put(build); history.replaceState(null, '', writeBuild(build)); }, [build, put]);
  useEffect(() => { stage.current?.look(car.views[0], true); }, [car]);

  const go = (id: string) => { const v = car.views.find((x) => x.id === id); if (v) { stage.current?.look(v); setView(id); } };
  const change = (next: Partial<Build>) => { setBuild({ ...build, ...next }); setSaid(''); };
  const open = (c: Car) => { list.current?.close(); if (c.id !== car.id) { change(startBuild(c)); setView('front'); if (tab === 'parts' && !c.kit) setTab('paint'); } };
  // each tab brings the camera to what it changes
  const pick = (t: Tab) => { setTab(t); if (t === 'wheels') go('wheel'); else if (view === 'wheel') go('front'); };
  // the photos sit side by side in a strip, so a swipe, the arrows and the buttons all just scroll it
  const flip = (by: number) => { const s = strip.current!, n = Math.max(0, Math.min(SHOTS.length - 1, shot + by)); s.scrollTo({ left: n * s.clientWidth, behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' }); };
  const gallery = () => { setShown(true); setShot(0); photos.current?.showModal(); strip.current?.scrollTo({ left: 0 }); };
  const share = async () => {
    // phones have their own share menu. closing it is not a problem to report
    if (PHONE) { await navigator.share({ title: `${car.brand} ${car.name}`, url: location.href }).catch(() => {}); return; }
    try { await navigator.clipboard.writeText(location.href); setSaid('Link copied'); } catch { setSaid('Copy the address from your browser'); }
  };

  return (
    <main>
      <canvas ref={canvas} className="stage" tabIndex={0} role="img" aria-label={`${car.brand} ${car.name} in 3D. Arrow keys turn it, plus and minus zoom`} />
      <header ref={top}>
        <div className={view === 'wheel' || view === 'face' ? 'sign away' : 'sign'}>
          <p>{car.brand}</p>
          <h1>{car.name}</h1>
          <p>{car.years}, {car.kind}</p>
        </div>
        <div className="doors">
          {SHOT.includes(car.id) && <button type="button" onClick={gallery}>Photos</button>}
          <button type="button" onClick={() => list.current?.showModal()}>All cars</button>
          <button type="button" className="main" onClick={() => void share()}>{said || (PHONE ? 'Share' : 'Copy link')}</button>
        </div>
      </header>
      {state !== 'ready' && (
        <div className="wait" role="status">
          {state === 'loading' ? 'Rolling it in' : <>That didn't load. <button type="button" onClick={() => void put(build)}>Try again</button></>}
        </div>
      )}
      <section className="bench" aria-label="Your build">
        <div className="views" ref={looks} role="group" aria-label="Where to look">
          {car.views.map((v) => <button key={v.id} type="button" aria-pressed={view === v.id} onClick={() => go(v.id)}>{v.name}</button>)}
        </div>
        <div className="work" ref={work}>
          <div className="tabs" role="tablist" aria-label="What to change">
            {TABS.filter(([id]) => id !== 'parts' || car.kit).map(([id, name]) => <button key={id} id={`tab-${id}`} type="button" role="tab" aria-selected={tab === id} aria-controls="drawer" onClick={() => pick(id)}>{name}</button>)}
          </div>
          <div className="drawer" id="drawer" role="tabpanel" aria-labelledby={`tab-${tab}`}>
            {tab === 'paint' && <Row label={color.name} note={color.finish === 'solid' ? '' : color.finish}>
              {car.colors.map((c) => <button key={c.id} type="button" className="chip" aria-label={c.name} aria-pressed={c.id === color.id} onClick={() => change({ color: c.id })}><i className={c.finish} style={{ backgroundColor: c.color }} /></button>)}
            </Row>}
            {tab === 'wheels' && <Row label={wheel.name} note="">
              {car.wheels.map((w) => <button key={w.id} type="button" className="chip" aria-label={w.name} aria-pressed={w.id === wheel.id} onClick={() => change({ wheel: w.id })}><i className="ring" style={{ borderColor: w.swatch }} /></button>)}
            </Row>}
            {tab === 'parts' && <div className="swaps">
              {car.kit?.map((s, i) => (
                <fieldset key={s.id}><legend>{s.name}</legend>
                  <div>{s.picks.map((p) => <button key={p.id} type="button" aria-pressed={p === picks[i]} onClick={() => { change({ fit: picks.map((x, k) => (k === i ? p.id : x.id)) }); go(s.view); }}>{p.name}</button>)}</div>
                  <p>{picks[i].note}</p>
                </fieldset>
              ))}
            </div>}
            {tab === 'trim' && <div className="switches">
              {car.trims.filter((t) => !picks.some((p) => p.quiet === t.id)).map((t) => {
                const black = build.black.includes(t.id);
                return (
                  <fieldset key={t.id}><legend>{t.name}</legend>
                    <button type="button" aria-pressed={black} onClick={() => change({ black: car.trims.map((x) => x.id).filter((id) => build.black.includes(id) || id === t.id) })}>Black</button>
                    <button type="button" aria-pressed={!black} onClick={() => change({ black: build.black.filter((id) => id !== t.id) })}>Body color</button>
                  </fieldset>
                );
              })}
            </div>}
            {tab === 'numbers' && <>
              <dl>{car.specs.map(([name, value]) => <div key={name}><dt>{name}</dt><dd>{value}</dd></div>)}</dl>
              <p className="note">Numbers are from {car.from.map((f, i) => <span key={f.url}>{i > 0 && (i === car.from.length - 1 ? ' and ' : ', ')}<a href={f.url} target="_blank" rel="noreferrer">{f.name}</a></span>)}. I modeled the car from pictures and matched the paint by eye, so small details differ. Names belong to their owners, and none of them are part of this site.</p>
            </>}
          </div>
        </div>
      </section>
      <dialog ref={list} aria-label="All cars" {...{ closedby: 'any' }}>
        <div className="lot">
          <div className="lot-top"><h2>The Garage</h2><button type="button" onClick={() => list.current?.close()}>Close</button></div>
          {kinds().map(([kind, cars]) => (
            <section key={kind}>
              <h3>{kind}</h3>
              {cars.map((c) => (
                <button key={c.id} type="button" aria-current={c.id === car.id || undefined} onClick={() => open(c)}>
                  <img src={`./pictures/${c.id}.webp`} alt="" width="170" height="92" loading="lazy" />
                  <span>{c.brand}<b>{c.name}</b></span>
                </button>
              ))}
            </section>
          ))}
        </div>
      </dialog>
      <dialog ref={photos} className="photos" aria-label={`Photos of the ${car.brand} ${car.name}`} onClose={() => setShown(false)} onKeyDown={(e) => { const by = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0; if (by) { e.preventDefault(); flip(by); } }}>
        <div className="strip" ref={strip} onScroll={(e) => setShot(Math.round(e.currentTarget.scrollLeft / Math.max(1, e.currentTarget.clientWidth)))}>
          {shown && SHOTS.map((name, i) => <img key={`${car.id}${i}`} src={`./photos/${car.id}-${i + 1}.webp`} alt={`${car.brand} ${car.name}, ${name}`} width="1600" height="900" />)}
        </div>
        <div className="under">
          <p><b>{car.name}</b><span aria-live="polite">{shot + 1} of {SHOTS.length}</span></p>
          <div>
            {/* not really disabled, or the keyboard would lose its place at either end */}
            <button type="button" aria-disabled={shot === 0} onClick={() => flip(-1)}>Back</button>
            <button type="button" aria-disabled={shot === SHOTS.length - 1} onClick={() => flip(1)}>Next</button>
            <button type="button" className="main" onClick={() => photos.current?.close()}>Close</button>
          </div>
        </div>
      </dialog>
    </main>
  );
}

// a name on top of a row of things to pick
function Row({ label, note, children }: { label: string; note: string; children: React.ReactNode }) {
  return <div className="row"><p className="label" aria-live="polite">{label}{note && <span>{note}</span>}</p><div className="chips">{children}</div></div>;
}
