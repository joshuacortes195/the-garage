import { createRoot } from 'react-dom/client';
import '@fontsource/barlow/500.css';
import '@fontsource/barlow/600.css';
import '@fontsource/barlow/700.css';
import '@fontsource/barlow-semi-condensed/600.css';
import '@fontsource/barlow-semi-condensed/700.css';
import { App } from './App.tsx';
import { readBuild, writeBuild } from './catalog.ts';
import { WayIn, wantsWayIn } from './wayin.ts';
import './app.css';

// the film starts first so the page is never seen before it. if anything about it fails, the page just shows
let wayIn: WayIn | null = null;
try { if (wantsWayIn({ hash: location.hash, plain: writeBuild(readBuild('')), still: matchMedia('(prefers-reduced-motion: reduce)').matches, hidden: document.hidden, shelf: () => sessionStorage })) wayIn = new WayIn(); } catch { wayIn = null; }

createRoot(document.getElementById('root')!).render(<App wayIn={wayIn} />);
