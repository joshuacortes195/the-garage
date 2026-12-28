import { createRoot } from 'react-dom/client';
import '@fontsource/barlow/500.css';
import '@fontsource/barlow/600.css';
import '@fontsource/barlow/700.css';
import '@fontsource/barlow-semi-condensed/600.css';
import '@fontsource/barlow-semi-condensed/700.css';
import { App } from './App.tsx';
import { Door, wantsDoor } from './door.ts';
import './app.css';

// the door goes up first so the page is never seen before it. if anything about it fails, the page just shows
let door: Door | null = null;
try { if (wantsDoor({ hash: location.hash, still: matchMedia('(prefers-reduced-motion: reduce)').matches, hidden: document.hidden, shelf: () => sessionStorage })) door = new Door(); } catch { door = null; }

createRoot(document.getElementById('root')!).render(<App door={door} />);
