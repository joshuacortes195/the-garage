import type { Stuff } from './surface.ts';

// every car in the garage, with the numbers that are published for it and the page they came from

// how a named part gets painted: color, how rough, how much like metal, and a clear coat on top or not
export type Paint = readonly [color: string, rough: number, metal: number, coat?: number];
export type Spec = readonly [name: string, value: string];
export type Color = { id: string; name: string; color: string; finish: 'solid' | 'metallic' | 'matte' };
export type Wheel = { id: string; name: string; file: string; rim: Paint; lip?: Paint; swatch: string };
// parts that can be black or match the body
export type Trim = { id: string; name: string; parts: readonly string[] };
// a spot on the car where you can swap the part. the first pick is what the factory put there.
// a pick with a file brings its own part, one without just leaves the spot empty. quiet is the trim it leaves nothing to paint on
// from is the page that says it fits
export type Pick = { id: string; name: string; note: string; file?: string; quiet?: string; from?: { name: string; url: string } };
export type Spot = { id: string; name: string; view: string; picks: readonly Pick[] };
// a spot the camera can go to, in metres: where it looks, how far around it, and from which side
export type View = { id: string; name: string; at: readonly [number, number, number]; span: number; yaw: number; pitch: number };
export type Car = {
  id: string; kind: string; brand: string; name: string; years: string; about: string;
  file: string;
  // where the wheels go: how far the axles are from the middle, how high, and how far out
  axles: readonly [front: number, rear: number]; hub: number; out: number;
  // when the front wheels are smaller: how high they sit, and their size next to the back ones
  front?: { hub: number; size: number };
  // the size on its tires, and how far out their inner edge is
  tire: string; bead: number;
  // the word on its plates
  plate: string;
  // the wheel on the back door, if there's one you can see
  spare?: readonly [x: number, y: number, z: number];
  // paint that's different on this car, and what black means for its trims
  paint?: Record<string, Paint>; black?: Paint;
  // the trims that start out black. all of them unless it says so
  start?: readonly string[];
  // parts you can swap
  kit?: readonly Spot[];
  colors: readonly Color[]; wheels: readonly Wheel[]; trims: readonly Trim[];
  specs: readonly Spec[]; views: readonly View[];
  from: readonly { name: string; url: string }[];
};

// what each part is made of, which decides its grain
export const STUFF: Record<string, Stuff> = {
  paint: 'paint', roof: 'paint', hood: 'paint', wing: 'paint', stripe: 'paint', flare: 'paint', bumper: 'paint', door: 'paint',
  carbon: 'carbon', fin: 'metal', pipe: 'metal', cast: 'metal', cutface: 'plastic', steel: 'metal', poly: 'plastic', redcap: 'plastic', hot: 'metal', fan: 'plastic', trim: 'plastic', rubber: 'plastic', dark: 'plastic', dash: 'plastic', tire: 'tire', disc: 'disc', chrome: 'metal', frame: 'metal', guard: 'metal', lip: 'metal', rim: 'paint',
  red: 'lens', lamp: 'lens', led: 'plain', eye: 'plain', deep: 'lens', amber: 'lens', plate: 'plate', cover: 'glass', marker: 'lens', beam: 'ribbed', glass: 'glass', seat: 'leather', carpet: 'cloth', liner: 'cloth', top: 'cloth',
};
// paint for parts that look the same on everything
export const PAINT: Record<string, Paint> = {
  gloss: ['#0b0c0d', 0.14, 0, 1], trim: ['#242528', 0.6, 0], glass: ['#0b0e10', 0.02, 0], dark: ['#080808', 0.95, 0], chrome: ['#dcdde0', 0.1, 1],
  led: ['#ffffff', 0.25, 0], eye: ['#0c0e12', 0.04, 0.1, 1],
  red: ['#c00a16', 0.18, 0, 1], deep: ['#3d0206', 0.2, 0, 1], amber: ['#cfd3d6', 0.12, 0.1, 1], lamp: ['#ffffff', 0.3, 0], tire: ['#2b2b2c', 0.78, 0], disc: ['#9a9b9e', 0.32, 1], caliper: ['#b3121a', 0.35, 0, 1], rubber: ['#101011', 0.8, 0], plate: ['#e8e8e6', 0.5, 0], frame: ['#5b5e61', 0.36, 0.75], tow: ['#c4121a', 0.4, 0, 1], lens: ['#dde1e4', 0.16, 0.45, 1],
  pipe: ['#c9cacc', 0.2, 1],
  // the engine
  cast: ['#a4a6a8', 0.42, 0.9], cutface: ['#8f1f1c', 0.5, 0.1], steel: ['#8b8d91', 0.3, 1], poly: ['#1c1d1f', 0.5, 0.05], redcap: ['#b3121a', 0.4, 0], hot: ['#8a6a55', 0.42, 0.9], fan: ['#141517', 0.4, 0.1], carbon: ['#1d1e20', 0.38, 0.3, 1], fin: ['#3b3d40', 0.5, 0.8],
  marker: ['#d9790f', 0.2, 0, 1], guard: ['#b4b6b8', 0.38, 0.85],
  // a cloth top
  top: ['#1c1d1f', 0.94, 0],
  // the inside
  seat: ['#1f2022', 0.5, 0], dash: ['#232427', 0.62, 0], carpet: ['#17181a', 0.95, 0], liner: ['#6a6965', 0.95, 0], gauge: ['#0a0a0b', 0.3, 0], screen: ['#0c1016', 0.08, 0], mirror: ['#d8dadc', 0.03, 1], cover: ['#ffffff', 0.02, 0], beam: ['#ffffff', 0.05, 0],
};
const BLACK: Paint = ['#0d0e0f', 0.22, 0, 1];
export function bodyPaint(c: Color): Paint {
  if (c.finish === 'matte') return [c.color, 0.42, 0.35, 0];
  return c.finish === 'metallic' ? [c.color, 0.34, 0.78, 1] : [c.color, 0.42, 0, 1];
}

export const CARS: readonly Car[] = [
  {
    id: 'turbos', kind: 'Rear engine', brand: 'Porsche', name: '911 Turbo S', years: '992, from 2026', about: 'Wide hips, intakes behind the doors, a wing that rises, and a twin turbo flat six hung out behind the back wheels.',
    file: 'turbos', axles: [1.225, -1.225], hub: 0.356, out: 0.76, front: { hub: 0.343, size: 0.965 }, tire: '325/30 R21', bead: 0.267, plate: 'TURBO S',
    black: ['#0e0f11', 0.24, 0, 1], start: [], paint: { trim: ['#17181a', 0.5, 0], frame: ['#8d9195', 0.24, 0.9], chrome: ['#d5d7d9', 0.12, 1], caliper: ['#e8b400', 0.3, 0, 1], disc: ['#77787c', 0.4, 0.7] },
    colors: [
      { id: 'yellow', name: 'Racing Yellow', color: '#f2c500', finish: 'solid' },
      { id: 'vanadium', name: 'Vanadium Grey', color: '#5b5e67', finish: 'metallic' },
      { id: 'oak', name: 'Oak Green', color: '#1f3428', finish: 'metallic' },
      { id: 'guards', name: 'Guards Red', color: '#c20d14', finish: 'solid' },
      { id: 'silver', name: 'GT Silver', color: '#a3a7aa', finish: 'metallic' },
      { id: 'gentian', name: 'Gentian Blue', color: '#142a52', finish: 'metallic' },
      { id: 'shark', name: 'Shark Blue', color: '#0f55b8', finish: 'solid' },
      { id: 'lugano', name: 'Lugano Blue', color: '#1f5fc4', finish: 'solid' },
      { id: 'slate', name: 'Slate Grey Neo', color: '#54585a', finish: 'solid' },
    ],
    wheels: [
      { id: 'bronze', name: 'Bronze grey, center lock', file: 'turbos-wheel', rim: ['#6f675b', 0.3, 0.9, 1], lip: ['#8d8372', 0.26, 0.95], swatch: '#7d7466' },
      { id: 'black', name: 'Black, center lock', file: 'turbos-wheel', rim: ['#141517', 0.34, 0.3, 1], lip: ['#1b1c1e', 0.3, 0.5], swatch: '#1b1c1e' },
      { id: 'silver', name: 'Silver, center lock', file: 'turbos-wheel', rim: ['#b9bcbf', 0.24, 0.95, 1], lip: ['#cfd1d4', 0.22, 1], swatch: '#b9bcbf' },
      { id: 'ten', name: 'Ten spoke, silver', file: 'turbos-ten', rim: ['#c4c6c9', 0.24, 1], swatch: '#c4c6c9' },
      { id: 'tenblack', name: 'Ten spoke, black', file: 'turbos-ten', rim: ['#1b1c1e', 0.36, 0.5, 1], swatch: '#1b1c1e' },
    ],
    trims: [{ id: 'roof', name: 'Roof', parts: ['roof'] }, { id: 'hood', name: 'Hood', parts: ['hood'] }, { id: 'wing', name: 'Wing', parts: ['wing'] }],
    specs: [['Engine', '3.6 L twin turbo flat six, hybrid'], ['Power', '701 hp'], ['Torque', '590 lb-ft'], ['0 to 60', '2.4 s'], ['Top speed', '200 mph'], ['Length', '4,551 mm'], ['Width', '1,900 mm'], ['Height', '1,305 mm'], ['Wheelbase', '2,450 mm'], ['Brakes', 'Carbon ceramic, 16.5 in front'], ['Tires', '255/35 R20 front, 325/30 R21 rear'], ['Weight', '3,829 lb']],
    views: [
      { id: 'front', name: 'Front', at: [0.1, 0.6, 0], span: 5.1, yaw: 0.85, pitch: 0.09 },
      { id: 'side', name: 'Side', at: [0, 0.62, 0], span: 4.9, yaw: 0, pitch: 0.04 },
      { id: 'back', name: 'Back', at: [-0.3, 0.62, 0], span: 4.4, yaw: -2.3, pitch: 0.11 },
      { id: 'wing', name: 'Wing', at: [-1.8, 0.85, 0], span: 2.4, yaw: -2.5, pitch: 0.32 },
      { id: 'pipes', name: 'Exhaust', at: [-2.2, 0.38, 0.45], span: 1.5, yaw: -2.0, pitch: 0.1 },
      { id: 'wheel', name: 'Wheel', at: [-1.225, 0.4, 0.85], span: 1.8, yaw: -0.3, pitch: 0.08 },
    ],
    from: [{ name: 'Porsche', url: 'https://newsroom.porsche.com/dam/jcr%3Afb3bbe09-bf25-4d9b-8a9e-15183ffa36ff/PAG_Porsche_911_Turbo_S_EN.pdf.PDF' }, { name: 'KBB', url: 'https://www.kbb.com/car-news/2026-porsche-911-turbo-s-now-makes-over-700-hp' }],
  },
  {
    id: 'g63', kind: 'SUV', brand: 'Mercedes-AMG', name: 'G 63', years: '2025 on', about: 'A box on wheels with 577 horsepower, round lights and a spare on the back door.',
    file: 'g63', axles: [1.445, -1.445], hub: 0.397, out: 0.848, tire: '295/40 R22', bead: 0.279, plate: 'G 63',
    colors: [
      { id: 'silver', name: 'Iridium Silver', color: '#a9adb1', finish: 'metallic' },
      { id: 'black', name: 'Obsidian Black', color: '#0c0d0f', finish: 'metallic' },
      { id: 'magnetite', name: 'Magnetite Black', color: '#23262a', finish: 'metallic' },
      { id: 'white', name: 'Polar White', color: '#e9eae8', finish: 'solid' },
      { id: 'grey', name: 'Selenite Grey', color: '#54585c', finish: 'metallic' },
      { id: 'red', name: 'Rubellite Red', color: '#5a0f1a', finish: 'metallic' },
      { id: 'blue', name: 'Hyper Blue Magno', color: '#1d4fa3', finish: 'matte' },
    ],
    wheels: [
      { id: 'black', name: 'Black', file: 'g63-wheel', rim: ['#1b1c1e', 0.34, 0.6, 1], swatch: '#1b1c1e' },
      { id: 'silver', name: 'Silver', file: 'g63-wheel', rim: ['#c4c6c9', 0.24, 1], swatch: '#c4c6c9' },
      { id: 'bronze', name: 'Bronze', file: 'g63-wheel', rim: ['#7a5630', 0.34, 0.85], swatch: '#7a5630' },
      { id: 'six', name: 'Six spoke, TE37 style', file: 'g63-six', rim: ['#7a5630', 0.36, 0.85, 1], swatch: '#7a5630' },
    ],
    trims: [{ id: 'roof', name: 'Roof', parts: ['roof'] }, { id: 'flares', name: 'Wheel arches', parts: ['flare'] }, { id: 'bumper', name: 'Front bumper', parts: ['bumper'] }],
    specs: [['Engine', '4.0 L twin-turbo V8, mild hybrid'], ['Power', '577 hp'], ['Length', '4,873 mm'], ['Width', '1,984 mm'], ['Height', '1,971 mm'], ['Wheelbase', '2,890 mm'], ['Track', '1,650 mm front, 1,654 mm rear'], ['Weight', '5,842 lb']],
    views: [
      { id: 'front', name: 'Front', at: [0.25, 0.86, 0], span: 5.3, yaw: 0.92, pitch: 0.12 },
      { id: 'side', name: 'Side', at: [-0.12, 0.95, 0], span: 5.6, yaw: 0, pitch: 0.05 },
      { id: 'back', name: 'Back', at: [-0.3, 0.9, 0], span: 5.2, yaw: -2.25, pitch: 0.14 },
      { id: 'face', name: 'Grille', at: [2.05, 0.82, 0], span: 3.1, yaw: 1.25, pitch: 0.08 },
      { id: 'wheel', name: 'Wheel', at: [1.445, 0.47, 0.95], span: 2, yaw: 0.35, pitch: 0.08 },
    ],
    from: [{ name: 'Mercedes-Benz', url: 'https://media.mercedes-benz.ch/download/44dc776f-916d-4b06-872f-4f8da7d31bd5/240326-eng-pi-mercedes-benz-g-class-fl.pdf' }, { name: 'KBB', url: 'https://www.kbb.com/mercedes-benz/mercedes-amg-g-class/2025/specs' }],
  },
  {
    id: 'wrangler', kind: 'Off-road', brand: 'Jeep', name: 'Wrangler Rubicon', years: '2026, 2 door', about: 'Seven slots, big tires, and panels that bolt on from the outside.',
    file: 'wrangler', axles: [1.2295, -1.2295], hub: 0.412, out: 0.799, tire: 'LT285/70 R17', bead: 0.216, plate: 'RUBICON', spare: [-2.106, 1.045, 0],
    // bare textured plastic, not gloss
    black: ['#1a1b1c', 0.62, 0], paint: { amber: ['#d4700c', 0.2, 0, 1], trim: ['#151617', 0.66, 0], gloss: ['#0c0d0e', 0.2, 0, 1] },
    colors: [
      { id: 'red', name: 'Firecracker Red', color: '#a10f16', finish: 'solid' },
      { id: 'yellow', name: 'High Velocity', color: '#e2b808', finish: 'solid' },
      { id: 'orange', name: "Punk'n", color: '#cf4a10', finish: 'metallic' },
      { id: 'green', name: 'Sarge Green', color: '#3a4130', finish: 'solid' },
      { id: 'blue', name: 'Hydro Blue', color: '#0f4fa0', finish: 'metallic' },
      { id: 'gobi', name: 'Gobi', color: '#b3a283', finish: 'solid' },
      { id: 'granite', name: 'Granite Crystal', color: '#4a4d50', finish: 'metallic' },
      { id: 'white', name: 'Bright White', color: '#ecedeb', finish: 'solid' },
      { id: 'black', name: 'Black', color: '#0b0b0c', finish: 'solid' },
    ],
    wheels: [
      { id: 'cut', name: 'Black with a cut face', file: 'wrangler-wheel', rim: ['#141517', 0.36, 0.2, 1], lip: ['#cfd1d4', 0.24, 1], swatch: '#8d9094' },
      { id: 'black', name: 'Black', file: 'wrangler-wheel', rim: ['#141517', 0.4, 0.3, 1], swatch: '#1b1c1e' },
      { id: 'bronze', name: 'Bronze', file: 'wrangler-wheel', rim: ['#6e4e2c', 0.4, 0.8], swatch: '#7a5630' },
      { id: 'ring', name: 'Bolted ring, beadlock style', file: 'wrangler-ring', rim: ['#18191b', 0.36, 0.5, 1], lip: ['#c9cbce', 0.28, 1], swatch: '#c9cbce' },
    ],
    trims: [{ id: 'roof', name: 'Hard top', parts: ['roof'] }, { id: 'flares', name: 'Fenders', parts: ['flare'] }, { id: 'bumper', name: 'Bumpers', parts: ['bumper'] }],
    kit: [
      { id: 'bumper', name: 'Front bumper', view: 'front', picks: [
        { id: 'stock', name: 'Factory', note: 'The one it came with' },
        { id: 'redrock', name: 'RedRock stubby', note: 'Steel, with a hoop, two lights and a winch', file: 'wrangler-winch', from: { name: 'ExtremeTerrain', url: 'https://www.extremeterrain.com/redrock-4x4-stubby-front-bumper-w-led-fog-lights-winch-mount-overrider-2018.html' } },
      ] },
      { id: 'top', name: 'Top', view: 'back', picks: [
        { id: 'stock', name: 'Factory', note: 'Three piece hardtop' },
        { id: 'halftop', name: 'Bestop Trektop Halftop', note: 'Black cloth over the seats, a flat cover behind', file: 'wrangler-halftop', quiet: 'roof', from: { name: 'Quadratec', url: 'https://www.quadratec.com/products/bestop-trektop-halftop-wrangler-jl' } },
        { id: 'off', name: 'Top off', note: 'Open to the sky', quiet: 'roof' },
      ] },
    ],
    specs: [['Engine', '2.0 L turbo four or 3.6 L V6'], ['Power', '270 hp or 285 hp'], ['Length', '166.8 in'], ['Width', '73.9 in'], ['Height', '73.6 in'], ['Wheelbase', '96.8 in'], ['Clearance', '10.8 in'], ['Tires', 'LT285/70R17'], ['Weight', '4,309 lb']],
    views: [
      { id: 'front', name: 'Front', at: [0.08, 0.84, 0], span: 5, yaw: 0.92, pitch: 0.12 },
      { id: 'side', name: 'Side', at: [-0.1, 0.92, 0], span: 5.2, yaw: 0, pitch: 0.05 },
      { id: 'back', name: 'Back', at: [-0.4, 0.86, 0], span: 4.9, yaw: -2.25, pitch: 0.14 },
      { id: 'face', name: 'Grille', at: [1.75, 0.82, 0], span: 2.9, yaw: 1.25, pitch: 0.08 },
      { id: 'wheel', name: 'Wheel', at: [1.23, 0.5, 0.95], span: 2, yaw: 0.35, pitch: 0.08 },
    ],
    from: [{ name: 'KBB', url: 'https://www.kbb.com/jeep/wrangler/2026/specs' }, { name: 'Cars.com', url: 'https://www.cars.com/research/jeep-wrangler-2026/specs/480325' }, { name: 'AutomotiveTouchup (paint names)', url: 'https://www.automotivetouchup.com/touch-up-paint/jeep/2025/wrangler' }],
  },
  {
    id: 'raptor', kind: 'Pickup', brand: 'Ford', name: 'F-150 Raptor', years: '2021, 37 pack', about: 'Wide black arches, 37 inch tires, a honeycomb grille and a silver plate under the front bumper.',
    file: 'raptor', axles: [1.8465, -1.8465], hub: 0.457, out: 0.941, tire: '37x12.5 R17', bead: 0.216, plate: 'RAPTOR',
    black: ['#1f2022', 0.46, 0, 0.25], start: ['flares', 'bumpers'], paint: { flare: ['#1d1e20', 0.5, 0], bumper: ['#2a2b2e', 0.42, 0.3], trim: ['#17181a', 0.58, 0], lens: ['#c6cace', 0.14, 0.5, 1] },
    colors: [
      { id: 'orange', name: 'Code Orange', color: '#d63a14', finish: 'metallic' },
      { id: 'red', name: 'Rapid Red', color: '#7d0f16', finish: 'metallic' },
      { id: 'blue', name: 'Antimatter Blue', color: '#16283f', finish: 'metallic' },
      { id: 'leadfoot', name: 'Lead Foot', color: '#6b6e6e', finish: 'solid' },
      { id: 'silver', name: 'Iconic Silver', color: '#a9adb0', finish: 'metallic' },
      { id: 'white', name: 'Oxford White', color: '#ecedeb', finish: 'solid' },
      { id: 'black', name: 'Agate Black', color: '#0b0b0d', finish: 'metallic' },
    ],
    wheels: [
      { id: 'grey', name: 'Dark grey', file: 'raptor-wheel', rim: ['#5d6064', 0.3, 0.85, 1], lip: ['#3c3e41', 0.36, 0.85], swatch: '#5d6064' },
      { id: 'black', name: 'Black', file: 'raptor-wheel', rim: ['#1b1c1e', 0.36, 0.5, 1], lip: ['#1b1c1e', 0.4, 0.5], swatch: '#1b1c1e' },
      { id: 'silver', name: 'Black with a silver ring', file: 'raptor-wheel', rim: ['#1b1c1e', 0.36, 0.5, 1], lip: ['#c4c6c9', 0.26, 1], swatch: '#c4c6c9' },
      { id: 'ring', name: 'Bolted ring, beadlock style', file: 'raptor-ring', rim: ['#1b1c1e', 0.4, 0.5, 1], lip: ['#8d9093', 0.3, 0.95], swatch: '#8d9093' },
      { id: 'six', name: 'Six spoke, TE37 style', file: 'raptor-six', rim: ['#7a5630', 0.36, 0.85, 1], swatch: '#7a5630' },
    ],
    trims: [{ id: 'flares', name: 'Wheel arches', parts: ['flare'] }, { id: 'bumpers', name: 'Bumpers', parts: ['bumper'] }, { id: 'hood', name: 'Hood', parts: ['hood'] }, { id: 'roof', name: 'Roof', parts: ['roof'] }],
    kit: [
      { id: 'bumper', name: 'Front bumper', view: 'front', picks: [
        { id: 'stock', name: 'Factory', note: 'The one it came with' },
        { id: 'bomber', name: 'ADD Bomber', note: 'Flat steel plates around two rows of lights', file: 'raptor-steel', from: { name: 'Addictive Desert Designs', url: 'https://www.addictivedesertdesigns.com/2021-bomber-raptor-front-bumper-light-bars' } },
      ] },
    ],
    specs: [['Engine', '3.5 L twin turbo V6'], ['Power', '450 hp'], ['Torque', '510 lb-ft'], ['Length', '232.6 in'], ['Width', '86.6 in'], ['Height', 'Up to 80.7 in'], ['Wheelbase', '145.4 in'], ['Tires', '37x12.5R17'], ['Weight', 'From 5,740 lb']],
    views: [
      { id: 'front', name: 'Front', at: [0.1, 0.86, 0], span: 7.2, yaw: 0.85, pitch: 0.1 },
      { id: 'side', name: 'Side', at: [-0.1, 0.96, 0], span: 7.4, yaw: 0, pitch: 0.04 },
      { id: 'back', name: 'Back', at: [-0.3, 0.9, 0], span: 7, yaw: -2.3, pitch: 0.12 },
      { id: 'face', name: 'Grille', at: [2.6, 0.85, 0], span: 3.8, yaw: 1.2, pitch: 0.06 },
      { id: 'wheel', name: 'Wheel', at: [1.8465, 0.5, 1.05], span: 2.4, yaw: 0.35, pitch: 0.06 },
    ],
    from: [{ name: 'Cars.com', url: 'https://www.cars.com/research/ford-f_150-2021/specs/422238/' }, { name: 'Wikipedia (size)', url: 'https://en.wikipedia.org/wiki/Ford_Raptor' }],
  },
  {
    id: 'challenger', kind: 'Muscle', brand: 'Dodge', name: 'Challenger Hellcat', years: '2023, Widebody', about: 'A long hood with two scoops, four round lights and flares over wide tires.',
    file: 'challenger', axles: [1.475, -1.475], hub: 0.361, out: 0.846, tire: '305/35 ZR20', bead: 0.254, plate: 'HELLCAT',
    black: ['#121314', 0.5, 0.1], start: ['wing'], paint: { amber: ['#d4700c', 0.2, 0, 1], trim: ['#17181a', 0.55, 0] },
    colors: [
      { id: 'mango', name: 'Go Mango', color: '#d4500c', finish: 'metallic' },
      { id: 'plum', name: 'Plum Crazy', color: '#3f1a6b', finish: 'metallic' },
      { id: 'b5', name: 'B5 Blue', color: '#1263b0', finish: 'metallic' },
      { id: 'torred', name: 'TorRed', color: '#b30d12', finish: 'solid' },
      { id: 'sublime', name: 'Sublime', color: '#6fae12', finish: 'metallic' },
      { id: 'f8', name: 'F8 Green', color: '#26352a', finish: 'metallic' },
      { id: 'destroyer', name: 'Destroyer Grey', color: '#85898b', finish: 'solid' },
      { id: 'white', name: 'White Knuckle', color: '#ecedeb', finish: 'solid' },
      { id: 'black', name: 'Pitch Black', color: '#0b0b0c', finish: 'solid' },
    ],
    wheels: [
      { id: 'black', name: 'Black', file: 'challenger-wheel', rim: ['#18191b', 0.36, 0.5, 1], swatch: '#1b1c1e' },
      { id: 'silver', name: 'Silver', file: 'challenger-wheel', rim: ['#c4c6c9', 0.24, 1], swatch: '#c4c6c9' },
      { id: 'bronze', name: 'Bronze', file: 'challenger-wheel', rim: ['#6b4a28', 0.36, 0.85], swatch: '#7a5630' },
      { id: 'six', name: 'Six spoke, TE37 style', file: 'challenger-six', rim: ['#7a5630', 0.36, 0.85, 1], swatch: '#7a5630' },
      { id: 'y', name: 'Split spoke, BBS SR style', file: 'challenger-y', rim: ['#6a6d71', 0.3, 0.9, 1], swatch: '#6a6d71' },
    ],
    trims: [{ id: 'hood', name: 'Hood', parts: ['hood'] }, { id: 'roof', name: 'Roof', parts: ['roof'] }, { id: 'wing', name: 'Spoiler', parts: ['wing'] }],
    kit: [
      { id: 'chin', name: 'Front splitter', view: 'front', picks: [
        { id: 'stock', name: 'Factory', note: 'The short lip it came with' },
        { id: 'vzw', name: 'VZW chin splitter', note: 'Textured black, held by two rods', file: 'challenger-chin', from: { name: 'AmericanMuscle', url: 'https://americanmuscle.com/challenger-front-chin-splitter-textured-black-vz101847.html' } },
      ] },
      { id: 'wicker', name: 'Spoiler edge', view: 'back', picks: [
        { id: 'stock', name: 'Factory', note: 'The spoiler on its own' },
        { id: 'v3r', name: 'V3R wicker bill', note: 'A gloss black strip that stands up on the edge', file: 'challenger-wicker', from: { name: 'AmericanMuscle', url: 'https://www.americanmuscle.com/challenger-v3r-wicker-bill-hellcat-redeye-spoiler-add-on-gloss-black-vz102289-gb.html' } },
      ] },
    ],
    specs: [['Engine', '6.2 L supercharged V8'], ['Power', '717 hp'], ['Length', '197.5 in'], ['Wheelbase', '116 in'], ['Clearance', '4.5 in'], ['Tires', '305/35ZR20'], ['Weight', '4,446 lb']],
    views: [
      { id: 'front', name: 'Front', at: [0.1, 0.56, 0], span: 5.6, yaw: 0.85, pitch: 0.13 },
      { id: 'side', name: 'Side', at: [-0.15, 0.68, 0], span: 5.9, yaw: 0, pitch: 0.05 },
      { id: 'back', name: 'Back', at: [-0.3, 0.6, 0], span: 5.5, yaw: -2.3, pitch: 0.15 },
      { id: 'face', name: 'Grille', at: [2.2, 0.56, 0], span: 3, yaw: 1.25, pitch: 0.1 },
      { id: 'wheel', name: 'Wheel', at: [1.475, 0.42, 0.95], span: 2, yaw: 0.35, pitch: 0.08 },
    ],
    from: [{ name: 'KBB', url: 'https://www.kbb.com/dodge/challenger/2023/specs/' }, { name: 'Cars.com', url: 'https://www.cars.com/research/dodge-challenger-2023/specs/434624' }, { name: 'Apex (tire size)', url: 'https://apexwheels.com/gallery/dodge/challenger/widebody/1152' }, { name: 'AutomotiveTouchup (paint names)', url: 'https://www.automotivetouchup.com/touch-up-paint/dodge/2023/challenger' }],
  },
  {
    id: 'mustang', kind: 'Muscle', brand: 'Ford', name: 'Mustang GT', years: '2024 on, Performance Pack', about: 'A long hood with a vent in it, three bars in every light and wide hips over the back wheels.',
    file: 'mustang', axles: [1.36, -1.36], hub: 0.339, out: 0.784, tire: '275/40 R19', bead: 0.241, plate: 'MUSTANG',
    black: ['#101113', 0.3, 0, 1], start: [], paint: { amber: ['#3a2410', 0.25, 0, 1], trim: ['#1a1b1d', 0.55, 0] },
    colors: [
      { id: 'grabber', name: 'Grabber Blue', color: '#0a62c4', finish: 'solid' },
      { id: 'race', name: 'Race Red', color: '#b80d14', finish: 'solid' },
      { id: 'vapor', name: 'Vapor Blue', color: '#8fa3b0', finish: 'metallic' },
      { id: 'atlas', name: 'Atlas Blue', color: '#123a78', finish: 'metallic' },
      { id: 'magenta', name: 'Molten Magenta', color: '#7a1238', finish: 'metallic' },
      { id: 'peel', name: 'Yellow Peel', color: '#e8b80c', finish: 'solid' },
      { id: 'carbon', name: 'Carbonized Gray', color: '#4a4d50', finish: 'metallic' },
      { id: 'silver', name: 'Iconic Silver', color: '#a9adb0', finish: 'metallic' },
      { id: 'white', name: 'Oxford White', color: '#ecedeb', finish: 'solid' },
      { id: 'black', name: 'Shadow Black', color: '#0b0b0c', finish: 'solid' },
    ],
    wheels: [
      { id: 'black', name: 'Black', file: 'mustang-wheel', rim: ['#1b1c1e', 0.36, 0.5, 1], swatch: '#1b1c1e' },
      { id: 'grey', name: 'Dark grey', file: 'mustang-wheel', rim: ['#4b4e52', 0.32, 0.8, 1], swatch: '#5a5d61' },
      { id: 'silver', name: 'Silver', file: 'mustang-wheel', rim: ['#c4c6c9', 0.24, 1], swatch: '#c4c6c9' },
      { id: 'six', name: 'Six spoke, TE37 style', file: 'mustang-six', rim: ['#7a5630', 0.36, 0.85, 1], swatch: '#7a5630' },
      { id: 'y', name: 'Split spoke, BBS SR style', file: 'mustang-y', rim: ['#6a6d71', 0.3, 0.9, 1], swatch: '#6a6d71' },
    ],
    trims: [{ id: 'hood', name: 'Hood', parts: ['hood'] }, { id: 'roof', name: 'Roof', parts: ['roof'] }, { id: 'wing', name: 'Trunk', parts: ['wing'] }],
    kit: [
      { id: 'spoiler', name: 'Spoiler', view: 'back', picks: [
        { id: 'stock', name: 'Factory', note: 'A clean trunk' },
        { id: 'gt', name: 'Performance Pack style', note: 'Matte black with a carbon flap standing on it', file: 'mustang-spoiler', from: { name: 'AmericanMuscle', url: 'https://www.americanmuscle.com/mustang-gt-performance-pack-style-rear-spoiler-gurney-flap-spoiler-891-abs-splitter-752-bkcf.html' } },
      ] },
      { id: 'skirts', name: 'Side skirts', view: 'side', picks: [
        { id: 'stock', name: 'Factory', note: 'Plain rockers' },
        { id: 'carbon', name: 'Carbonaddons carbon', note: 'Real carbon, with a small fin ahead of each back wheel', file: 'mustang-skirts', from: { name: 'AmericanMuscle', url: 'https://www.americanmuscle.com/carbonaddons-mustang-side-skirts-with-winglets-carbon-fiber-c1s4-m650-0716.html' } },
      ] },
    ],
    specs: [['Engine', '5.0 L V8'], ['Power', '480 hp'], ['Length', '189.4 in'], ['Width', '75.4 in'], ['Height', '55.0 in'], ['Wheelbase', '107 in'], ['Track', '62.0 in front, 64.7 in rear'], ['Tires', '255/40R19 front, 275/40R19 rear'], ['Weight', '3,827 lb']],
    views: [
      { id: 'front', name: 'Front', at: [0.1, 0.54, 0], span: 5.4, yaw: 0.85, pitch: 0.13 },
      { id: 'side', name: 'Side', at: [-0.08, 0.64, 0], span: 5.7, yaw: 0, pitch: 0.05 },
      { id: 'back', name: 'Back', at: [-0.3, 0.58, 0], span: 5.3, yaw: -2.3, pitch: 0.15 },
      { id: 'face', name: 'Grille', at: [2.05, 0.5, 0], span: 2.9, yaw: 1.2, pitch: 0.1 },
      { id: 'wheel', name: 'Wheel', at: [1.36, 0.4, 0.9], span: 1.9, yaw: 0.35, pitch: 0.08 },
    ],
    from: [{ name: 'Ford technical specifications (dealer copy)', url: 'https://ffperformance.co/wp-content/uploads/2023/04/2024-mustang-technical-specifications.pdf' }, { name: 'KBB', url: 'https://www.kbb.com/ford/mustang/2025/specs/' }, { name: 'AutomotiveTouchup (paint names)', url: 'https://www.automotivetouchup.com/touch-up-paint/ford/2025/mustang' }],
  },
  {
    id: 'porsche', kind: 'Rear engine', brand: 'Porsche', name: '911 Carrera S', years: '992, from 2025', about: 'Round headlights, wide hips and one roofline that runs all the way to the back bumper.',
    file: 'p911', axles: [1.225, -1.225], hub: 0.351, out: 0.757, front: { hub: 0.333, size: 0.949 }, tire: '305/30 R21', bead: 0.267, plate: '911',
    black: ['#0e0f11', 0.24, 0, 1], start: [], paint: { trim: ['#17181a', 0.55, 0], frame: ['#8d9195', 0.24, 0.9], amber: ['#d2560a', 0.14, 0, 1], chrome: ['#d5d7d9', 0.12, 1] },
    colors: [
      { id: 'guards', name: 'Guards Red', color: '#c20d14', finish: 'solid' },
      { id: 'yellow', name: 'Racing Yellow', color: '#f2c500', finish: 'solid' },
      { id: 'silver', name: 'GT Silver', color: '#a3a7aa', finish: 'metallic' },
      { id: 'gentian', name: 'Gentian Blue', color: '#142a52', finish: 'metallic' },
      { id: 'shark', name: 'Shark Blue', color: '#0f55b8', finish: 'solid' },
      { id: 'lugano', name: 'Lugano Blue', color: '#1f5fc4', finish: 'solid' },
      { id: 'vanadium', name: 'Vanadium Grey', color: '#5b5e67', finish: 'metallic' },
      { id: 'oak', name: 'Oak Green', color: '#1f3428', finish: 'metallic' },
      { id: 'slate', name: 'Slate Grey Neo', color: '#54585a', finish: 'solid' },
    ],
    wheels: [
      { id: 'cut', name: 'Black with a cut face', file: 'p911-wheel', rim: ['#141517', 0.34, 0.3, 1], lip: ['#cfd1d4', 0.24, 1], swatch: '#b9bcbf' },
      { id: 'black', name: 'Black', file: 'p911-wheel', rim: ['#141517', 0.34, 0.3, 1], lip: ['#1b1c1e', 0.3, 0.5], swatch: '#1b1c1e' },
      { id: 'gold', name: 'Gold', file: 'p911-wheel', rim: ['#6d5630', 0.36, 0.85, 1], lip: ['#a98a4e', 0.3, 0.95], swatch: '#a98a4e' },
      { id: 'six', name: 'Six spoke, TE37 style', file: 'p911-six', rim: ['#7a5630', 0.36, 0.85, 1], swatch: '#7a5630' },
      { id: 'y', name: 'Split spoke, BBS SR style', file: 'p911-y', rim: ['#6a6d71', 0.3, 0.9, 1], swatch: '#6a6d71' },
    ],
    trims: [{ id: 'roof', name: 'Roof', parts: ['roof'] }, { id: 'hood', name: 'Hood', parts: ['hood'] }],
    kit: [
      { id: 'tail', name: 'Rear spoiler', view: 'back', picks: [
        { id: 'stock', name: 'Factory', note: 'Folded flat into the engine lid' },
        { id: 'techart', name: 'TECHART Rear Spoiler III', note: 'A fixed tail with a carbon lip and a duct', file: 'p911-tail', from: { name: 'TECHART', url: 'https://www.techart.de/en/models/911/techart-for-992/exterior/' } },
      ] },
    ],
    specs: [['Engine', '3.0 L twin turbo flat six, behind the back wheels'], ['Power', '473 hp'], ['Length', '178.8 in'], ['Width', '72.9 in'], ['Height', '51.3 in'], ['Wheelbase', '96.5 in'], ['Tires', '245/35 R20 front, 305/30 R21 rear'], ['Weight', '3,424 lb']],
    views: [
      { id: 'front', name: 'Front', at: [0.1, 0.55, 0], span: 5.2, yaw: 0.85, pitch: 0.13 },
      { id: 'side', name: 'Side', at: [0, 0.62, 0], span: 5.6, yaw: 0, pitch: 0.05 },
      { id: 'back', name: 'Back', at: [-0.3, 0.6, 0], span: 5, yaw: -2.3, pitch: 0.17 },
      { id: 'lamp', name: 'Headlight', at: [1.65, 0.62, 0.6], span: 1.5, yaw: 0.9, pitch: 0.3 },
      { id: 'grille', name: 'Engine grille', at: [-1.7, 0.85, 0], span: 2.3, yaw: -2.6, pitch: 0.5 },
      { id: 'wheel', name: 'Wheel', at: [-1.225, 0.4, 0.85], span: 1.8, yaw: -0.3, pitch: 0.08 },
    ],
    from: [{ name: 'Stuttcars', url: 'https://www.stuttcars.com/porsche-911-carrera-s-coupe-992-2025-specifications-performance/' }, { name: 'Porsche', url: 'https://newsroom.porsche.com/en_US/2025/products/porsche-911-carrera-s-and-cabriolet-38321.html' }],
  },
  {
    id: 'corvette', kind: 'Mid engine', brand: 'Chevrolet', name: 'Corvette Stingray', years: 'C8, from 2020', about: 'The engine sits behind the seats, under the glass. A black boomerang behind each door feeds it air.',
    file: 'c8', axles: [1.361, -1.361], hub: 0.34, out: 0.78, front: { hub: 0.322, size: 0.947 }, tire: '305/30 R20', bead: 0.254, plate: 'CORVETTE',
    black: ['#0e0f11', 0.24, 0, 1], start: ['wing', 'blade'], paint: { trim: ['#17181a', 0.55, 0], frame: ['#a9aaab', 0.2, 1], amber: ['#d2560a', 0.14, 0, 1] },
    colors: [
      { id: 'torch', name: 'Torch Red', color: '#b4101a', finish: 'solid' },
      { id: 'white', name: 'Arctic White', color: '#e9ebeb', finish: 'solid' },
      { id: 'black', name: 'Black', color: '#0b0c0e', finish: 'solid' },
      { id: 'rapid', name: 'Rapid Blue', color: '#1f7fd1', finish: 'solid' },
      { id: 'riptide', name: 'Riptide Blue', color: '#1a4aa0', finish: 'metallic' },
      { id: 'purple', name: 'Hysteria Purple', color: '#3a1f63', finish: 'metallic' },
      { id: 'cacti', name: 'Cacti Green', color: '#5a6549', finish: 'metallic' },
      { id: 'gray', name: 'Sea Wolf Gray', color: '#6d7274', finish: 'solid' },
      { id: 'silver', name: 'Blade Silver', color: '#a6abb0', finish: 'metallic' },
    ],
    wheels: [
      { id: 'black', name: 'Black', file: 'c8-wheel', rim: ['#17181a', 0.26, 0.5, 1], swatch: '#1b1c1e' },
      { id: 'silver', name: 'Silver', file: 'c8-wheel', rim: ['#b4b7ba', 0.28, 0.9, 1], swatch: '#b4b7ba' },
      { id: 'bronze', name: 'Bronze', file: 'c8-wheel', rim: ['#6b5039', 0.32, 0.9, 1], swatch: '#6b5039' },
      { id: 'six', name: 'Six spoke, TE37 style', file: 'c8-six', rim: ['#7a5630', 0.36, 0.85, 1], swatch: '#7a5630' },
      { id: 'y', name: 'Split spoke, BBS SR style', file: 'c8-y', rim: ['#6a6d71', 0.3, 0.9, 1], swatch: '#6a6d71' },
    ],
    trims: [{ id: 'roof', name: 'Roof', parts: ['roof'] }, { id: 'hood', name: 'Hood', parts: ['hood'] }, { id: 'wing', name: 'Spoiler', parts: ['wing'] }, { id: 'blade', name: 'Side blades', parts: ['flare'] }],
    kit: [
      { id: 'wing', name: 'Wing', view: 'back', picks: [
        { id: 'stock', name: 'Factory', note: 'The low spoiler it came with' },
        { id: 'high', name: 'High wing', note: 'The tall one, on four posts', file: 'c8-highwing', from: { name: 'AmericanMuscle', url: 'https://www.americanmuscle.com/corvette-high-wing-spoiler-carbon-flash-metallic-spoiler-268-abs.html' } },
      ] },
    ],
    specs: [['Engine', '6.2 L V8, behind the seats'], ['Power', '490 hp, 495 with the sport exhaust'], ['Length', '182.3 in'], ['Width', '76.1 in'], ['Height', '48.6 in'], ['Wheelbase', '107.2 in'], ['Tires', '245/35 R19 front, 305/30 R20 rear']],
    views: [
      { id: 'front', name: 'Front', at: [0.1, 0.5, 0], span: 5.4, yaw: 0.85, pitch: 0.13 },
      { id: 'side', name: 'Side', at: [0, 0.6, 0], span: 5.7, yaw: 0, pitch: 0.05 },
      { id: 'back', name: 'Back', at: [-0.3, 0.55, 0], span: 5.2, yaw: -2.3, pitch: 0.17 },
      { id: 'blade', name: 'Air intake', at: [-0.4, 0.58, 0.85], span: 2, yaw: 0.45, pitch: 0.12 },
      { id: 'hatch', name: 'Engine glass', at: [-1.2, 0.95, 0], span: 2.6, yaw: -2.4, pitch: 0.6 },
      { id: 'wheel', name: 'Wheel', at: [-1.361, 0.4, 0.85], span: 1.8, yaw: -0.3, pitch: 0.08 },
    ],
    from: [{ name: 'Cars.com', url: 'https://www.cars.com/research/chevrolet-corvette-2026/specs/475563/' }, { name: 'Wikipedia', url: 'https://en.wikipedia.org/wiki/Chevrolet_Corvette_(C8)' }],
  },
  {
    id: 'm3', kind: 'Sedan', brand: 'BMW', name: 'M3 Competition', years: 'G80, from 2025', about: 'Two tall grilles, wide arches, a vent behind each front wheel and four pipes.',
    file: 'm3', axles: [1.4285, -1.4285], hub: 0.333, out: 0.768, tire: '285/30 R20', bead: 0.254, plate: 'M3',
    start: [], paint: { trim: ['#17181a', 0.55, 0], amber: ['#d2560a', 0.14, 0, 1], frame: ['#3a3b3e', 0.22, 0.9] },
    colors: [
      { id: 'green', name: 'Isle of Man Green', color: '#0c5a41', finish: 'metallic' },
      { id: 'yellow', name: 'Sao Paulo Yellow', color: '#d8d400', finish: 'solid' },
      { id: 'red', name: 'Toronto Red', color: '#a3121b', finish: 'metallic' },
      { id: 'blue', name: 'Portimao Blue', color: '#123f8f', finish: 'metallic' },
      { id: 'brooklyn', name: 'Brooklyn Grey', color: '#8d949a', finish: 'metallic' },
      { id: 'skyscraper', name: 'Skyscraper Grey', color: '#6f7274', finish: 'metallic' },
      { id: 'tanzanite', name: 'Tanzanite Blue II', color: '#16203c', finish: 'metallic' },
      { id: 'black', name: 'Black Sapphire', color: '#0d0e11', finish: 'metallic' },
      { id: 'white', name: 'Alpine White', color: '#e8eaea', finish: 'solid' },
    ],
    wheels: [
      { id: 'cut', name: 'Black with a cut face', file: 'm3-wheel', rim: ['#141517', 0.34, 0.3, 1], lip: ['#cfd1d4', 0.24, 1], swatch: '#b9bcbf' },
      { id: 'black', name: 'Black', file: 'm3-wheel', rim: ['#141517', 0.34, 0.3, 1], lip: ['#1b1c1e', 0.3, 0.5], swatch: '#1b1c1e' },
      { id: 'bronze', name: 'Bronze', file: 'm3-wheel', rim: ['#5d4632', 0.36, 0.85, 1], lip: ['#6b5039', 0.32, 0.9], swatch: '#6b5039' },
      { id: 'six', name: 'Six spoke, TE37 style', file: 'm3-six', rim: ['#7a5630', 0.36, 0.85, 1], swatch: '#7a5630' },
      { id: 'y', name: 'Split spoke, BBS SR style', file: 'm3-y', rim: ['#6a6d71', 0.3, 0.9, 1], swatch: '#6a6d71' },
    ],
    trims: [{ id: 'roof', name: 'Roof', parts: ['roof'] }, { id: 'hood', name: 'Hood', parts: ['hood'] }],
    kit: [
      { id: 'lip', name: 'Front lip', view: 'front', picks: [
        { id: 'stock', name: 'Factory', note: 'The bumper on its own' },
        { id: 'mperf', name: 'M Performance splitter', note: 'Carbon, made by BMW', file: 'm3-splitter', from: { name: 'BimmerWorld', url: 'https://www.bimmerworld.com/Body-Aero/M-Performance-Carbon-Splitter-G80-G82-51192475168.html' } },
      ] },
    ],
    specs: [['Engine', '3.0 L twin turbo six'], ['Power', '503 hp, 523 hp with xDrive'], ['Length', '189.1 in'], ['Width', '74.3 in'], ['Height', '56.6 in'], ['Wheelbase', '112.5 in'], ['Track', '63.7 in front, 63.2 in rear'], ['Tires', '275/35 R19 front, 285/30 R20 rear'], ['Weight', '3,891 lb, 3,990 lb with xDrive']],
    views: [
      { id: 'front', name: 'Front', at: [0.1, 0.56, 0], span: 5.5, yaw: 0.85, pitch: 0.13 },
      { id: 'side', name: 'Side', at: [0, 0.66, 0], span: 5.8, yaw: 0, pitch: 0.05 },
      { id: 'back', name: 'Back', at: [-0.3, 0.6, 0], span: 5.4, yaw: -2.3, pitch: 0.15 },
      { id: 'face', name: 'Grille', at: [2.05, 0.48, 0], span: 2.9, yaw: 1.2, pitch: 0.1 },
      { id: 'wheel', name: 'Wheel', at: [1.4285, 0.4, 0.85], span: 1.8, yaw: 0.35, pitch: 0.08 },
    ],
    from: [{ name: 'BMW', url: 'https://newsroom.bmwgroup.com/americas/the-new-2025-bmw-m3' }],
  },
  {
    id: 'skyline', kind: 'Tuner', brand: 'Nissan', name: 'Skyline GT-R', years: 'R34 V-Spec II, from 2000', about: 'Four round tail lights, a tall wing and one small scoop in the hood. The driver sits on the right.',
    file: 'skyline', axles: [1.3325, -1.3325], hub: 0.318, out: 0.742, tire: '245/40 R18', bead: 0.229, plate: 'SKYLINE',
    black: ['#101113', 0.28, 0, 1], start: [], paint: { amber: ['#d2560a', 0.14, 0, 1], trim: ['#17181a', 0.55, 0] },
    colors: [
      { id: 'bayside', name: 'Bayside Blue', color: '#0c4fb5', finish: 'metallic' },
      { id: 'purple2', name: 'Midnight Purple II', color: '#3a2a6b', finish: 'metallic' },
      { id: 'purple3', name: 'Midnight Purple III', color: '#4a2f86', finish: 'metallic' },
      { id: 'jade', name: 'Millennium Jade', color: '#7f8a72', finish: 'metallic' },
      { id: 'yellow', name: 'Lightning Yellow', color: '#e6bd12', finish: 'solid' },
      { id: 'red', name: 'Active Red', color: '#b3121a', finish: 'solid' },
      { id: 'silver', name: 'Sonic Silver', color: '#a3a7ab', finish: 'metallic' },
      { id: 'pearl', name: 'White Pearl', color: '#e9e9e4', finish: 'solid' },
      { id: 'black', name: 'Black Pearl', color: '#0c0c0f', finish: 'metallic' },
    ],
    wheels: [
      { id: 'grey', name: 'Dark grey', file: 'skyline-wheel', rim: ['#77756f', 0.3, 0.9, 1], swatch: '#77756f' },
      { id: 'silver', name: 'Silver', file: 'skyline-wheel', rim: ['#c4c6c9', 0.24, 1], swatch: '#c4c6c9' },
      { id: 'black', name: 'Black', file: 'skyline-wheel', rim: ['#1b1c1e', 0.36, 0.5, 1], swatch: '#1b1c1e' },
      { id: 'six', name: 'Six spoke, TE37 style', file: 'skyline-six', rim: ['#7a5630', 0.36, 0.85, 1], swatch: '#7a5630' },
      { id: 'y', name: 'Split spoke, BBS SR style', file: 'skyline-y', rim: ['#6a6d71', 0.3, 0.9, 1], swatch: '#6a6d71' },
    ],
    trims: [{ id: 'hood', name: 'Hood', parts: ['hood'] }, { id: 'roof', name: 'Roof', parts: ['roof'] }, { id: 'wing', name: 'Wing', parts: ['wing'] }],
    kit: [
      { id: 'nose', name: 'Front end', view: 'front', picks: [
        { id: 'stock', name: 'Factory', note: 'V-Spec II bumper and fenders' },
        { id: 'ztune', name: 'Z-Tune style', note: 'Wide fenders, open intercooler and a carbon splitter', file: 'skyline-ztune' },
      ] },
      { id: 'hood', name: 'Hood', view: 'front', picks: [
        { id: 'stock', name: 'Factory', note: 'One small scoop on the left' },
        { id: 'vented', name: 'Vented', note: 'Five slats that let hot air out', file: 'skyline-vented' },
      ] },
      { id: 'wing', name: 'Wing', view: 'back', picks: [
        { id: 'stock', name: 'Factory', note: 'The one it came with' },
        { id: 'gt', name: 'GT wing, Voltex style', note: 'Carbon, 1,600 mm wide', file: 'skyline-gtwing', quiet: 'wing' },
        { id: 'none', name: 'None', note: 'Bare trunk', quiet: 'wing' },
      ] },
    ],
    specs: [['Engine', '2.6 L twin turbo six'], ['Power', '280 PS advertised'], ['Length', '181.1 in'], ['Width', '70.1 in'], ['Height', '53.5 in'], ['Wheelbase', '104.9 in'], ['Track', '58.3 in front, 58.7 in rear'], ['Tires', '245/40ZR18'], ['Weight', '3,439 lb']],
    views: [
      { id: 'front', name: 'Front', at: [0.1, 0.54, 0], span: 5.2, yaw: 0.85, pitch: 0.13 },
      { id: 'side', name: 'Side', at: [0, 0.64, 0], span: 5.5, yaw: 0, pitch: 0.05 },
      { id: 'back', name: 'Back', at: [-0.3, 0.6, 0], span: 5.1, yaw: -2.3, pitch: 0.15 },
      { id: 'face', name: 'Grille', at: [2.0, 0.48, 0], span: 2.8, yaw: 1.2, pitch: 0.1 },
      { id: 'wheel', name: 'Wheel', at: [1.3325, 0.38, 0.85], span: 1.8, yaw: 0.35, pitch: 0.08 },
    ],
    from: [{ name: 'Nissan Heritage Collection', url: 'https://www.nissan-global.com/EN/HERITAGE_COLLECTION/280_skyline_gt-r_v-spec_ii.html' }, { name: 'Wikipedia', url: 'https://en.wikipedia.org/wiki/Nissan_Skyline_GT-R' }, { name: 'ANT (paint names)', url: 'https://ant-llc.co.jp/car/color_code/nissan/gtr/' }],
  },
  {
    id: 'camaro69', kind: 'Classic', brand: 'Chevrolet', name: 'Camaro', years: '1969', about: 'Chrome bumpers, a pointed grille, four slots behind the door and two wide stripes.',
    file: 'camaro69', axles: [1.3715, -1.3715], hub: 0.322, out: 0.757, tire: 'P225/60 R15', bead: 0.191, plate: 'CAMARO',
    start: ['stripe'], paint: { amber: ['#d4700c', 0.2, 0, 1], frame: ['#8b8f92', 0.3, 0.6], caliper: ['#3a3b3d', 0.5, 0.6], chrome: ['#e2e3e5', 0.07, 1] },
    colors: [
      { id: 'hugger', name: 'Hugger Orange', color: '#cf3f0c', finish: 'solid' },
      { id: 'lemans', name: 'LeMans Blue', color: '#0f3a80', finish: 'metallic' },
      { id: 'daytona', name: 'Daytona Yellow', color: '#e3b50a', finish: 'solid' },
      { id: 'butternut', name: 'Butternut Yellow', color: '#e3d68c', finish: 'solid' },
      { id: 'garnet', name: 'Garnet Red', color: '#8e0f16', finish: 'solid' },
      { id: 'fathom', name: 'Fathom Green', color: '#12382c', finish: 'metallic' },
      { id: 'cortez', name: 'Cortez Silver', color: '#a3a7aa', finish: 'metallic' },
      { id: 'dover', name: 'Dover White', color: '#eceae2', finish: 'solid' },
      { id: 'tuxedo', name: 'Tuxedo Black', color: '#0b0b0c', finish: 'solid' },
    ],
    wheels: [
      { id: 'grey', name: 'Grey spokes, polished lip', file: 'camaro69-wheel', rim: ['#55585c', 0.42, 0.6], lip: ['#dcdde0', 0.1, 1], swatch: '#7d8185' },
      { id: 'polished', name: 'Polished', file: 'camaro69-wheel', rim: ['#d4d5d8', 0.16, 1], lip: ['#dcdde0', 0.1, 1], swatch: '#d4d5d8' },
      { id: 'black', name: 'Black spokes, polished lip', file: 'camaro69-wheel', rim: ['#141517', 0.4, 0.2, 1], lip: ['#dcdde0', 0.1, 1], swatch: '#1b1c1e' },
      { id: 'slot', name: 'Slot mag, silver', file: 'camaro69-slot', rim: ['#c4c6c9', 0.24, 1], swatch: '#c4c6c9' },
    ],
    trims: [{ id: 'stripe', name: 'Stripes', parts: ['stripe'] }, { id: 'roof', name: 'Roof', parts: ['roof'] }],
    specs: [['Engines', '230 six up to a 427 V8'], ['Power', '140 to 430 hp'], ['Length', '186.0 in'], ['Width', '74.0 in'], ['Height', '51.1 in'], ['Wheelbase', '108.0 in'], ['Track', '59.6 in front, 59.5 in rear'], ['Tires', 'E78x14, or F70x14 on the SS']],
    views: [
      { id: 'front', name: 'Front', at: [0.08, 0.52, 0], span: 5.3, yaw: 0.85, pitch: 0.13 },
      { id: 'side', name: 'Side', at: [-0.1, 0.62, 0], span: 5.6, yaw: 0, pitch: 0.05 },
      { id: 'back', name: 'Back', at: [-0.3, 0.55, 0], span: 5.2, yaw: -2.3, pitch: 0.17 },
      { id: 'face', name: 'Grille', at: [2.1, 0.55, 0], span: 2.9, yaw: 1.2, pitch: 0.1 },
      { id: 'wheel', name: 'Wheel', at: [1.3715, 0.4, 0.85], span: 1.9, yaw: 0.35, pitch: 0.08 },
    ],
    from: [{ name: 'Over-Drive', url: 'https://over-drive-magazine.com/2024/03/28/1969-chevrolet-camaro-fact-sheet' }, { name: 'Wikipedia', url: 'https://en.wikipedia.org/wiki/Chevrolet_Camaro_(first_generation)' }],
  },
];

// one shelf per kind
export function kinds(): [kind: string, cars: Car[]][] {
  const all = new Map<string, Car[]>();
  for (const c of CARS) all.set(c.kind, [...(all.get(c.kind) ?? []), c]);
  return [...all];
}

// what someone has put together. black lists the trims that aren't body color
// fit has one pick for every spot on the car, in the same order
export type Build = { car: string; color: string; wheel: string; black: readonly string[]; fit: readonly string[] };
export const picksOf = (c: Car, fit: readonly string[]): Pick[] => (c.kit ?? []).map((s, i) => s.picks.find((p) => p.id === fit[i]) ?? s.picks[0]);
export const startBuild = (c: Car): Build => ({ car: c.id, color: c.colors[0].id, wheel: c.wheels[0].id, black: c.start ?? c.trims.map((t) => t.id), fit: picksOf(c, []).map((p) => p.id) });

// reads a build out of a link. anything unknown falls back to how the car starts
export function readBuild(text: string): Build {
  const q = new URLSearchParams(text.replace(/^#/, ''));
  const car = CARS.find((c) => c.id === q.get('car')) ?? CARS[0], start = startBuild(car);
  const pick = (list: readonly { id: string }[], id: string | null, other: string) => (list.some((x) => x.id === id) ? id! : other);
  const black = q.get('black');
  return { car: car.id, color: pick(car.colors, q.get('color'), start.color), wheel: pick(car.wheels, q.get('wheel'), start.wheel), black: black === null ? start.black : car.trims.map((t) => t.id).filter((id) => black.split('.').includes(id)), fit: picksOf(car, q.get('fit')?.split('.') ?? []).map((p) => p.id) };
}
export const writeBuild = (b: Build) => `#${new URLSearchParams({ car: b.car, color: b.color, wheel: b.wheel, black: b.black.join('.') || 'none', ...(b.fit.length ? { fit: b.fit.join('.') } : {}) })}`;

// the paint of every part for a build
export function paintsOf(b: Build): { car: Car; wheel: Wheel; color: Color; paint: Record<string, Paint> } {
  const car = CARS.find((c) => c.id === b.car) ?? CARS[0];
  const color = car.colors.find((c) => c.id === b.color) ?? car.colors[0], wheel = car.wheels.find((w) => w.id === b.wheel) ?? car.wheels[0];
  const body = bodyPaint(color), paint: Record<string, Paint> = { ...PAINT, ...car.paint, paint: body, rim: wheel.rim, lip: wheel.lip ?? wheel.rim };
  for (const t of car.trims) for (const p of t.parts) paint[p] = b.black.includes(t.id) ? car.black ?? BLACK : body;
  return { car, wheel, color, paint };
}
