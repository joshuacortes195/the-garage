# The Garage

Real cars in 3D. Walk around one, change the paint, the wheels and the trim, and see the numbers the maker publishes.

See it live: https://joshuacortes195.github.io/the-garage/

- `web/` the site: React, three.js and Vite. No server and no accounts, a build lives in its link
- `models/carve/` the scripts that make the 3D models
- `models/blender/` the scripts that ray trace the entrance

## run it

```
cd web
npm install
npm run dev
```

## the models

Each car is measured off pictures. I work out where the camera stood from the wheels, which are circles of a known size, then read real distances off the body. The parts are carved out of a block of tiny cubes where every shape is a distance, and the way each surface faces comes straight from its formula, so big flat doors reflect cleanly. Every car has a full cabin behind its glass. At the end I follow rays of light from every spot to work out the real shading, and the soft shadow on the floor. The page paints every part, so colors can change. A small shader adds what each material really has: flakes and a clear coat in the paint, grain in plastic and leather, lathe marks on the brakes, words on the tires.

```
cd models/carve
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
mkdir -p ../out && .venv/bin/python g63.py ../out
.venv/bin/python wrangler.py ../out
.venv/bin/python challenger.py ../out
.venv/bin/python mustang.py ../out
.venv/bin/python camaro69.py ../out
.venv/bin/python skyline.py ../out
.venv/bin/python raptor.py ../out
.venv/bin/python m3.py ../out
.venv/bin/python c8.py ../out
.venv/bin/python p911.py ../out
.venv/bin/python rims.py ../out
.venv/bin/python spots.py ../out
.venv/bin/python kits.py ../out
cd ../../web && node scripts/pack.mjs ../models/out g63 g63-wheel wrangler wrangler-wheel challenger challenger-wheel mustang mustang-wheel camaro69 camaro69-wheel g63-six wrangler-ring challenger-six challenger-y mustang-six mustang-y skyline skyline-wheel skyline-six skyline-y raptor raptor-wheel raptor-ring raptor-six m3 m3-wheel c8 c8-wheel p911 p911-wheel p911-six p911-y p911-tail c8-six c8-y c8-highwing m3-six m3-y m3-splitter turbos-ten camaro69-slot mustang-spoiler mustang-skirts challenger-chin challenger-wicker raptor-steel wrangler-winch wrangler-halftop
```

`rims.py` makes the extra wheels. `spots.py` marks the pieces of a finished car that step aside for a swapped part, like the Raptor's front bumper, and `kits.py` carves the parts themselves (spoilers, wings, splitters, steel bumpers, tops) and shades each one next to its car. The last line packs the files small for the web. Copy the `-shade.png` files over too, those are the floor shadows. With the dev server running, `node scripts/pictures.mjs` takes the pictures for the list.

## the ray traced film

`models/blender/` ray traces the same cars in the same shop with Blender 4.5. It reads paint, wheels and trim straight from `web/src/catalog.ts`, so the film always matches the page.

```
node web/scripts/moves.mjs moves.json
blender -b -P models/blender/film.py -- moves.json models/out frames 28 1600
```

`moves.mjs` writes down where everything is in every frame of the live film, and `film.py` ray traces those frames. Save the result as `web/public/film.mp4` and the page plays it first, then melts into the live film. Without it the live film plays on its own, which is how the site runs right now.

The garage around the cars is a photo of a real shop, [Autoshop 01](https://polyhaven.com/a/autoshop_01) from Poly Haven (CC0), and the grit in the floor comes from their [Garage Floor](https://polyhaven.com/a/garage_floor). `models/room.py` packs the photo small for the page.

Every number links to the page it came from. The badges are plain on purpose. Brand names belong to their owners, and none of them have anything to do with this site.
