# The Garage

Real cars in 3D. Walk around one, change the paint, the wheels and the trim, and see the numbers the maker publishes.

- `web/` the site: React, three.js and Vite. No server and no accounts, a build lives in its link
- `models/carve/` the scripts that make the 3D models

## run it

```
cd web
npm install
npm run dev
```

## the models

Each car is measured off pictures. I work out where the camera stood from the wheels, which are circles of a known size, then read real distances off the body. The parts are carved out of a block of tiny cubes where every shape is a distance, and the way each surface faces comes straight from its formula, so big flat doors reflect cleanly. Soft shading for the whole car gets baked in at the end. The page paints every part, so colors can change.

```
cd models/carve
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
mkdir -p ../out && .venv/bin/python g63.py ../out
.venv/bin/python wrangler.py ../out
.venv/bin/python challenger.py ../out
.venv/bin/python camaro69.py ../out
cd ../../web && node scripts/pack.mjs ../models/out g63 g63-wheel wrangler wrangler-wheel challenger challenger-wheel camaro69 camaro69-wheel
```

The last line packs the files small for the web. With the dev server running, `node scripts/pictures.mjs` takes the pictures for the list.

Every number links to the page it came from. The badges are plain on purpose. Brand names belong to their owners, and none of them have anything to do with this site.
