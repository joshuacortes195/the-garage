// takes the small pictures for the list. run the dev server first, then: node scripts/pictures.mjs [ids]
import { mkdirSync, writeFileSync } from 'node:fs';
import { chromium } from 'playwright-core';

const browser = await chromium.launch({ channel: 'chrome' });
const page = await browser.newPage({ viewport: { width: 1020, height: 552 }, deviceScaleFactor: 1 });
mkdirSync('public/pictures', { recursive: true });
await page.goto('http://localhost:4403/');
const all = await page.evaluate(async () => (await import('/src/catalog.ts')).CARS.map((i) => i.id));
const wanted = process.argv.slice(2);
for (const id of wanted.length ? wanted : all) {
  await page.goto(`http://localhost:4403/#car=${id}`);
  await page.reload();
  // only the car in its room, without the controls
  await page.addStyleTag({ content: 'header, .bench { visibility: hidden }' });
  await page.waitForFunction(() => !document.getElementById('loading') && !document.querySelector('.wait'), null, { timeout: 60000 });
  await page.waitForTimeout(500);
  await page.evaluate(async (car) => {
    const v = (await import('/src/catalog.ts')).CARS.find((c) => c.id === car).views[0];
    window.stage.setCovered(0, 0, 0);
    window.stage.look({ ...v, span: v.span * 0.92 }, true);
  }, id);
  await page.waitForTimeout(2000);
  const shot = (await page.screenshot()).toString('base64');
  const small = await page.evaluate(async (data) => {
    const im = new Image();
    im.src = `data:image/png;base64,${data}`;
    await im.decode();
    const c = document.createElement('canvas');
    c.width = 510; c.height = 276;
    const g = c.getContext('2d');
    g.imageSmoothingQuality = 'high';
    g.drawImage(im, 0, 0, 510, 276);
    return c.toDataURL('image/webp', 0.86).split(',')[1];
  }, shot);
  writeFileSync(`public/pictures/${id}.webp`, Buffer.from(small, 'base64'));
  console.log(id);
}
await browser.close();
