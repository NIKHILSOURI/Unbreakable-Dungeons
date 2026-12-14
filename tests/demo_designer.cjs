// Start demo/server.py --design and set DUNGEON_URL to test the local server.
const {test} = require("node:test");
const assert = require("node:assert/strict");
const {chromium} = require("playwright");
const url = process.env.DUNGEON_URL;

test("designer, movement and two consecutive districts", {skip:!url, timeout:120000}, async () => {
  const browser = await chromium.launch({headless:true, args:["--enable-unsafe-swiftshader"],
    executablePath:process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH || undefined});
  try {
    const page = await browser.newPage({viewport:{width:1180, height:820}});
    const errors = [];
    page.on("pageerror", e => errors.push(String(e)));
    await page.goto(url);
    const ready = () => page.waitForSelector("#settings #play:enabled", {timeout:45000});
    await ready();
    assert.equal(await page.evaluate(() => chunks.get(0).grid.length), 64**3);
    assert.equal(await page.evaluate(() => metas.get(0).source), "tt");
    assert.equal(await page.locator("#themes label").count(), 6);
    await page.locator("#themes label").nth(1).click();
    await page.selectOption("select[name=size]", "32");
    await page.selectOption("select[name=source]", "tt");
    await page.selectOption("select[name=route]", "north");
    await page.locator("input[name=locks]").press("End");
    assert.equal(await page.isDisabled("#play"),true);
    await page.click("#apply");
    await ready();
    const result = await page.evaluate(() => {
      const m = metas.get(0);
      return [m.environment, m.size, m.doors.length, m.walk.some(p=>p.join(",")==="5,13,5")];
    });
    assert.deepEqual(result,["cave",32,2,true]);
    const effects = await page.evaluate(() => {
      const m = metas.get(0);
      const out = [];
      P.safe.copy(cellWorld(0, m.start));
      for (const h of m.hazards) {
        P.pos.copy(cellWorld(0, h));
        interact();
        out.push([P.pos.equals(P.safe), slowUntil > performance.now()]);
      }
      return out;
    });
    assert.deepEqual(effects, [[true,false],[true,true]]);
    await page.click("#play");
    await page.waitForFunction(()=>controls.isLocked);
    await page.keyboard.down("w");
    await page.waitForFunction(()=>P.pos.x > 1);
    await page.keyboard.up("w");
    await page.keyboard.press("m");
    await page.waitForFunction(()=>mapCanvas.hidden);
    await page.evaluate(()=>controls.unlock());
    await page.waitForSelector("#auto:visible");
    await page.click("#auto");
    await page.waitForFunction(()=>typeof chunks!=="undefined" && chunks.has(1) && auto);
    const crossed = await page.evaluate(() => {
      for (let i=0; i<500 && walkK===0; i++) autoStep(.05,performance.now());
      return [walkK, keysHeld.has("0:0"), keysHeld.has("0:1"), metas.get(0).exit[0]===metas.get(1).start[0]];
    });
    assert.deepEqual(crossed,[1,true,true,true]);
    await page.goto(new URL("/endless_fps.html?design=1&size=128&environment=tower&locks=2",url).href);
    await ready();
    assert.deepEqual(await page.evaluate(()=>[D,chunks.get(0).grid.length,metas.get(0).exit[0]]),[128,128**3,101]);
    assert.deepEqual(errors,[]);
  } finally { await browser.close(); }
});
