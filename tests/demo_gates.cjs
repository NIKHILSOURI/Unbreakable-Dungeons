// Browser integration: node --test tests/demo_gates.cjs
// Requires Python/numpy, Playwright and its Chromium browser. No GPU dungeon generator is needed.
// By default the page loads Three.js r128 from its production CDNs. To run offline, put the pinned
// three.min.js and PointerLockControls.js in DEMO_THREE_DIR. PYTHON can select the project Python.
const {test} = require("node:test");
const assert = require("node:assert/strict");
const path = require("node:path");
const {execFileSync} = require("node:child_process");
const {chromium} = require("playwright");
const root = path.resolve(__dirname, "..");
const checked = JSON.parse(execFileSync(process.env.PYTHON || "python", [path.join(__dirname, "test_demo_gate_fixture.py")], {cwd: root}));

test("the live demo obeys the checker gate, key and upper-floor semantics", {timeout: 45000}, async () => {
  const browser = await chromium.launch({
    headless: true, args: ["--enable-unsafe-swiftshader"],
    executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH || undefined,
  });
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on("pageerror", e => errors.push(String(e)));
    const local = process.env.DEMO_THREE_DIR;
    if (local) for (const url of [
      "https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js",
      "https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/PointerLockControls.js",
    ]) await page.route(url, r => r.fulfill({path: path.join(local, url.split("/").pop()), contentType: "text/javascript"}));
    await page.route("http://dungeon.test/**", r => {
      const u = new URL(r.request().url());
      if (u.pathname === "/") return r.fulfill({path: path.join(root, "demo/endless_fps.html"), contentType: "text/html"});
      if (u.pathname === "/api/chunk" && u.searchParams.get("k") === "0") return r.fulfill({json: checked});
      return r.fulfill({status: 204});
    });
    await page.goto("http://dungeon.test/");
    await page.waitForFunction(() => typeof chunks !== "undefined" && chunks.has(0), null, {timeout: 12000});

    const observed = await page.evaluate(() => {
      const room = chunks.get(0);
      P.pos.set(4.5, 2.001, 4.5); P.onGround = true; // step from raised tile into door cell
      for (let i = 0; i < 6; ++i) moveAxis("x", 0.3);
      const afterStep = P.pos.x;
      P.pos.set(4.5, 3.02, 4.5); P.onGround = false; // above the historical two-voxel mesh
      const jumped = moveAxis("x", .3);
      P.pos.set(4.5, 2.001, 4.5); P.onGround = true;
      const highSpeedCrossed = moveAxis("x", 2);
      const gate = room.objs.children.find(o => o.userData.door === "0:0");
      const meshTop = gate.position.y + gate.geometry.parameters.height / 2;
      const upperFloorFree = !doorBlocks(5, 4, 7) && !doorBlocks(5, 4, 8);
      keysHeld.add("1:0"); keysHeld.add("0:1");
      const wrongKeyBlocked = doorBlocks(5, 4, 2);
      P.pos.set(2.5, 1.001, 4.5); interact();
      const adjacentKeyGranted = keysHeld.has("0:0");
      P.pos.set(3.5, 1.001, 4.5); interact();
      const unlocked = !doorBlocks(5, 4, 2) && !room.objs.children.some(o => o.userData.door === "0:0");
      P.pos.set(4.5, 2.001, 4.5); P.onGround = true;
      for (let i = 0; i < 7; ++i) moveAxis("x", .3);
      return {afterStep, jumped, highSpeedCrossed, meshTop, upperFloorFree, wrongKeyBlocked, adjacentKeyGranted, unlocked, afterKey: P.pos.x};
    });
    assert.ok(observed.afterStep < 5, "player crossed the closed door from the raised tile");
    assert.equal(observed.jumped, false, "jumping must not cross the same locked shaft");
    assert.equal(observed.highSpeedCrossed, false, "a longer manual step must not tunnel through the gate");
    assert.equal(observed.meshTop, 6);
    assert.equal(observed.upperFloorFree, true, "a separate upper storey must not be sealed");
    assert.equal(observed.wrongKeyBlocked, true);
    assert.equal(observed.adjacentKeyGranted, false, "keys require their actual feet cell");
    assert.equal(observed.unlocked, true);
    assert.ok(observed.afterKey > 6, "the same route must pass after collecting the key");
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});
