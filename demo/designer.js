"use strict";
// Loaded only by server.py --design. Settings live in the URL so a particular world can be revisited.
const themes = {
  keep: {colors: [0xe4d4b5, 0x9faec6], torch: 0xffaf59, sky: 0x131926, name: "Citadel"},
  cave: {colors: [0x87c8af, 0x78a2ab], torch: 0x65ffe3, sky: 0x07171b, name: "Grotto"},
  tower: {colors: [0xe4b693, 0xad93be], torch: 0xff9574, sky: 0x201625, name: "Spire"},
  forge: {colors: [0xd69a68, 0x9b6b64], torch: 0xff622d, sky: 0x2a100c, name: "Forge"},
  crypt: {colors: [0xb6b1cd, 0x8777ac], torch: 0xce98ff, sky: 0x140d22, name: "Crypt"},
  reef: {colors: [0xa5d7ff, 0x6693bf], torch: 0x74d9ff, sky: 0x061833, name: "Reef"}
};
const theme = themes[Q.get("environment")] || themes.keep;
scene.fog = new THREE.FogExp2(theme.sky, 0.042);
scene.background.setHex(theme.sky);
torch.color.setHex(theme.torch); torch.intensity = 1.6; torch.distance = 16;
const css = document.createElement("link");
css.rel = "stylesheet"; css.href = "/designer.css"; document.head.append(css);
const menu = document.getElementById("start");
menu.innerHTML = `
<form id="settings" class="box">
  <header><svg width="46" height="48" viewBox="0 0 32 34" fill="currentColor" aria-hidden="true">
    <path fill-rule="evenodd" d="M2 4h5v4h6V3h6v5h6V4h5v21l-14 8-14-8z M5 12v11l6 3V16l5-3 5 3v10l6-3V12z M16 18l-2 2 1 2-1 5h4l-1-5 1-2z"/>
  </svg><h1><small>Unbreakable</small>Dungeons</h1></header>
  <div class="scroll">
  <input type="hidden" name="design" value="1">
  <div id="themes"></div>
  <div id="options">
    <label>Volume<select name="size"><option value="32">32³ · 1 chunk</option><option value="64">64³ · 8 chunks</option><option value="128">128³ · 64 chunks</option></select></label>
    <label>Room shape<select name="shape"><option value="square">Balanced</option><option value="wide">Wide</option><option value="long">Long</option></select></label>
    <label>Floor plan<select name="source"><option value="tt">Transformer</option><option value="rules">Rules only</option></select></label>
    <label>World seed<input name="seed" type="number" min="0" max="4294967295" required></label>
  </div>
  <section id="ranges"></section>
  <label id="fork">Guided route<select name="route"><option value="south">South passage</option><option value="north">North passage</option></select></label>
  </div>
  <footer><div class="tools"><button id="apply">Rebuild world</button><button id="shuffle" type="button" class="alt">New seed</button></div>
  <div id="info" role="status">Building rooms and checking both routes…</div>
  <div id="actions"><button type="button" id="play" disabled>Explore</button><button type="button" id="auto" class="alt" disabled>Auto walk</button></div>
  </footer>
</form>`;
const guide = document.createElement("aside");
guide.id = "guide";
guide.innerHTML = "<kbd>WASD</kbd> Move &nbsp; <kbd>Space</kbd> Jump &nbsp; <kbd>G</kbd> Trail &nbsp; <kbd>M</kbd> Map &nbsp; <kbd>Esc</kbd> Pause";
document.body.append(guide);
const form = document.getElementById("settings"), info = document.getElementById("info");
const playButton = document.getElementById("play"), autoButton = document.getElementById("auto");
// Small silhouettes drawn on the same 48 by 24 grid.
const icons = {
  keep: '<path d="M5 22V8h3v3h3V8h3v6h4V5h3v3h2V5h3v3h2V5h3v9h4V8h3v3h3V8h3v14H28v-5l-3-2-4 2v5z"/>',
  cave: '<path d="M1 22l3-9 4-2 4-6 6-3 11 1 8 5 4 6 6 8H33l-2-8-4-3-2 5-3-7-6 4-3 9z"/><path d="M19 22l2-5 3 5zm9 0 1-4 2 4z"/>',
  forge: '<path d="M3 22V11l9-5v6l9-6v6l7-4 1-6h5l2 10h2V5h5l2 17H28l2-4-5-4-1 4-3-2-1 6z"/>',
  crypt: '<path d="M2 22v-2h4V9l4-4 4 4v11h4v-6h-2V7h5V2h6v5h5v7h-2v6h4V9l4-4 4 4v11h4v2z"/>',
  reef: '<path d="M2 21l10-3-6-6V6h3v5l5 2V3h3v13l5 3V9h-3V5l5-4 4 5v4h-3v5l7-2V4h3v5l5-3V3h3v5l-8 6-7 4 17 4H2z"/>',
  tower: '<path d="M6 22l2-2V8L13 1l5 7v12l2 2h-6v-6h-2v6zm16 0 2-2V12l4-6 4 6v8l2 2zm12 0 2-2V6l3-5 4 5v14l2 2z"/>'
};
for (const [value, t] of Object.entries(themes)) {
  document.getElementById("themes").insertAdjacentHTML("beforeend",
    `<label><input type="radio" name="environment" value="${value}"><span><svg aria-hidden="true" viewBox="0 0 48 24" fill="currentColor">${icons[value]}</svg>${t.name}</span></label>`);
}
for (const [name, label, max, initial] of [
  ["room","Room size",10,5], ["openness","Passage width",10,5], ["symmetry","Room symmetry",10,5],
  ["rise","Vertical rise",6,3], ["branches","Side galleries",10,5], ["winding","Winding",10,3],
  ["hazards","Hazards / room",4,2], ["locks","Required locks",2,1]
]) {
  const row = document.createElement("label");
  row.innerHTML = `${label}<input type="range" name="${name}" min="0" max="${max}"><output></output>`;
  const input = row.querySelector("input");
  input.value = Q.get(name) || initial;
  input.oninput = () => {
    row.querySelector("output").value = input.value;
    input.style.setProperty("--fill", 100*input.value/max+"%");
  };
  input.oninput(); document.getElementById("ranges").append(row);
}
for (const [key, fallback] of Object.entries({size:"64", seed:"0", environment:"keep", shape:"square", route:"south", source:"tt"}))
  form.elements[key].value = Q.get(key) || fallback;
const params = () => new URLSearchParams(new FormData(form)).toString();
const initial = params();
form.oninput = () => {
  const dirty = params() !== initial;
  document.getElementById("apply").disabled = !dirty;
  playButton.disabled = autoButton.disabled = dirty || !chunks.has(0) && !started;
  if (dirty) info.textContent = started ? "Rebuilding starts a new run." : "Rebuild to preview this layout.";
  else if (chunks.has(pk)) describe(metas.get(pk));
};
form.oninput();
form.onsubmit = e => { e.preventDefault(); location.search = params(); };
document.getElementById("shuffle").onclick = () => {
  form.elements.seed.value = crypto.getRandomValues(new Uint32Array(1))[0]; form.oninput();
};
function describe(m) {
  info.textContent = `Two checked paths · ${m.walk.length-1} / ${m.alternate.length-1} steps · ${m.gen_ms} ms`;
}
function designError(e, k) {
  info.textContent = "Generation failed. " + e.message;
  if (started) say("Could not load district " + (k+1) + ". Retrying…");
}
const mapCanvas = document.createElement("canvas");
mapCanvas.id = "plan"; mapCanvas.width = mapCanvas.height = 416; document.body.append(mapCanvas);
const mapCtx = mapCanvas.getContext("2d");
let trail = true, mapOn = true, lastMap = 0, paused = false;
function pauseMenu() {
  paused = true; menu.style.display = "grid";
  for (const code of Object.keys(keys)) keys[code] = false;
  playButton.textContent = "Resume"; autoButton.textContent = "Restart auto";
  form.oninput();
}
controls.addEventListener("unlock", pauseMenu);
playButton.onclick = () => {
  paused = auto = false; menu.style.display = "none";
  if (started) controls.lock(); else begin(false);
};
autoButton.onclick = () => {
  if (started) { location.search = params() + "&auto=1"; return; }
  begin(true);
};
addEventListener("keydown", e => {
  if (!started || e.repeat) return;
  if (e.code === "Escape" && auto) {
    auto = false;
    P.pos.copy(cellWorld(walkK, metas.get(walkK).walk[walkI])); P.safe.copy(P.pos);
    pauseMenu();
  }
  if (paused) return;
  if (e.code === "KeyM") mapOn = !mapOn;
  if (e.code === "KeyG") { trail = !trail; for (const c of chunks.values()) show(c, true); }
});
function designHud(m) {
  if (!started || paused) { hud.hidden = true; return; }
  hud.hidden = false;
  const found = m.keys.filter((_, i) => keysHeld.has(pk + ":" + i)).length;
  hud.textContent = `${theme.name}   /   District ${pk+1}   /   ${D}³\nKeys  ${found} / ${m.keys.length}    Chests  ${chestsOpen.size}    ${auto ? "Auto" : "Explore"}`;
}

// One repeating, deterministic stone tile. Only exposed faces get UV coordinates.
function masonry() {
  const cv = document.createElement("canvas"); cv.width = cv.height = 64;
  const ctx = cv.getContext("2d"); ctx.fillStyle = "#9e9a95"; ctx.fillRect(0,0,64,64);
  let seed = 19;
  for (let y=0; y<64; y+=4) for (let x=0; x<64; x+=4) {
    seed = (seed*16807)%2147483647;
    const b = 174 + seed % 54; ctx.fillStyle = `rgb(${b},${b},${b})`; ctx.fillRect(x,y,4,4);
  }
  ctx.fillStyle = "#666667"; ctx.fillRect(0,0,64,2); ctx.fillRect(0,0,2,64);
  ctx.fillStyle = "#eee6da"; ctx.fillRect(2,2,62,1); ctx.fillRect(2,2,1,62);
  if (theme === themes.forge) {
    ctx.fillStyle="#584239";
    for (const x of [6,54]) for (const y of [6,54]) ctx.fillRect(x,y,5,5);
    ctx.fillRect(0,30,64,3);
  } else if (theme === themes.crypt) {
    ctx.strokeStyle="#887e95"; ctx.lineWidth=3; ctx.strokeRect(8,8,48,48);
    ctx.fillStyle="#a495b5"; ctx.fillRect(29,18,6,28); ctx.fillRect(22,24,20,5);
  } else if (theme === themes.reef) {
    ctx.strokeStyle="#badbea"; ctx.lineWidth=3;
    for (let i=0;i<64;i+=16) {
      ctx.beginPath(); ctx.moveTo(0,i+8); ctx.bezierCurveTo(18,i-8,46,i+24,64,i+8); ctx.stroke();
    }
  }
  const tex = new THREE.CanvasTexture(cv); tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.magFilter = THREE.NearestFilter; return tex;
}
const tile = masonry();
function glowTexture() {
  const cv=document.createElement("canvas"); cv.width=cv.height=64;
  const ctx=cv.getContext("2d"), fade=ctx.createRadialGradient(32,32,0,32,32,32);
  fade.addColorStop(0,"white"); fade.addColorStop(.36,"#ffffff50"); fade.addColorStop(1,"#ffffff00");
  ctx.fillStyle=fade; ctx.fillRect(0,0,64,64); return new THREE.CanvasTexture(cv);
}
const glow = glowTexture();
function stoneMesh(g) {
  const p = g.attributes.position, n = g.attributes.normal, uv = new Float32Array(p.count*2);
  for (let i=0; i<p.count; i++) {
    uv[i*2] = n.getX(i) ? p.getZ(i) : p.getX(i);
    uv[i*2+1] = n.getY(i) ? p.getZ(i) : p.getY(i);
  }
  // Bake the four sconces into vertex colours, without a light per room at runtime.
  const colors = g.attributes.color, light = new THREE.Color(theme.torch);
  for (let i=0; i<p.count; i++) {
    const dx=Math.abs((p.getX(i)%32)-16.5)-2.35, dy=Math.abs((p.getZ(i)%32)-16.5)-2.7;
    const dz=p.getY(i)%32-7.5, a=2.3/(1+dx*dx+dy*dy+dz*dz);
    colors.setXYZ(i, colors.getX(i)*(.75+light.r*a), colors.getY(i)*(.75+light.g*a), colors.getZ(i)*(.75+light.b*a));
  }
  g.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
  return new THREE.Mesh(g, new THREE.MeshLambertMaterial({map:tile, vertexColors:true}));
}
function wardKey(i) {
  const key = new THREE.Group(), metal = new THREE.MeshStandardMaterial({
    color:KEYC[i], metalness:.45, emissive:KEYC[i], emissiveIntensity:.65
  });
  const bow = new THREE.Mesh(new THREE.TorusGeometry(.19,.05,6,i?4:10), metal);
  bow.position.y=.26; key.add(bow);
  const stem = new THREE.Mesh(new THREE.BoxGeometry(.085,.54,.085), metal);
  stem.position.y=-.18; key.add(stem);
  for (let j=0;j<=i;j++) {
    const bit = new THREE.Mesh(new THREE.BoxGeometry(.16,.08,.08), metal);
    bit.position.set(.09,-.39+j*.16,0); key.add(bit);
  }
  const halo = new THREE.Sprite(new THREE.SpriteMaterial({map:glow, color:KEYC[i],
    blending:THREE.AdditiveBlending, depthWrite:false, opacity:.48}));
  halo.scale.set(1.4,1.65,1); key.add(halo);
  key.rotation.z=-.38;
  return key;
}

function lockPlate(door, i) {
  const metal = new THREE.MeshLambertMaterial({color:0x392c24});
  door.material.color.setHex(0x483b34); door.material.opacity=1; door.material.transparent=false;
  const height=door.geometry.parameters.height;
  for (const z of [-.42,0,.42]) {
    const bar=new THREE.Mesh(new THREE.BoxGeometry(1.025,height,.08),metal);
    bar.position.z=z; door.add(bar);
  }
  const plate=new THREE.Mesh(new THREE.CylinderGeometry(.39,.39,1.06,i?4:10),new THREE.MeshBasicMaterial({color:KEYC[i]}));
  plate.rotation.z=Math.PI/2; plate.position.y=1.5-height/2; door.add(plate);
  const hole=new THREE.Mesh(new THREE.CylinderGeometry(.105,.105,1.08,12),metal);
  hole.rotation.z=Math.PI/2; hole.position.y=plate.position.y+.07; door.add(hole);
  const slot=new THREE.Mesh(new THREE.BoxGeometry(1.08,.2,.105),metal);
  slot.position.y=plate.position.y-.08; door.add(slot);
}

function warningTile(t) {
  const cv=document.createElement("canvas"); cv.width=cv.height=64;
  const ctx=cv.getContext("2d");
  ctx.fillStyle=t?"#10281b":"#491809"; ctx.fillRect(0,0,64,64);
  ctx.fillStyle=ctx.strokeStyle=t?"#acff68":"#ff8a30";
  ctx.lineWidth=3; ctx.strokeRect(3,3,58,58);
  const rune=t ? "M19 37V21L25 15H39L45 21V37H39V45H35V40H33V45H30V40H28V45H25V37Z M23 24V31H29V24Z M35 24V31H41V24Z"
    : "M32 53Q8 50 20 23L26 32Q35 23 30 10Q46 18 42 34L48 28Q52 48 32 53L38 39L33 42L31 33L26 43Z";
  ctx.fill(new Path2D(rune),"evenodd");
  return new THREE.CanvasTexture(cv);
}
const warnings=[warningTile(0),warningTile(1)];
let slowUntil=0;
function lightRoom(c, grp) {
  const m = c.meta, mat = new THREE.MeshBasicMaterial({color:theme.torch});
  const lights = new THREE.InstancedMesh(new THREE.BoxGeometry(.22,1.45,.22), mat, (D/32)**3*4);
  const mounts = new THREE.InstancedMesh(new THREE.BoxGeometry(.36,.16,.36),
    new THREE.MeshStandardMaterial({color:0xa66b3d,metalness:.35}), (D/32)**3*8);
  const transform = new THREE.Matrix4(); let index = 0;
  for (let z=5; z<D; z+=32) for (let y=16; y<D; y+=32) for (let x=16; x<D; x+=32)
    for (const dx of [-2.7,2.7]) for (const dy of [-2.7,2.7])
      {
        const X = c.cx*D+x+.5+dx*.87, Y = y+.5+dy;
        lights.setMatrixAt(index, transform.makeTranslation(X, z+2.5, Y));
        for (let i=0; i<2; i++) mounts.setMatrixAt(index*2+i,transform.makeTranslation(X,z+1.75+i*1.5,Y));
        index++;
      }
  grp.add(lights, mounts);
  // Soft additive glow, drawn only near the current viewpoint.
  for (let i=0; i<index; i++) {
    lights.getMatrixAt(i, transform);
    const halo = new THREE.Sprite(new THREE.SpriteMaterial({map:glow, color:theme.torch, transparent:true,
      blending:THREE.AdditiveBlending, depthWrite:false, opacity:.53}));
    halo.position.setFromMatrixPosition(transform); halo.scale.set(2.6,3.5,1); grp.add(halo);
  }
  for (const box of grp.children.filter(o => o.userData.chest)) {
    for (const x of [-.24,.24]) {
      const strap = new THREE.Mesh(new THREE.BoxGeometry(.07,.72,.82),new THREE.MeshLambertMaterial({color:0x47352a}));
      strap.position.x=x; box.add(strap);
    }
    const band = new THREE.Mesh(new THREE.BoxGeometry(.82,.085,.82),new THREE.MeshLambertMaterial({color:0xe8bc66}));
    band.position.y=.12; box.add(band);
  }
  if (trail) {
    const path = new THREE.InstancedMesh(new THREE.BoxGeometry(.19,.035,.19),
      new THREE.MeshBasicMaterial({color:0x8affdb}), m.walk.length);
    m.walk.forEach((p,i) => { const v = cellWorld(m.k,p); path.setMatrixAt(i, transform.makeTranslation(v.x,v.y+.04,v.z)); });
    grp.add(path);
  }
  const exit = cellWorld(m.k,m.exit);
  const beacon = new THREE.Mesh(new THREE.BoxGeometry(.08,2.9,1),new THREE.MeshBasicMaterial({color:0x56e3b8,transparent:true,opacity:.36}));
  beacon.position.copy(exit); beacon.position.y+=1.45; grp.add(beacon);
}
function drawPlan(c) {
  const ctx=mapCtx, m=c.meta, l=376/D;
  const layer = started ? Math.max(0, Math.min(D/32-1, Math.floor((P.pos.y+4)/32))) : 0;
  ctx.fillStyle="#141412ed"; ctx.fillRect(0,0,416,416);
  ctx.fillStyle="#ffffff0c";
  for (let a=20; a<=396; a+=23.5) {ctx.fillRect(a,26,1,376); ctx.fillRect(20,a+6,376,1);}
  ctx.save(); ctx.translate(20,26);
  // Project just the current 32-voxel storey, including stairs to the next one.
  ctx.fillStyle="#685f52";
  for (let y=0;y<D;y++) for(let x=0;x<D;x++) {
    for (let z=layer*32+1;z<(layer+1)*32;z++) {
      const i=(z*D+y)*D+x;
      if (c.grid[i]===AIR && c.grid[i-D*D]!==AIR) { ctx.fillRect(x*l,y*l,l+.5,l+.5); break; }
    }
  }
  for (const [path,color] of [[m.alternate,"#e6aa5c"], [m.walk,"#7ef2d4"]]) {
    ctx.strokeStyle=color; ctx.lineWidth=3; ctx.beginPath(); let pen=false;
    for (const [z,y,x] of path) {
      if (Math.floor(z/32)!==layer) {pen=false; continue;}
      if (pen) ctx.lineTo((x+.5)*l,(y+.5)*l); else ctx.moveTo((x+.5)*l,(y+.5)*l); pen=true;
    }
    ctx.stroke();
  }
  for (const [z,y,x,,kind] of m.hazards) {
    if (Math.floor(z/32)!==layer) continue;
    ctx.fillStyle=kind?"#acff68":"#ff8a30"; ctx.fillRect((x+.5)*l-2,(y+.5)*l-2,4,4);
  }
  m.keys.forEach(([z,y,x],i) => {
    if (Math.floor(z/32)!==layer || keysHeld.has(m.k+":"+i)) return;
    ctx.fillStyle=i?"#65bdff":"#ffd467"; ctx.fillRect((x+.5)*l-6,(y+.5)*l-6,12,12);
  });
  if (started) {
    ctx.translate((P.pos.x-c.cx*D)*l,P.pos.z*l);
    const f=camera.getWorldDirection(new THREE.Vector3());
    ctx.rotate(Math.atan2(f.z,f.x));
    ctx.fillStyle="white"; ctx.beginPath(); ctx.moveTo(12,0); ctx.lineTo(-9,8); ctx.lineTo(-9,-8); ctx.fill();
  }
  ctx.restore(); ctx.fillStyle="#dae7e8"; ctx.font="16px monospace";
  ctx.fillText("FLOOR "+(layer+1)+" / "+D/32,16,22);
  ctx.fillStyle="#ecc891"; ctx.fillText("N ↑",367,22);
}
function designFrame(now) {
  mapCanvas.hidden=!mapOn; guide.hidden=started && !paused;
  const c=chunks.get(pk);
  if (!c) return;
  if (!started) {
    const angle=.68+Math.sin(now*.00023)*.22;
    const [z,y,x]=c.meta.keys[0] || [5,16,16];
    camera.position.set(x+.5+Math.cos(angle)*3.1,z+1.55,y+.5+Math.sin(angle)*3.1);
    camera.lookAt(x+.5,z+1.18,y+.5);
  }
  if (mapOn && now-lastMap>140) { drawPlan(c); lastMap=now; }
}
async function preview() {
  hud.hidden=true;
  await load(0);
  if (!chunks.has(0)) return;
  if (params()===initial) { form.oninput(); describe(metas.get(0)); }
  requestAnimationFrame(frame);
  if (Q.get("auto")==="1") begin(true);
}
preview();
