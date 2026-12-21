// Tier A scene viewer (Depth Wizard 3, P1): loads a 3D Tiles 1.1 tileset written by depthwizard3 tier_a/build_aoi.py
// (?src=<url of tileset.json>). Its tiles are plain GLBs in local east-up-(-north) metres around the AOI centre, so
// GLTFLoader places them directly; the root ENU->ECEF transform is only for globe clients (Cesium). meta.json and
// validation.json next to the tiles folder give the source badges and the error table. Each tile's <name>.years.json
// (Open Buildings 2.5D Temporal heights per year) drives the annual slider: building vertices carry _bid = -(i+1) on the
// base and +(i+1) on the roof of building i, and the slider moves roofs to base + height of the chosen year.
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const src = new URL(new URLSearchParams(location.search).get("src") || "", location.href);
const info = document.getElementById("info");
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
document.getElementById("view").appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color("#1d1b22");
scene.add(new THREE.HemisphereLight("#dfe6ff", "#4a4038", 1.6));
const sun = new THREE.DirectionalLight("#fff1dc", 2.2);
sun.position.set(0.6, 1, 0.4);
scene.add(sun);
const camera = new THREE.PerspectiveCamera(45, 1, 1, 100000);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = !matchMedia("(prefers-reduced-motion: reduce)").matches;

function resize() {
    renderer.setSize(innerWidth, innerHeight);
    camera.aspect = innerWidth / innerHeight;
    camera.updateProjectionMatrix();
}
addEventListener("resize", resize);
resize();

const fmt = r => (r && r.n ? `<td>${r.n}</td><td>${r.rmse}</td><td>${r.bias}</td>` : "<td>0</td><td>–</td><td>–</td>");

async function side(name) {
    const r = await fetch(new URL(`../${name}`, src));
    return r.ok ? r.json().catch(() => null) : null; // dev servers answer a missing file with index.html
}

async function main() {
    const ts = await (await fetch(src)).json();
    const half = ts.root.boundingVolume.box[3];
    camera.position.set(0, half * 0.9, half * 1.3);
    controls.target.set(0, 0, 0);
    camera.lookAt(controls.target); // aim now, not on the first animation frame (hidden tabs get none)
    const loader = new GLTFLoader();
    const kids = ts.root.children || [];
    let done = 0;
    const annual = [];
    await Promise.all(kids.map(async k => {
        const url = new URL(k.content.uri, src);
        const [g, yrs] = await Promise.all([loader.loadAsync(url.href),
            fetch(new URL(k.content.uri.replace(/\.glb$/, ".years.json"), src)).then(r => (r.ok ? r.json() : null)).catch(() => null)]);
        g.scene.traverse(o => {
            if (!o.isMesh) return;
            o.material.side = THREE.DoubleSide;
            if (yrs && o.geometry.attributes._bid) annual.push({ geo: o.geometry, yrs });
        });
        scene.add(g.scene);
        info.textContent = `Loading tiles ${++done}/${kids.length}`;
    }));
    const [meta, val] = await Promise.all([side("meta.json"), side("validation.json")]);
    let html = "";
    if (meta) {
        html += `<div>${meta.n_buildings.toLocaleString()} buildings · ${(2 * meta.half_m / 1000).toFixed(0)} km box · ${meta.year}</div>`;
        html += Object.entries(meta.sources).map(([k, v]) => `<span class="badge">${k}: ${v}</span>`).join("");
    }
    if (val) {
        const g = val.gedi_rh98, o = val.osm;
        html += `<table><tr><th>vs reference</th><th>n</th><th>RMSE m</th><th>bias m</th></tr>
            <tr><td>GEDI rh98, all</td>${fmt(g.all)}</tr><tr><td>GEDI, buildings</td>${fmt(g.building)}</tr>
            <tr><td>GEDI, canopy</td>${fmt(g.canopy)}</tr><tr><td>OSM building:levels</td>${fmt(o.levels)}</tr>
            <tr><td>OSM height</td>${fmt(o.height)}</tr></table>`;
    }
    info.innerHTML = html || `${kids.length} tiles`;
    if (annual.length) addSlider(annual, meta ? meta.year : null);
    window.__tilesReady = kids.length;
    window.__tilesView = { renderer, scene, camera }; // for automated render checks
}
function setYear(annual, k) {
    for (const { geo, yrs } of annual) {
        const pos = geo.attributes.position, bid = geo.attributes._bid;
        for (let v = 0; v < bid.count; v++) {
            const c = bid.getX(v);
            if (c <= 0) continue;
            const i = c - 1, hs = yrs.h[i];
            const h = hs[k] ?? (hs.some(x => x !== null) ? 0 : yrs.h_shown[i]); // absent that year -> flat; never measured -> default
            pos.setY(v, yrs.base[i] + h);
        }
        pos.needsUpdate = true;
        geo.computeBoundingSphere();
    }
}

function addSlider(annual, year) {
    const years = annual[0].yrs.years;
    const box = document.createElement("div");
    box.innerHTML = `<label for="year">Buildings in <output id="yearOut"></output></label>
        <input id="year" type="range" min="0" max="${years.length - 1}" step="1" style="width:100%">`;
    document.getElementById("panel").appendChild(box);
    const inp = box.querySelector("input"), out = box.querySelector("output");
    const show = () => { out.textContent = years[+inp.value]; setYear(annual, +inp.value); };
    inp.value = Math.max(0, years.indexOf(year ?? years[years.length - 1]));
    inp.addEventListener("input", show);
    show();
}

main().catch(e => { info.textContent = `Could not load ${src}: ${e.message}`; });

renderer.setAnimationLoop(() => { controls.update(); renderer.render(scene, camera); });
