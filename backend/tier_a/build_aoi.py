"""Depth Wizard 3, P1 Tier A: AOI (centre + half side, up to 5 km) -> metric 3D scene from free global products only.

Sources (Earth Engine, project from env EARTHENGINE_PROJECT):
  terrain  FABDEM (projects/sat-io/open-datasets/FABDEM), GLO-30 2024 where FABDEM has no data
  building Open Buildings 2.5D Temporal v1 (building_height, building_presence), every year 2016-2023
  outlines Open Buildings v3 polygons, confidence >= 0.70
  canopy   Meta/WRI 1 m canopy height (band is named cover_code but holds metres)
Fusion: nDSM = building_height where presence > 0.5, else canopy; DSM = DTM + nDSM.
Writes <out>/: dtm.tif ndsm.tif dsm.tif src.tif (0 none, 1 building, 2 canopy), buildings.city.json (CityJSON 2.0
LoD1, heights for every year as attributes), tiles/tileset.json + tiles/*.glb (3D Tiles 1.1), meta.json (timings).

  python backend/tier_a/build_aoi.py <lat> <lon> [--half 5000] [--res 4] [--year 2023] --out <dir>
"""
from __future__ import annotations

import argparse, json, math, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import ee
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio import features
from rasterio.transform import from_origin
import shapely
from shapely.geometry import Polygon, box

YEARS = list(range(2016, 2024))
MIN_CONF, PRESENCE_MIN = 0.70, 0.5


def ee_init():
    ee.Initialize(project=os.environ["EARTHENGINE_PROJECT"])  # credentials: gcloud ADC or a service account


def utm_epsg(lat, lon):
    return (32600 if lat >= 0 else 32700) + int((lon + 180) // 6) + 1


def fetch(img, west, north, n, res, crs, workers=24):
    """computePixels in square pieces (EE caps a response at 48 MB); returns {band: (n, n) float32}."""
    out = {}
    nb = img.bandNames().size().getInfo()
    ch = int(math.sqrt(45e6 / (8 * nb))) // 64 * 64  # EE caps a request at 48 MiB; it counts ~5-8 B per band-pixel
    def one(ij):
        i, j = ij
        w, h = min(ch, n - j), min(ch, n - i)
        grid = {"dimensions": {"width": w, "height": h}, "crsCode": crs,
                "affineTransform": {"scaleX": res, "shearX": 0, "translateX": west + j * res,
                                    "shearY": 0, "scaleY": -res, "translateY": north - i * res}}
        for k in range(4):
            try:
                return i, j, ee.data.computePixels({"expression": img, "fileFormat": "NUMPY_NDARRAY", "grid": grid})
            except Exception as e:
                if k == 3 or "must be less" in str(e):
                    raise
                time.sleep(3 * (k + 1))
    with ThreadPoolExecutor(workers) as ex:
        for i, j, a in ex.map(one, [(i, j) for i in range(0, n, ch) for j in range(0, n, ch)]):
            for b in a.dtype.names:
                out.setdefault(b, np.full((n, n), np.nan, np.float32))[i:i + a.shape[0], j:j + a.shape[1]] = a[b]
    return out


def outlines(lons, lats, deg=0.01, workers=32):
    """Open Buildings v3 polygons in ~1 km cells; a cell over getInfo's 5000-feature cap is split in four."""
    fc = ee.FeatureCollection("GOOGLE/Research/open-buildings/v3/polygons") \
        .filter(ee.Filter.gte("confidence", MIN_CONF)).select(["confidence", "full_plus_code"])
    def get(c):
        try:
            return fc.filterBounds(ee.Geometry.Rectangle(list(c), "EPSG:4326", False)).getInfo()["features"]
        except ee.EEException as e:
            if "5000" not in str(e):
                raise
            w, s, e_, n = c; mx, my = (w + e_) / 2, (s + n) / 2
            return [f for q in ((w, s, mx, my), (mx, s, e_, my), (w, my, mx, n), (mx, my, e_, n)) for f in get(q)]
    w, s, e, n = min(lons), min(lats), max(lons), max(lats)
    kx, ky = max(1, math.ceil((e - w) / deg)), max(1, math.ceil((n - s) / deg))
    cells = [(w + (e - w) * i / kx, s + (n - s) * j / ky, w + (e - w) * (i + 1) / kx, s + (n - s) * (j + 1) / ky)
             for i in range(kx) for j in range(ky)]
    kept = {}
    with ThreadPoolExecutor(workers) as ex:
        for feats in ex.map(get, cells):
            kept.update((f["properties"]["full_plus_code"], f) for f in feats)  # cell edges: de-dup by plus code
    return list(kept.values())


def group_median(lab, vals, nlab):
    """Median of finite vals per label 1..nlab (NaN where a label has none), vectorised."""
    m = (lab > 0) & np.isfinite(vals)
    l, v = lab[m], vals[m]
    o = np.lexsort((v, l)); l, v = l[o], v[o]
    ids = np.arange(1, nlab + 1)
    st, en = np.searchsorted(l, ids, "left"), np.searchsorted(l, ids, "right")
    cnt = en - st
    if v.size == 0:
        return np.full(nlab, np.nan)
    lo, hi = np.clip(st + (cnt - 1) // 2, 0, v.size - 1), np.clip(st + cnt // 2, 0, v.size - 1)
    return np.where(cnt > 0, (v[lo] + v[hi]) / 2, np.nan)


def extrude(blds, z0):
    """LoD1 prisms (roof + walls, no floor), z-up local metres -> (verts float32, faces uint32, code float32). Rings are CCW
    (orient_polygons). Convex rings of one vertex count go through one vectorised fan; concave ones through earcut.
    code per vertex: -(i+1) on the base, +(i+1) on the roof of blds[i] (the viewer's annual slider moves roofs)."""
    import mapbox_earcut as earcut
    groups = {}
    for bi, b in enumerate(blds):
        ring = np.asarray(b["geom"].exterior.coords)[:-1]
        if len(ring) >= 3:
            groups.setdefault(len(ring), []).append((ring, b["z"] - z0, b["h"], bi))
    V, F, Cd, off = [], [], [], 0
    for m, items in groups.items():
        R = np.stack([it[0] for it in items]); zb = np.array([it[1] for it in items]); h = np.array([it[2] for it in items])
        ids = np.array([it[3] for it in items]) + 1.0
        e = np.roll(R, -1, 1) - R; e2 = np.roll(e, -1, 1)
        convex = ((e[..., 0] * e2[..., 1] - e[..., 1] * e2[..., 0]) >= -1e-9).all(1)
        q = np.arange(m); q1 = (q + 1) % m
        walls = np.r_[np.c_[q, q1, q1 + m], np.c_[q, q1 + m, q + m]]
        for sel, fan in ((convex, True), (~convex, False)):
            k = int(sel.sum())
            if not k:
                continue
            Rs, zbs, zts = R[sel], zb[sel], zb[sel] + h[sel]
            verts = np.concatenate([np.dstack([Rs, np.repeat(zbs[:, None], m, 1)]),
                                    np.dstack([Rs, np.repeat(zts[:, None], m, 1)])], 1)  # (k, 2m, 3)
            V.append(verts.reshape(-1, 3))
            Cd.append(np.concatenate([-np.repeat(ids[sel][:, None], m, 1), np.repeat(ids[sel][:, None], m, 1)], 1).ravel())
            if fan:
                tmpl = np.r_[walls, np.c_[np.zeros(m - 2, int), np.arange(1, m - 1), np.arange(2, m)] + m]
                F.append((tmpl[None] + (off + 2 * m * np.arange(k))[:, None, None]).reshape(-1, 3))
            else:
                for i in range(k):
                    tri = earcut.triangulate_float64(Rs[i], np.array([m], dtype=np.uint32)).reshape(-1, 3)
                    F.append(np.r_[walls, tri + m] + off + 2 * m * i)
            off += 2 * m * k
    if not V:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint32), np.zeros(0, np.float32)
    return np.concatenate(V).astype(np.float32), np.concatenate(F).astype(np.uint32), np.concatenate(Cd).astype(np.float32)


def glb_tiles(blds, dtm, west, north, res, half, lat, lon, out, tile_m=1000):
    """3D Tiles 1.1: one GLB per tile_m square (buildings extruded from terrain + a terrain grid), local ENU metres
    around the AOI centre; root transform = ENU->ECEF. glTF is y-up, so vertices are written as (east, up, -north)."""
    import trimesh
    out.mkdir(parents=True, exist_ok=True)
    n = dtm.shape[0]
    to_ecef = Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True)
    ox, oy, oz = to_ecef.transform(lon, lat, float(np.nanmedian(dtm)))
    la, lo = math.radians(lat), math.radians(lon)
    E = [-math.sin(lo), math.cos(lo), 0]
    N = [-math.sin(la) * math.cos(lo), -math.sin(la) * math.sin(lo), math.cos(la)]
    U = [math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)]
    root_tf = [*E, 0, *N, 0, *U, 0, ox, oy, oz, 1]  # column-major
    z0 = float(np.nanmedian(dtm))
    k = max(1, int(round(2 * half / tile_m)))
    step = 2 * half / k
    children = []
    by_tile = {}
    for b in blds:
        cx, cy = b["c"]
        by_tile.setdefault((min(k - 1, int((cx + half) // step)), min(k - 1, int((cy + half) // step))), []).append(b)
    gstep = max(1, int(round(20 / res)))  # terrain grid every ~20 m
    for ti in range(k):
        for tj in range(k):
            x0, y0 = -half + ti * step, -half + tj * step
            meshes = []
            # terrain patch
            c0, c1 = int(ti * step / res), min(n - 1, int((ti + 1) * step / res))
            r0, r1 = int((2 * half - (tj + 1) * step) / res), min(n - 1, int((2 * half - tj * step) / res))
            rows, cols = np.arange(r0, r1 + 1, gstep), np.arange(c0, c1 + 1, gstep)
            if rows[-1] != r1: rows = np.append(rows, r1)
            if cols[-1] != c1: cols = np.append(cols, c1)
            zz = np.nan_to_num(dtm[np.ix_(rows, cols)], nan=z0) - z0
            X, Y = np.meshgrid(cols * res - half, half - rows * res)
            v = np.c_[X.ravel(), Y.ravel(), zz.ravel()]
            R, C = len(rows), len(cols)
            idx = np.arange(R * C).reshape(R, C)
            a, b_, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
            f = np.r_[np.c_[a, c, b_], np.c_[b_, c, d]]
            terr = trimesh.Trimesh(v, f, process=False)
            terr.visual.face_colors = [150, 140, 120, 255]
            meshes.append(terr)
            hmax = float(zz.max())
            tb = by_tile.get((ti, tj), [])
            bv, bf, bc = extrude(tb, z0)
            if len(bv):
                m = trimesh.Trimesh(bv, bf, process=False)
                m.visual.face_colors = [225, 225, 230, 255]
                meshes.append(m)
                hmax = max(hmax, float(bv[:, 2].max()))
            scene = trimesh.util.concatenate(meshes)
            scene.vertices = scene.vertices[:, [0, 2, 1]] * [1, 1, -1]  # z-up ENU -> glTF y-up
            scene.vertex_attributes["_bid"] = np.r_[np.zeros(len(v), np.float32), bc]  # terrain 0, then buildings
            name = f"t_{ti}_{tj}.glb"
            (out / f"t_{ti}_{tj}.years.json").write_text(json.dumps({  # per-year heights for the annual slider
                "years": YEARS, "base": [round(b["z"] - z0, 2) for b in tb],
                "h": [[b["hy"][y] for y in YEARS] for b in tb], "h_shown": [b["h"] for b in tb]}))
            scene.export(out / name)
            zmin = float(zz.min())
            cxm, cym, czm = x0 + step / 2, y0 + step / 2, (zmin + hmax) / 2
            children.append({"boundingVolume": {"box": [cxm, cym, czm, step / 2, 0, 0, 0, step / 2, 0, 0, 0,
                                                        max(1.0, (hmax - zmin) / 2)]},
                             "geometricError": 0, "content": {"uri": name}})
    zs = [c["boundingVolume"]["box"] for c in children]
    zlo = min(b[2] - b[11] for b in zs); zhi = max(b[2] + b[11] for b in zs)
    ts = {"asset": {"version": "1.1", "generator": "depthwizard3 tier_a"}, "geometricError": 2 * half,
          "root": {"transform": root_tf, "refine": "ADD", "geometricError": tile_m,
                   "boundingVolume": {"box": [0, 0, (zlo + zhi) / 2, half, 0, 0, 0, half, 0, 0, 0, (zhi - zlo) / 2 + 1]},
                   "children": children}}
    (out / "tileset.json").write_text(json.dumps(ts))
    return len(children)


def cityjson(blds, epsg, cx, cy, path):
    """CityJSON 2.0, one LoD1 Solid per building (rings CCW), integer vertices in cm, grouped by ring size."""
    groups = {}
    for i, b in enumerate(blds):
        groups.setdefault(len(b["geom"].exterior.coords) - 1, []).append(i)
    verts, objs, off = [], {}, 0
    for m, idx in groups.items():
        R = np.stack([np.asarray(blds[i]["geom"].exterior.coords)[:-1] for i in idx]) + [cx, cy]
        z0 = np.array([blds[i]["z"] for i in idx]); z1 = z0 + np.array([blds[i]["h"] for i in idx])
        k = len(idx)
        v = np.concatenate([np.dstack([R, np.repeat(z0[:, None], m, 1)]), np.dstack([R, np.repeat(z1[:, None], m, 1)])], 1)
        verts.append(np.round(v.reshape(-1, 3) * 100).astype(np.int64))
        q = np.arange(m); q1 = (q + 1) % m
        o = (off + 2 * m * np.arange(k))[:, None]
        bottom = (o + np.arange(m - 1, -1, -1)).tolist(); top = (o + m + q).tolist()
        walls = (o[:, :, None] + np.stack([q, q1, m + q1, m + q], 1)[None]).tolist()
        for j, i in enumerate(idx):
            b = blds[i]
            objs[f"b{i}"] = {"type": "Building",
                             "attributes": {"height": b["h"], "measured": b["measured"], "confidence": b["conf"],
                                            **{f"h{y}": b["hy"][y] for y in YEARS}},
                             "geometry": [{"type": "Solid", "lod": "1",
                                           "boundaries": [[[bottom[j]], [top[j]], *[[w] for w in walls[j]]]]}]}
        off += 2 * m * k
    cj = {"type": "CityJSON", "version": "2.0",
          "transform": {"scale": [0.01, 0.01, 0.01], "translate": [0, 0, 0]},
          "metadata": {"referenceSystem": f"https://www.opengis.net/def/crs/EPSG/0/{epsg}",
                       "title": "Depth Wizard 3 Tier A: Open Buildings v3 outlines, 2.5D Temporal heights"},
          "CityObjects": objs, "vertices": np.concatenate(verts).tolist() if verts else []}
    path.write_text(json.dumps(cj, separators=(",", ":")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lat", type=float); ap.add_argument("lon", type=float)
    ap.add_argument("--half", type=float, default=5000); ap.add_argument("--res", type=float, default=4.0)
    ap.add_argument("--year", type=int, default=2023); ap.add_argument("--out", required=True)
    ap.add_argument("--no-tiles", action="store_true")
    a = ap.parse_args()
    assert a.half <= 5000, "G1 scope: AOI up to 10 x 10 km"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    T = {"t0": time.time()}
    ee_init()
    epsg = utm_epsg(a.lat, a.lon); crs = f"EPSG:{epsg}"
    to_utm = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    cx, cy = (round(v / 10) * 10 for v in to_utm.transform(a.lon, a.lat))
    west, north = cx - a.half, cy + a.half
    n = int(round(2 * a.half / a.res))
    corners = [to_ll.transform(x, y) for x, y in ((cx - a.half, cy - a.half), (cx + a.half, cy - a.half),
                                                  (cx + a.half, cy + a.half), (cx - a.half, cy + a.half))]
    lons, lats = [c[0] for c in corners], [c[1] for c in corners]
    region = ee.Geometry.Polygon([[list(c) for c in corners]], proj="EPSG:4326", geodesic=False)

    # ---- rasters: one image, all bands ----
    ob = ee.ImageCollection("GOOGLE/Research/open-buildings-temporal/v1").filterBounds(region)
    bands = []
    for y in YEARS:
        yc = ob.filterDate(f"{y}-01-01", f"{y + 1}-01-01")
        m = yc.mosaic()  # height in dm where presence > 0.5, else 0 (ponytail: a real 0.0 m height reads as "none")
        bands.append(m.select("building_height").updateMask(m.select("building_presence").gt(PRESENCE_MIN))
                     .multiply(10).round().unmask(0).toUint16().rename(f"h{y}"))
    fabc = ee.ImageCollection("projects/sat-io/open-datasets/FABDEM").filterBounds(region)
    glo = ee.ImageCollection("COPERNICUS/DEM/GLO30_2024_1").filterBounds(region).select("DEM").mosaic()
    dtm = fabc.mosaic().unmask(glo).rename("dtm").setDefaultProjection(fabc.first().projection()).resample("bilinear")
    can = ee.ImageCollection("projects/meta-forest-monitoring-okw37/assets/CanopyHeight").filterBounds(region) \
        .mosaic().rename("canopy").unmask(0).toUint8()
    img = ee.Image.cat(*bands, dtm.toFloat(), can)
    with ThreadPoolExecutor(1) as bg:
        fut = bg.submit(outlines, lons, lats)  # network-bound: overlaps the raster fetch
        R = fetch(img, west, north, n, a.res, crs)
        T["rasters"] = time.time()
        feats = fut.result()
    for y in YEARS:
        R[f"h{y}"] = np.where(R[f"h{y}"] > 0, R[f"h{y}"] / 10, np.nan).astype(np.float32)

    # ---- fusion ----
    H = R[f"h{a.year}"]
    bmask = np.isfinite(H)
    canopy = np.nan_to_num(R["canopy"], nan=0.0)
    ndsm = np.where(bmask, np.nan_to_num(H, nan=0.0), canopy).astype(np.float32)
    src = np.where(bmask, 1, np.where(canopy > 0, 2, 0)).astype(np.uint8)
    dtm_a = R["dtm"]
    tf = from_origin(west, north, a.res, a.res)
    prof = dict(driver="GTiff", height=n, width=n, count=1, crs=crs, transform=tf, compress="deflate", tiled=True)
    for name, arr in (("dtm", dtm_a), ("ndsm", ndsm), ("dsm", dtm_a + ndsm)):
        with rasterio.open(out / f"{name}.tif", "w", dtype="float32", nodata=np.nan, **prof) as d:
            d.write(arr.astype(np.float32), 1)
    with rasterio.open(out / "src.tif", "w", dtype="uint8", nodata=255, **prof) as d:
        d.write(src, 1)

    # ---- footprints -> per-building height per year (median of presence>0.5 pixels in the outline) ----
    T["outlines"] = time.time()
    clip = box(-a.half, -a.half, a.half, a.half)
    rings = [f["geometry"]["coordinates"][0] if f["geometry"]["type"] == "Polygon" else f["geometry"]["coordinates"][0][0]
             for f in feats]  # ponytail: outer ring of the first part only; courtyards and extra parts dropped
    lens = np.fromiter((len(r) for r in rings), int, len(rings))
    ll = np.concatenate([np.asarray(r, float) for r in rings])
    ux, uy = to_utm.transform(ll[:, 0], ll[:, 1])
    geoms = shapely.polygons(shapely.linearrings(np.c_[ux - cx, uy - cy], indices=np.repeat(np.arange(len(rings)), lens)))
    geoms = shapely.make_valid(geoms)
    inside = shapely.within(geoms, clip)
    geoms[~inside] = shapely.intersection(geoms[~inside], clip)
    conf_all = np.array([f["properties"]["confidence"] for f in feats])
    parts, owner = shapely.get_parts(geoms, return_index=True)
    keep = (shapely.get_type_id(parts) == 3) & (shapely.area(parts) >= 4)
    parts = shapely.orient_polygons(shapely.polygons(shapely.get_exterior_ring(
        shapely.simplify(parts[keep], 0.5, preserve_topology=True))))  # every ring CCW from here on
    polys = list(zip(parts, conf_all[owner[keep]]))
    T["polys"] = time.time()
    lab = features.rasterize(((p, i + 1) for i, (p, _) in enumerate(polys)), out_shape=(n, n),
                             transform=from_origin(-a.half, a.half, a.res, a.res), fill=0, dtype="int32",
                             all_touched=True)
    hy = {y: group_median(lab, R[f"h{y}"], len(polys)) for y in YEARS}
    zb = group_median(lab, dtm_a, len(polys))
    zb = np.where(np.isfinite(zb), zb, float(np.nanmedian(dtm_a)))
    T["medians"] = time.time()
    fallback = float(np.nanmedian(hy[a.year])) if np.isfinite(hy[a.year]).any() else 3.0
    blds = []
    for i, (p, conf) in enumerate(polys):
        h = hy[a.year][i]
        blds.append({"geom": p, "conf": conf, "c": (p.centroid.x, p.centroid.y), "z": round(float(zb[i]), 2),
                     "measured": bool(np.isfinite(h)), "h": round(max(2.0, float(h) if np.isfinite(h) else fallback), 1),
                     "hy": {y: (round(float(hy[y][i]), 1) if np.isfinite(hy[y][i]) else None) for y in YEARS}})
    import multiprocessing as mp
    pr = mp.get_context("fork").Process(target=cityjson, args=(blds, epsg, cx, cy, out / "buildings.city.json"))
    pr.start()  # CityJSON in a forked child while this process writes the tiles (2 cores)
    nt = 0 if a.no_tiles else glb_tiles(blds, dtm_a, west, north, a.res, a.half, a.lat, a.lon, out / "tiles")
    T["tiles"] = time.time()
    pr.join()
    assert pr.exitcode == 0, "CityJSON writer failed"
    T["cityjson"] = time.time()
    meta = {"centre": [a.lat, a.lon], "half_m": a.half, "res_m": a.res, "year": a.year, "crs": crs,
            "utm_centre": [cx, cy], "n_px": n, "n_buildings": len(blds),
            "n_measured": int(sum(b["measured"] for b in blds)), "n_tiles": nt,
            "fallback_height_m": round(fallback, 2), "dtm_nan_frac": float(np.isnan(dtm_a).mean()),
            "frac_building_px": float(bmask.mean()), "frac_canopy_px": float((src == 2).mean()),
            "seconds": {k: round(v - T["t0"], 1) for k, v in T.items() if k != "t0"},
            "sources": {"terrain": "FABDEM (GLO-30 2024 fill)", "buildings": "Open Buildings 2.5D Temporal v1",
                        "outlines": "Open Buildings v3 (conf>=0.70)", "canopy": "Meta/WRI 1 m canopy height"}}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
