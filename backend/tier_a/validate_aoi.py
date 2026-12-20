"""Depth Wizard 3, P1 Tier A validation panel for one build_aoi.py output folder.

References (independent of the Tier A sources):
  GEDI L2A rh98 (LARSE/GEDI/GEDI02_A_002_MONTHLY, 2019-2023): quality_flag 1, degrade_flag 0, sensitivity > 0.95,
    median over months, on a 24 m grid aligned to the 4 m nDSM; compared with the nDSM maximum in the same 24 m cell
    (rh98 is near the top of a ~25 m footprint). Split by the cell's dominant Tier A source (building / canopy / none).
  OSM buildings with `height` (m) or `building:levels` (x 3.0 m per storey, the usual convention; reported apart):
    compared with the median Tier A building height inside the OSM outline.
Writes <dir>/validation.json and <dir>/sigma.tif (per-pixel 1-sigma = RMSE of the pixel's source class vs GEDI).

  .venv/bin/python tier_a/validate_aoi.py <dir>
"""
from __future__ import annotations

import json, re, sys, time, urllib.parse, urllib.request
from pathlib import Path

import ee
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio import features

sys.path.insert(0, str(Path(__file__).parent))
from build_aoi import ee_init, fetch, group_median  # noqa: E402

STOREY_M = 3.0
CLASSES = {0: "none", 1: "building", 2: "canopy"}


def stats(pred, ref):
    d = pred - ref
    if d.size == 0:
        return {"n": 0}
    return {"n": int(d.size), "rmse": round(float(np.sqrt(np.mean(d ** 2))), 2), "mae": round(float(np.mean(np.abs(d))), 2),
            "bias": round(float(np.mean(d)), 2), "median_abs": round(float(np.median(np.abs(d))), 2),
            "pearson": round(float(np.corrcoef(pred, ref)[0, 1]), 3) if d.size > 2 and pred.std() > 0 and ref.std() > 0 else None}


def gedi(meta, ndsm, src):
    cx, cy = meta["utm_centre"]; half = meta["half_m"]; res = meta["res_m"]
    k = int(round(24 / res)); m = ndsm.shape[0] // k
    west, north = cx - half, cy + half
    col = ee.ImageCollection("LARSE/GEDI/GEDI02_A_002_MONTHLY").filterDate("2019-01-01", "2024-01-01")
    def q(im):
        ok = im.select("quality_flag").eq(1).And(im.select("degrade_flag").eq(0)).And(im.select("sensitivity").gt(0.95))
        return im.select("rh98").updateMask(ok)
    img = col.map(q).median().unmask(-999).toFloat().rename("rh98")
    rh = fetch(img, west, north, m, 24.0, meta["crs"])["rh98"]
    blk = ndsm[:m * k, :m * k].reshape(m, k, m, k)
    pred = np.nanmax(blk, axis=(1, 3))
    s = src[:m * k, :m * k].reshape(m, k, m, k).transpose(0, 2, 1, 3).reshape(m, m, k * k)
    dom = np.apply_along_axis(lambda v: np.bincount(v, minlength=3).argmax(), 2, s)
    ok = (rh > -100) & (rh < 120) & np.isfinite(pred)
    out = {"all": stats(pred[ok], rh[ok])}
    for c, name in CLASSES.items():
        sel = ok & (dom == c)
        out[name] = stats(pred[sel], rh[sel])
    return out


def osm(meta, ndsm, src):
    cx, cy = meta["utm_centre"]; half = meta["half_m"]; res = meta["res_m"]; n = ndsm.shape[0]
    to_ll = Transformer.from_crs(meta["crs"], "EPSG:4326", always_xy=True)
    to_utm = Transformer.from_crs("EPSG:4326", meta["crs"], always_xy=True)
    lo = [to_ll.transform(x, y) for x, y in ((cx - half, cy - half), (cx + half, cy + half), (cx - half, cy + half), (cx + half, cy - half))]
    s, w, nn, e = min(p[1] for p in lo), min(p[0] for p in lo), max(p[1] for p in lo), max(p[0] for p in lo)
    bb = f"({s},{w},{nn},{e})"
    qy = f'[out:json][timeout:120];(way[building][height]{bb};way[building]["building:levels"]{bb};);out geom;'
    req = urllib.request.Request("https://overpass-api.de/api/interpreter", data=urllib.parse.urlencode({"data": qy}).encode(),
                                 headers={"User-Agent": "depthwizard-tier-a-validation/1.0"})
    for k in range(4):
        try:
            els = json.load(urllib.request.urlopen(req, timeout=180))["elements"]; break
        except Exception:
            if k == 3:
                raise
            time.sleep(20 * (k + 1))
    shapes, ref, kind = [], [], []
    num = lambda t: float(m.group(1)) if (m := re.match(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*(m|metres|meters)?\s*$", t or "")) else None
    for el in els:
        t = el.get("tags", {}); g = el.get("geometry")
        if not g or len(g) < 4:
            continue
        h, kd = num(t.get("height")), "height"
        if h is None and (lv := num(t.get("building:levels"))) is not None:
            h, kd = lv * STOREY_M, "levels"
        if h is None or not (2 <= h <= 400):
            continue
        xs, ys = to_utm.transform([p["lon"] for p in g], [p["lat"] for p in g])
        shapes.append({"type": "Polygon", "coordinates": [list(zip(xs, ys))]}); ref.append(h); kind.append(kd)
    if not shapes:
        return {"all": {"n": 0}}
    lab = features.rasterize(((sh, i + 1) for i, sh in enumerate(shapes)), out_shape=(n, n),
                             transform=rasterio.transform.from_origin(cx - half, cy + half, res, res), fill=0, dtype="int32")
    pred = group_median(lab, np.where(src == 1, ndsm, np.nan), len(shapes))
    ref, kind = np.array(ref), np.array(kind)
    ok = np.isfinite(pred)
    out = {"all": stats(pred[ok], ref[ok]), "n_osm_with_height_tags": int(len(shapes)), "n_no_tier_a_building_px": int((~ok).sum())}
    for kd in ("height", "levels"):
        out[kd] = stats(pred[ok & (kind == kd)], ref[ok & (kind == kd)])
    return out


def main(d):
    d = Path(d); meta = json.loads((d / "meta.json").read_text())
    ee_init()
    with rasterio.open(d / "ndsm.tif") as r:
        ndsm = r.read(1); prof = r.profile
    with rasterio.open(d / "src.tif") as r:
        src = r.read(1)
    t0 = time.time()
    res = {"aoi": meta["centre"], "year": meta["year"], "storey_m": STOREY_M,
           "gedi_rh98": gedi(meta, ndsm, src)}
    try:
        res["osm"] = osm(meta, ndsm, src)
    except Exception as e:  # public Overpass is often overloaded (429/502/504): keep the GEDI result
        res["osm"] = {"error": f"{type(e).__name__}: {e}"[:200]}
    res["seconds"] = round(time.time() - t0, 1)
    sig = np.full(ndsm.shape, np.nan, np.float32)
    for c, name in CLASSES.items():
        r_ = res["gedi_rh98"].get(name, {})
        if r_.get("n", 0) >= 30:
            sig[src == c] = r_["rmse"]
    prof.update(dtype="float32", nodata=np.nan)
    with rasterio.open(d / "sigma.tif", "w", **prof) as w:
        w.write(sig, 1)
    res["sigma_source"] = "per-class RMSE vs GEDI rh98 (classes with n >= 30; others NaN)"
    (d / "validation.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
