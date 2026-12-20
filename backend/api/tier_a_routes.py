"""Tier A: AOI -> metric 3D scene from free global products (backend/tier_a/build_aoi.py, then validate_aoi.py).

  POST /api/tier-a/build?lat=&lon=&half=   start a build (half side <= 5000 m); returns {job}
  GET  /api/tier-a/{job}                   {state: running|done|failed, meta, validation}
  GET  /api/tier-a/{job}/{path}            tiles/tileset.json, tiles/*.glb, dsm.tif, buildings.city.json, ...
Needs EARTHENGINE_PROJECT and Earth Engine credentials; without them the build returns 503.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from backend.config import DATA_DIR

router = APIRouter(prefix="/api/tier-a")
ROOT = DATA_DIR / "tier_a"
CODE = Path(__file__).resolve().parent.parent / "tier_a"


@router.post("/build")
def build(lat: float = Query(..., ge=-60, le=60), lon: float = Query(..., ge=-180, le=180),
          half: float = Query(5000, ge=250, le=5000)) -> dict:
    if not os.environ.get("EARTHENGINE_PROJECT"):
        raise HTTPException(status_code=503, detail="Tier A needs Earth Engine (EARTHENGINE_PROJECT is not set).")
    job = uuid.uuid4().hex[:12]
    out = ROOT / job
    out.mkdir(parents=True)
    py = sys.executable
    cmd = f'"{py}" "{CODE}/build_aoi.py" {lat} {lon} --half {half} --out "{out}" && "{py}" "{CODE}/validate_aoi.py" "{out}"'
    # ponytail: one detached process per build, no queue; add a worker pool if concurrent builds matter
    subprocess.Popen(f'({cmd}) > "{out}/log.txt" 2>&1; echo $? > "{out}/exit"', shell=True, start_new_session=True)
    return {"job": job}


def _dir(job: str) -> Path:
    if not job.isalnum() or not (ROOT / job).is_dir():
        raise HTTPException(status_code=404, detail="Unknown job.")
    return ROOT / job


def _read(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


@router.get("/{job}")
def status(job: str) -> dict:
    d = _dir(job)
    code = (d / "exit").read_text().strip() if (d / "exit").exists() else None
    state = "running" if code is None else ("done" if code == "0" else "failed")
    return {"state": state, "meta": _read(d / "meta.json"), "validation": _read(d / "validation.json"),
            "tileset": f"/api/tier-a/{job}/tiles/tileset.json" if (d / "tiles/tileset.json").exists() else None}


@router.get("/{job}/{path:path}")
def asset(job: str, path: str) -> FileResponse:
    d = _dir(job).resolve()
    f = (d / path).resolve()
    if d not in f.parents or not f.is_file() or f.name in ("log.txt", "exit"):
        raise HTTPException(status_code=404, detail="Not found.")
    return FileResponse(f)
