"""Tier A routes (backend/api/tier_a_routes.py): no Earth Engine -> 503; assets cannot escape the job folder."""
from fastapi.testclient import TestClient

from backend import main
from backend.api import tier_a_routes


def test_tier_a(monkeypatch, tmp_path):
    monkeypatch.setattr(tier_a_routes, "ROOT", tmp_path)
    monkeypatch.delenv("EARTHENGINE_PROJECT", raising=False)
    c = TestClient(main.app)
    assert c.post("/api/tier-a/build?lat=12.97&lon=77.59").status_code == 503
    job = tmp_path / "abc123"
    (job / "tiles").mkdir(parents=True)
    (job / "tiles/tileset.json").write_text("{}")
    (job / "meta.json").write_text('{"n_buildings": 3}')
    (job / "exit").write_text("0\n")
    (tmp_path / "secret.txt").write_text("x")
    s = c.get("/api/tier-a/abc123").json()
    assert s["state"] == "done" and s["meta"]["n_buildings"] == 3 and s["tileset"].endswith("tiles/tileset.json")
    assert c.get("/api/tier-a/abc123/tiles/tileset.json").status_code == 200
    assert c.get("/api/tier-a/abc123/exit").status_code == 404
    assert c.get("/api/tier-a/abc123/..%2Fsecret.txt").status_code == 404
    assert c.get("/api/tier-a/nope").status_code == 404
