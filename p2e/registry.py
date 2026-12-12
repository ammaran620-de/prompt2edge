"""Model registry: every `p2e build` lands here as a numbered version with its own card.

    models/
      wildlife/
        v1/  model/ (OpenVINO INT8)  spec.yaml  card.json  report.md
        v2/  ...

A site config can name a registry model: `model: wildlife` (latest version) or `model: wildlife@v1`.
The root is ./models, or the folder in P2E_REGISTRY.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path


def root() -> Path:
    return Path(os.environ.get("P2E_REGISTRY", "models")).resolve()


def _versions(name: str, base: Path | None = None) -> list[Path]:
    d = (base or root()) / name
    if not d.is_dir():
        return []
    return sorted((p for p in d.iterdir() if re.fullmatch(r"v\d+", p.name) and (p / "card.json").exists()),
                  key=lambda p: int(p.name[1:]))


def next_version(name: str, base: Path | None = None) -> Path:
    vs = _versions(name, base)
    n = int(vs[-1].name[1:]) + 1 if vs else 1
    return (base or root()) / name / f"v{n}"


def find(ref: str, base: Path | None = None) -> Path | None:
    """'name' -> latest version folder, 'name@v2' -> that version; None when it is not in the registry."""
    name, _, ver = ref.partition("@")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        return None
    vs = _versions(name, base)
    if not vs:
        return None
    if not ver:
        return vs[-1]
    hit = [p for p in vs if p.name == ver]
    return hit[0] if hit else None


def list_models(base: Path | None = None) -> list[dict]:
    r = base or root()
    out = []
    if not r.is_dir():
        return out
    for d in sorted(p for p in r.iterdir() if p.is_dir()):
        for v in _versions(d.name, r):
            card = json.loads((v / "card.json").read_text())
            out.append({"ref": f"{d.name}@{v.name}", "name": d.name, "version": v.name, "path": str(v),
                        "classes": card.get("classes"), "created_utc": card.get("created_utc"),
                        "test": card.get("test_int8") or card.get("test", {}), "speed_ms_per_image": card.get("speed_ms_per_image")})
    return out
