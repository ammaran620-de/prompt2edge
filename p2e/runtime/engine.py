"""Multi-camera analysis engine.

One scheduler thread serves every camera. Each camera is analysed at a target
rate (for example 5 frames per second, which is enough for safety rules); the
motion gate skips frames where nothing changes; frames that are due are batched
into one detector call. Tracking, rules, the crop verifier and alerts follow.
"""
from __future__ import annotations

import json

import dataclasses
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from p2e.config import DetectorSpec, RuleSpec, load_spec
from p2e.runtime.alerts import AlertSink
from p2e.runtime.clips import ClipRecorder, default_format
from p2e.runtime.detector import Detector, filter_by_class
from p2e.runtime.overlay import draw, draw_zones
from p2e.runtime.motion import MotionGate
from p2e.runtime.rules import RuleEngine, check_polygon
from p2e.runtime.streams import CameraStream
from p2e.runtime.tracker import IouTracker
from p2e.timezones import resolve as resolve_tz
from p2e.runtime.twostage import RULE_PARTS, TwoStage
from p2e.runtime.verifier import CropVerifier

log = logging.getLogger("p2e.engine")


@dataclass
class CameraConfig:
    id: str
    source: str
    rules: list[str] | None = None          # subset of spec rule names; None = all
    zones: dict[str, list[list[float]]] = field(default_factory=dict)  # rule name -> polygon
    name: str | None = None                 # display name on the dashboard and video wall


@dataclass
class SiteConfig:
    spec: str
    model: str
    cameras: list[CameraConfig]
    imgsz: int = 640
    conf: float = 0.35
    analysis_fps: float = 5.0
    max_batch: int = 8
    motion: bool = True
    motion_keepalive_s: float = 2.0
    verify: bool = True
    verify_imgsz: int = 320
    # Second stage for the hard hat and vest rules: small classifiers look at each person's head and torso
    # (p2e/runtime/twostage.py). On the real demo clips it caught 20 of 26 violations with no false alerts, against
    # 17 for the detector check plus the second look (results/twostage/video_vote.json).
    two_stage: bool = True
    alerts_dir: str = "runs/alerts"
    webhook_url: str | None = None
    shadow: bool = False  # log alerts for review without sending them (new-site acceptance period)
    live_view: bool = True  # keep the latest annotated frame per camera for the dashboard
    min_subject_height: float = 0.0  # people shorter than this share of the frame are shown but not judged
    # After the second look rejects a candidate, re-check that person this soon. Measured on the three real demo
    # clips: 2 s caught one more person but tripled false alarms on compliant workers, so the default waits 30 s.
    retry_after_reject_s: float = 30.0
    timezone: str = ""  # clock and alert times on the dashboard, e.g. Asia/Karachi; empty = P2E_TZ or UTC
    # Zones drawn in the dashboard are saved here and win over the site file. Empty = <alerts_dir>/zones.yaml;
    # a site file sets it to <site name>.zones.yaml next to itself.
    zones_file: str = ""
    # A short video with each alert, from clip_before_s before it to clip_after_s after, in <alerts_dir>/clips.
    alert_clips: bool = True
    clip_before_s: float = 5.0
    clip_after_s: float = 5.0
    clip_fps: float = 5.0

    @staticmethod
    def load(path: str | Path) -> "SiteConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        base = Path(path).resolve().parent
        cams = [CameraConfig(id=str(c["id"]), source=str(c["source"]), rules=c.get("rules"),
                             zones=c.get("zones") or {}, name=c.get("name")) for c in raw.pop("cameras")]
        from p2e.assets import resolve
        if raw.get("spec") in (None, "", "builtin") and raw.get("model") not in (None, "", "builtin"):
            from p2e.registry import find
            if raw["model"] == "accurate" or find(str(raw["model"])) is not None:
                raw["spec"] = raw["model"]  # bundled and registry models bring their own spec
        raw["spec"], raw["model"] = resolve(raw.get("spec"), "spec"), resolve(raw.get("model"), "model")
        raw.setdefault("zones_file", str(base / f"{Path(path).stem}.zones.yaml"))
        cfg = SiteConfig(cameras=cams, **raw)
        for attr in ("spec", "model"):
            p = Path(getattr(cfg, attr))
            if not p.is_absolute() and (base / p).exists():
                setattr(cfg, attr, str((base / p).resolve()))
        for cam in cfg.cameras:  # relative video paths are relative to the site file
            p = Path(cam.source)
            if "://" not in cam.source and not cam.source.isdigit() and not p.is_absolute() and (base / p).exists():
                cam.source = str((base / p).resolve())
        return cfg


def snapshot_style(rule, cls: int) -> tuple[str, tuple[int, int, int], tuple[int, int, int]]:
    """Label, box colour and text colour for an alert snapshot, the same as the live view draws them."""
    from p2e.runtime.overlay import CHARCOAL, CLASS_COLOURS, RED, RULE_TEXT
    if rule.kind == "presence":
        return str(rule.params.get("label") or rule.name.replace("_", " ")).upper(), \
            CLASS_COLOURS[cls % len(CLASS_COLOURS)], CHARCOAL
    return RULE_TEXT.get(rule.name, rule.name.replace("_", " ").upper()), RED, (255, 255, 255)


def model_label(model: str | Path) -> str:
    """Folder name of the model, or `name version` from the build card for a model made by p2e build."""
    p = Path(model)
    card = p.parent / "card.json"
    if p.name == "model" and card.is_file():
        try:
            c = json.loads(card.read_text())
            return f"{c.get('name', p.parent.name)} {c.get('version', '')}".strip()
        except (OSError, ValueError):
            pass
    return p.name


def camera_rules(cam: CameraConfig, spec: DetectorSpec) -> list[RuleSpec]:
    """The spec rules this camera runs. With no `rules` list a camera runs every rule, except restricted-area
    (zone_presence) rules it has no zone for: those stay off until a zone is drawn."""
    if cam.rules is not None:
        return [r for r in spec.rules if r.name in cam.rules]
    return [r for r in spec.rules
            if r.kind != "zone_presence" or r.name in cam.zones or r.params.get("polygon")]


def check_cameras(cameras: list[CameraConfig], spec: DetectorSpec) -> None:
    """Stop at startup on a camera config that would silently do the wrong thing.

    Every rule a camera lists must exist, every zone must belong to a rule the camera can run and be a valid
    polygon, and every zone_presence rule a camera lists must have a zone.
    """
    names = [r.name for r in spec.rules]
    for cam in cameras:
        if cam.rules is not None:
            unknown = [n for n in cam.rules if n not in names]
            if unknown:
                raise ValueError(f"Camera {cam.id!r}: unknown rule(s) {', '.join(unknown)}; "
                                 f"the spec has {', '.join(names) or 'no rules'}")
        allowed = names if cam.rules is None else list(cam.rules)
        for name, poly in cam.zones.items():
            if name not in allowed:
                raise ValueError(f"Camera {cam.id!r}: zone {name!r} is not a rule this camera runs "
                                 f"({', '.join(allowed) or 'none'})")
            cam.zones[name] = check_polygon(poly, f"Camera {cam.id!r}, zone {name!r}")
        for r in camera_rules(cam, spec):
            if r.kind == "zone_presence" and r.name not in cam.zones and not r.params.get("polygon"):
                raise ValueError(f"Camera {cam.id!r}: rule {r.name!r} is zone_presence and needs a zone. Add "
                                 f"zones: {{{r.name}: [[x, y], ...]}} to the camera, or leave the rule out of its rules list")


def load_zones_file(path: str | Path) -> dict[str, dict[str, list[list[float]]]]:
    p = Path(path)
    if not p.is_file():
        return {}
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{p}: expected camera id -> {{rule: polygon}}")
    return {str(k): dict(v or {}) for k, v in raw.items()}


def load_two_stage(spec: DetectorSpec) -> TwoStage | None:
    """The bundled hard hat and vest classifiers, for a spec that has those rules; None otherwise or when missing."""
    from p2e.assets import TWOSTAGE
    names = set(spec.class_names)
    if not {"person", "helmet", "vest"} <= names or not any(r.name in RULE_PARTS for r in spec.rules):
        return None
    if not (TWOSTAGE / "twostage.yaml").exists():
        return None
    try:
        return TwoStage.bundled(TWOSTAGE)
    except Exception:  # a broken install falls back to the one-stage check instead of stopping the cameras
        log.exception("two-stage classifiers could not be loaded; using the detector check only")
        return None


class CameraState:
    def __init__(self, cam: CameraConfig, spec: DetectorSpec, cfg: SiteConfig, two_stage=None) -> None:
        self.cfg = cam
        self.two_stage = two_stage
        self.frame: np.ndarray | None = None  # the frame being judged, for the two-stage vote
        self.stream = CameraStream(cam.id, cam.source)
        self.gate = MotionGate(keepalive_s=cfg.motion_keepalive_s) if cfg.motion else None
        self.tracker = IouTracker()
        self.spec = spec
        self.min_subject_height = cfg.min_subject_height
        rules = self._build_rules()
        self.last_slot = 0.0
        self.analysed = 0
        self.skipped_motion = 0
        self.alerts = 0
        self.candidates = 0
        self.latency_ms: deque = deque(maxlen=500)
        self.analysed_at: deque = deque(maxlen=200)
        self.served_at: deque = deque(maxlen=200)  # analysed or deliberately skipped by the motion gate
        self.alert_until: dict[int, tuple[str, float]] = {}  # track id -> (rule, show-until) for the live view
        self.live_jpeg: bytes | None = None
        self.live_frame: np.ndarray | None = None
        self.people_now = 0
        self.objects_now = 0  # tracked subjects of any rule (people on a site, animals at a waterhole)
        self.subject_classes = {spec.index(r.params.get("subject", "person")) for r in rules
                                if r.params.get("subject", "person") in spec.class_names}

    def _build_rules(self) -> list[RuleSpec]:
        rules = [dataclasses.replace(r, params=dict(r.params)) for r in camera_rules(self.cfg, self.spec)]
        for r in rules:
            if r.name in self.cfg.zones:
                r.params = {**r.params, "polygon": self.cfg.zones[r.name]}
        judge = None
        if self.two_stage is not None:
            def judge(rule, track, tracks, wh, _self=self):
                two = _self.two_stage
                return two.vote(_self.frame, rule, _self.spec, track, tracks, wh) if two is not None else None
        self.rules = RuleEngine(self.spec, rules, min_subject_height=self.min_subject_height, judge=judge)
        self.zone_overlay = [(str(r.params.get("label") or r.name.replace("_", " ")).upper(), r.params["polygon"],
                              r.kind == "zone_presence") for r in rules if r.params.get("polygon")]
        return rules

    def set_zone(self, rule: str, polygon: list[list[float]] | None) -> None:
        """Add, replace or (with None) remove this camera's zone for a rule, effective from the next frame."""
        zones = dict(self.cfg.zones)
        if polygon is None:
            zones.pop(rule, None)
        else:
            zones[rule] = polygon
        trial = dataclasses.replace(self.cfg, zones=zones)
        check_cameras([trial], self.spec)  # raises ValueError and changes nothing on a bad zone
        self.cfg.zones = trial.zones
        self._build_rules()

    def snapshot(self) -> dict[str, Any]:
        lat = np.array(self.latency_ms) if self.latency_ms else np.array([0.0])
        now = time.monotonic()
        recent = [t for t in self.analysed_at if now - t <= 10.0]
        served = [t for t in self.served_at if now - t <= 10.0]
        s = self.stream.stats
        return {"id": self.cfg.id, "name": self.cfg.name or self.cfg.id, "connected": s.connected, "source_fps": round(s.fps_measured, 1),
                "frames_read": s.frames_read, "reconnects": s.reconnects, "last_error": s.last_error,
                "analysed": self.analysed, "analysed_fps_10s": round(len(recent) / 10.0, 2),
                "served_fps_10s": round(len(served) / 10.0, 2),
                "skipped_motion": self.skipped_motion, "candidates": self.candidates, "alerts": self.alerts,
                "latency_ms_p50": round(float(np.percentile(lat, 50)), 1), "people_now": self.people_now, "objects_now": self.objects_now,
                "latency_ms_p95": round(float(np.percentile(lat, 95)), 1)}


class Engine:
    def __init__(self, cfg: SiteConfig, detector: Detector | None = None) -> None:
        self.cfg = cfg
        self.spec = load_spec(cfg.spec)
        self.thresholds = self.spec.thresholds(cfg.conf)
        self.detector = detector or Detector(cfg.model, imgsz=cfg.imgsz, conf=min(self.thresholds))
        self.verifier = CropVerifier(self.detector, self.spec, crop_imgsz=cfg.verify_imgsz,
                                     subject_conf=self.thresholds) if cfg.verify else None
        self.zones_path = Path(cfg.zones_file or Path(cfg.alerts_dir) / "zones.yaml")
        saved = load_zones_file(self.zones_path)
        for cam in cfg.cameras:
            if cam.id in saved:
                cam.zones = {**cam.zones, **saved[cam.id]}
        check_cameras(cfg.cameras, self.spec)
        self.sink = AlertSink(cfg.alerts_dir, cfg.webhook_url, shadow=cfg.shadow)
        self.two_stage = load_two_stage(self.spec) if cfg.two_stage else None
        self.cameras = {c.id: CameraState(c, self.spec, cfg, self.two_stage) for c in cfg.cameras}
        self.clips: dict[str, ClipRecorder] = {}
        if cfg.alert_clips:
            fmt = default_format()
            self.clips = {c.id: ClipRecorder(Path(cfg.alerts_dir) / "clips", cfg.clip_before_s, cfg.clip_after_s,
                                             cfg.clip_fps, fmt=fmt) for c in cfg.cameras}
        self.started_at = 0.0
        self.batches = 0
        self.inference_ms: deque = deque(maxlen=500)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def set_zone(self, cam_id: str, rule: str, polygon: list[list[float]] | None) -> dict[str, Any]:
        """Change one camera's zone live and save every camera's zones to the zones file."""
        cam = self.cameras[cam_id]
        cam.set_zone(rule, polygon)
        data = {c.cfg.id: c.cfg.zones for c in self.cameras.values() if c.cfg.zones}
        self.zones_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.zones_path.with_suffix(".tmp")
        tmp.write_text("# Zones per camera, saved from the dashboard. Shares of the frame, 0 to 1.\n"
                       + yaml.safe_dump(data, sort_keys=True), encoding="utf-8")
        tmp.replace(self.zones_path)
        return {"camera": cam_id, "zones": cam.cfg.zones, "saved_to": str(self.zones_path)}

    def switch_model(self, choice: str) -> dict[str, Any]:
        """Swap the detector at runtime: 'builtin' (YOLO26s), 'accurate' (YOLO26m), a registry model
        ('site_a' or 'site_a@v2') or a model folder.

        Bundled and registry models bring their own thresholds; the rules and cameras stay as they are, so a
        registry model must have the same classes as the running spec (checked by the caller).
        """
        from p2e.assets import resolve
        from p2e.registry import find
        model = resolve(choice, "model")
        own_spec = choice in ("builtin", "accurate") or find(choice) is not None
        spec_path = resolve(choice, "spec") if own_spec else self.cfg.spec
        spec = load_spec(spec_path)
        thresholds = spec.thresholds(self.cfg.conf)
        det = Detector(model, imgsz=self.cfg.imgsz, conf=min(thresholds))
        ver = CropVerifier(det, spec, crop_imgsz=self.cfg.verify_imgsz, subject_conf=thresholds) if self.cfg.verify else None
        self.detector, self.verifier, self.thresholds = det, ver, thresholds  # picked up by the next batch
        self.two_stage = load_two_stage(spec) if self.cfg.two_stage else None
        for cam in self.cameras.values():
            cam.two_stage = self.two_stage
        self.cfg.model, self.cfg.spec = model, spec_path
        self.inference_ms.clear()
        return {"model": getattr(det, "label", None) or model_label(model), "thresholds": dict(zip(spec.class_names, thresholds))}

    def start(self) -> "Engine":
        for c in self.cameras.values():
            c.stream.start()
        self.started_at = time.monotonic()
        self._thread = threading.Thread(target=self._loop, name="engine", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(10)
        for c in self.cameras.values():
            c.stream.stop()
        for rec in self.clips.values():
            rec.close()

    def status(self) -> dict[str, Any]:
        inf = np.array(self.inference_ms) if self.inference_ms else np.array([0.0])
        return {"uptime_s": round(time.monotonic() - self.started_at, 1) if self.started_at else 0.0,
                "model": getattr(self.detector, "label", None) or model_label(self.cfg.model), "analysis_fps_target": self.cfg.analysis_fps, "two_stage": self.two_stage is not None,
                "shadow": self.cfg.shadow, "display": self.spec.display, "timezone": resolve_tz(self.cfg.timezone),
                "rules": [{"name": r.name, "label": r.params.get("label")} for r in self.spec.rules],
                "batches": self.batches, "inference_ms_p50": round(float(np.percentile(inf, 50)), 1),
                "verifier_checked": self.verifier.checked if self.verifier else 0,
                "verifier_rejected": self.verifier.rejected if self.verifier else 0,
                "alert_clips": ({"format": next(iter(self.clips.values())).fmt,
                                 "written": sum(r.written for r in self.clips.values()),
                                 "failed": sum(r.failed for r in self.clips.values())} if self.clips else None),
                "cameras": [c.snapshot() for c in self.cameras.values()]}

    # -- scheduler ------------------------------------------------------------
    def _loop(self) -> None:
        period = 1.0 / self.cfg.analysis_fps
        while not self._stop.is_set():
            now = time.monotonic()
            batch = []
            for cam in self.cameras.values():
                if now - cam.last_slot < period:
                    continue
                pkt = cam.stream.latest()
                if pkt is None:
                    continue
                cam.last_slot = now
                if cam.gate is not None and not cam.gate.should_run(pkt.frame, cam.tracker.active, now):
                    cam.skipped_motion += 1
                    cam.served_at.append(now)
                    rec = self.clips.get(cam.cfg.id)
                    if rec is not None:  # a quiet scene still belongs in the seconds before an alert
                        rec.push(pkt.captured_at, draw_zones(pkt.frame.copy(), cam.zone_overlay))
                    continue
                batch.append((cam, pkt))
                if len(batch) >= self.cfg.max_batch:
                    break
            for rec in self.clips.values():
                rec.tick(now)
            if not batch:
                self._stop.wait(0.003)
                continue
            try:
                self._process(batch)
            except Exception:  # noqa: BLE001 - one bad batch must not kill the engine
                log.exception("batch failed")

    def _process(self, batch) -> None:
        t0 = time.monotonic()
        dets = self.detector([pkt.frame for _, pkt in batch])
        self.inference_ms.append((time.monotonic() - t0) * 1000)
        self.batches += 1
        for (cam, pkt), det in zip(batch, dets):
            rec = self.clips.get(cam.cfg.id)
            det = filter_by_class(det, self.thresholds)
            tracks = cam.tracker.update(det.boxes, det.scores, det.classes)
            h, w = pkt.frame.shape[:2]
            cam.frame = pkt.frame
            for cand in cam.rules.update(tracks, (w, h)):
                cam.candidates += 1
                judged = cam.two_stage is not None and cand.rule.name in RULE_PARTS  # already judged on crops
                ok = self.verifier.confirm(pkt.frame, cand.rule, cand.track, tracks) if self.verifier and not judged else True
                if not ok:
                    cam.rules.reject(cand, self.cfg.retry_after_reject_s)
                if ok:
                    cam.alerts += 1
                    now_a = time.monotonic()
                    prev = cam.alert_until.get(cand.track.track_id)
                    names = cand.rule.name
                    if prev and prev[1] >= now_a and cand.rule.name not in prev[0].split("+"):
                        names = prev[0] + "+" + cand.rule.name
                    cam.alert_until[cand.track.track_id] = (names, now_a + 3.0)
                    text, colour, fg = snapshot_style(cand.rule, cand.track.cls)
                    self.sink.emit(cam.cfg.id, cand.rule.name, cand.track.track_id, cand.track.box,
                                   cand.track.score, pkt.frame, verified=self.verifier is not None,
                                   text=text, colour=colour, fg=fg, zones=cam.zone_overlay,
                                   clip_for=(lambda aid, r=rec, t=pkt.captured_at: r.start(aid, t)) if rec else None)
            if self.cfg.live_view:
                now = time.monotonic()
                cam.alert_until = {k: v for k, v in cam.alert_until.items() if v[1] >= now}
                view = draw(draw_zones(pkt.frame.copy(), cam.zone_overlay), self.spec.class_names, tracks,
                            {k: v[0] for k, v in cam.alert_until.items()}, self.cfg.min_subject_height,
                            gear=any(r.kind == "missing_item" for r in cam.rules.rules))
                cam.live_frame = view
                cam.people_now = sum(1 for t in tracks if self.spec.class_names[t.cls] == "person")
                cam.objects_now = sum(1 for t in tracks if t.cls in cam.subject_classes)
                ok_enc, buf = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok_enc:
                    cam.live_jpeg = buf.tobytes()
                if rec is not None:
                    rec.push(pkt.captured_at, view)
            elif rec is not None:
                rec.push(pkt.captured_at, draw_zones(pkt.frame.copy(), cam.zone_overlay))
            done = time.monotonic()
            cam.analysed += 1
            cam.analysed_at.append(done)
            cam.served_at.append(done)
            cam.latency_ms.append((done - pkt.captured_at) * 1000)
