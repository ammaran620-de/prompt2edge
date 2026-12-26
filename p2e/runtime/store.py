"""Alert history in SQLite: survives restarts, supports filters and operator review.

Every alert is written here as well as to alerts.jsonl. Operators mark each one as confirmed or a false
alarm; those reviews give a measured precision per camera and rule on the site's own footage, and the
false alarms are the hard examples to add to the next training round (`p2e export-reviews`).
"""
from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

REVIEW_STATES = ("open", "confirmed", "false_alarm")
COLUMNS = ("alert_id", "camera_id", "rule", "track_id", "box", "score", "at_utc", "snapshot", "verified", "shadow",
           "review", "reviewed_at", "clip")


class AlertStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(self.path), check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("""CREATE TABLE IF NOT EXISTS alerts (
            alert_id TEXT PRIMARY KEY, camera_id TEXT, rule TEXT, track_id INTEGER, box TEXT, score REAL,
            at_utc TEXT, snapshot TEXT, verified INTEGER, shadow INTEGER,
            review TEXT DEFAULT 'open', reviewed_at TEXT)""")
        self._db.execute("CREATE INDEX IF NOT EXISTS ix_alerts_at ON alerts(at_utc)")
        have = {r[1] for r in self._db.execute("PRAGMA table_info(alerts)")}
        if "clip" not in have:  # history written before alert clips existed
            self._db.execute("ALTER TABLE alerts ADD COLUMN clip TEXT")
        self._db.commit()

    def add(self, rec: dict) -> None:
        with self._lock:
            self._db.execute("INSERT OR IGNORE INTO alerts (alert_id, camera_id, rule, track_id, box, score, at_utc, "
                             "snapshot, verified, shadow, review, reviewed_at, clip) VALUES (?,?,?,?,?,?,?,?,?,?,'open',NULL,?)",
                             (rec["alert_id"], rec["camera_id"], rec["rule"], rec["track_id"],
                              ",".join(str(v) for v in rec["box"]), rec["score"], rec["at_utc"], rec["snapshot"],
                              int(rec["verified"]), int(rec.get("shadow", False)), rec.get("clip")))
            self._db.commit()

    def query(self, limit: int = 200, rule: str | None = None, camera: str | None = None,
              review: str | None = None, since: str | None = None) -> list[dict]:
        where, args = [], []
        for col, val in (("rule", rule), ("camera_id", camera), ("review", review)):
            if val:
                where.append(f"{col} = ?")
                args.append(val)
        if since:
            where.append("at_utc >= ?")
            args.append(since)
        sql = f"SELECT {', '.join(COLUMNS)} FROM alerts" + (" WHERE " + " AND ".join(where) if where else "") + \
              " ORDER BY at_utc DESC, rowid DESC LIMIT ?"
        with self._lock:
            rows = self._db.execute(sql, (*args, limit)).fetchall()
        out = []
        for r in rows:
            d = dict(zip(COLUMNS, r))
            d["box"] = [float(v) for v in d["box"].split(",")]
            d["verified"], d["shadow"] = bool(d["verified"]), bool(d["shadow"])
            out.append(d)
        return out

    def review(self, alert_id: str, state: str) -> bool:
        if state not in REVIEW_STATES:
            raise ValueError(f"review must be one of {REVIEW_STATES}")
        at = datetime.now(timezone.utc).isoformat(timespec="seconds") if state != "open" else None
        with self._lock:
            cur = self._db.execute("UPDATE alerts SET review = ?, reviewed_at = ? WHERE alert_id = ?",
                                   (state, at, alert_id))
            self._db.commit()
        return cur.rowcount == 1

    def review_stats(self) -> dict:
        """Operator-measured precision, overall and per camera and rule."""
        with self._lock:
            rows = self._db.execute("SELECT camera_id, rule, review, COUNT(*) FROM alerts GROUP BY 1, 2, 3").fetchall()
        groups: dict[tuple[str, str], dict[str, int]] = {}
        for cam, rule, state, n in rows:
            groups.setdefault((cam, rule), {s: 0 for s in REVIEW_STATES})[state] = n

        def summary(c: dict[str, int]) -> dict:
            done = c["confirmed"] + c["false_alarm"]
            return {**c, "reviewed": done, "precision": round(c["confirmed"] / done, 3) if done else None}

        total = {s: sum(g[s] for g in groups.values()) for s in REVIEW_STATES}
        return {"overall": summary(total),
                "by_camera_rule": [{"camera_id": cam, "rule": rule, **summary(c)} for (cam, rule), c in sorted(groups.items())]}

    def close(self) -> None:
        with self._lock:
            self._db.close()
