# Operator guide

For the person who installs Prompt2Edge on a site and looks after it.

## Install

```bash
pip install git+https://github.com/ammaran620-de/prompt2edge
p2e init site.yaml        # writes a config to edit
p2e serve --site site.yaml --port 8080
```

Or with Docker: edit `configs/site.example.yaml`, then `docker compose up -d`. The container restarts on failure
and Docker uses `/health` to tell when a camera has stopped sending frames.

A 4-core CPU runs 8 cameras with the default model or 4 with the accurate one, at 5 analysed frames per second
each. No GPU is needed.

## Cameras

Use each camera's sub-stream (640x360 to 720p), not the full-resolution main stream:

```yaml
cameras:
  - id: gate-02
    name: Gate 2
    source: rtsp://user:pass@192.168.1.64:554/Streaming/Channels/102
    rules: [no_helmet, no_vest]          # leave out for all rules
  - id: dock-03
    source: rtsp://...
    zones:
      person_near_forklift: [[0.1, 0.5], [0.9, 0.5], [0.9, 1.0], [0.1, 1.0]]   # share of the frame
  - id: desk
    source: "0"                          # a USB webcam
```

### Zones

A zone is a polygon on one camera, written as shares of the frame (0 to 1, at least 3 points). The point that
counts is a person's feet: the bottom centre of their box. Feet on the zone's line count as inside. When a
person is cut off by the bottom of the frame, their feet are out of view, so the lowest quarter of their
visible body counts instead. A zone drawn near the camera does not need to reach the exact bottom edge.

- On `no_helmet`, `no_vest`, `person_near_forklift` or a presence rule, a zone limits the rule to people inside it.
  Without a zone the whole frame counts.
- On a `zone_presence` rule, the zone is the rule: anyone inside it raises an alert. A camera that runs all
  rules turns such a rule on only where it has a zone. A camera that lists the rule in `rules` must have a zone.
- Before a `zone_presence` alert goes out, the second look must find the person again in the zoomed crop, with
  their feet still inside the zone.

### Restricted areas

The bundled specs have a `restricted_area` rule. It stays off on a camera until that camera has a zone for it.
There are two ways to add one:

- In the dashboard: Settings, then Zones next to the camera. Click the corners on the camera image, pick the rule
  and press Save zone. It works from the next frame, no restart. Zones saved this way go to `<site>.zones.yaml`
  next to the site file (or `zones.yaml` in the alerts folder) and win over the site file. With `P2E_READONLY=1`
  the editor only shows the zones, and with `P2E_TOKEN` set it needs the token like every other page.
- In the site file, under the camera's `zones:`. See `configs/restricted_area.example.yaml`.

The zone is drawn on the live view, the video wall and every alert snapshot. Measured results are in the README.

The service will not start, and says which camera and rule to fix, when a zone has a bad polygon, when a zone is
named after a rule the camera does not run (often a typo), or when a camera lists a rule the spec does not have.

Each camera has its own reader thread. A dropped stream reconnects by itself with a growing wait, and passwords
in camera addresses are hidden in logs and in `/status`.

## The first weeks on a new site

Keep `shadow: true`. Alerts are recorded and shown, but nothing goes to the webhook. Each day, open the Alerts tab
and press Confirm or False alarm on each one. The line above the table shows the share that were right. That is
the accuracy on this site, and it is the number to agree with the client before switching to live
(`shadow: false`, set `webhook_url`).

If tiny, far-away people cause false alarms, set `min_subject_height` (for example 0.08 = people shorter than 8%
of the frame are shown grey and not judged). On the validation images this traded recall for precision
(see the README), so decide per camera view.

## Security

- Set `P2E_TOKEN` to require an access token on every route except `/health`. Open the dashboard once as
  `http://host:8080/?token=...`; the browser keeps a cookie after that.
- `P2E_READONLY=1` stops model switching and alert reviews, for a demo screen.
- Put the service behind your VPN or reverse proxy with TLS. It does not terminate TLS itself.

## Monitoring

| What | Where |
|---|---|
| Up or not, per camera | `GET /health` (503 when any camera has sent nothing for 10 s) |
| Speed, delay, alerts, reconnects | `GET /metrics` (Prometheus) |
| Everything at once | `GET /status` |
| Logs | stdout; `P2E_LOG_LEVEL=DEBUG`, `P2E_LOG_FORMAT=json` for a log collector |

Alerts are stored in `alerts_dir`: `alerts.db` (SQLite, history and reviews), `alerts.jsonl`, `snapshots/` and
`clips/`.

### Alert clips

Every alert keeps a short video from 5 s before it to 5 s after (`clip_before_s`, `clip_after_s`, at `clip_fps`,
5 frames a second by default), with the boxes and zones as the live view draws them. Press **Play clip** next to
an alert in the history. The file is saved once the 5 s after the alert have passed, so a brand-new alert shows
its clip a few seconds later; the alert itself and its snapshot go out at once. The alert record and the webhook
carry the clip's file name, served at `GET /clips/<name>`.

Clips are H.264 MP4 when `ffmpeg` is installed (plays on every phone and browser) and WebM otherwise (plays in
Chrome, Edge, Firefox, Android and recent Safari; older iPhones cannot play it). The Docker image has ffmpeg.
Turn clips off with `alert_clips: false`. A 10 s clip at 640x360 is about 0.1 to 0.3 MB as MP4.
Back up that folder. History survives restarts.

## Changing the model

The Settings tab lists the bundled models and every model in the registry (`./models`, or `P2E_REGISTRY`).
Switching takes a few seconds and needs no restart. Only models with the same classes as the running rules can be
switched live; a model for a different job is started from its own site config (`model: wildlife@v1`).
See [RETRAINING.md](RETRAINING.md) to train one.

## When something looks wrong

| Symptom | Check |
|---|---|
| Camera tile grey, `/health` 503 | The stream address and password; `last_error` in `/status` |
| Speed below 5 fps | Too many cameras for the CPU, or the main stream instead of the sub-stream |
| Many false alarms on one camera | Review them, then `p2e export-reviews` and retrain, or raise `min_subject_height` |
| No alerts at all | Shadow mode only stops sending: check the Alerts tab. Check the camera's `rules:` list |
