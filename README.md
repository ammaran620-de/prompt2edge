# Prompt2Edge

**Hard hat, vest and forklift-proximity alerts from the CCTV cameras a site already has, on a plain CPU.**

![Prompt2Edge video wall: four cameras with live detections, latest alerts with snapshots, alert timeline](docs/assets/wall/wall_032s.jpg)

The operator video wall with the accurate model on four cameras ([140 s recording](docs/assets/wall/wall.mp4)). Cameras 1 to 3
are real CCTV-style videos; camera 4 replays held-out test photos with human labels. Every alert in the recording
was checked: 34 of 36 alerts on the real videos were right.

Install it with pip, point it at your camera sub-streams, and open the dashboard. A rule has to hold for
several frames and pass a zoomed second look before an alert goes out. No GPU, no PyTorch at runtime.

Two models come in the box, both OpenVINO INT8 and trained on the same human labels:

| | Default: YOLO26s | Accurate: YOLO26m |
|---|---|---|
| Detection accuracy (mAP@50, 200 held-out images) | 89.8% | 92.0% |
| Cameras per 4-core CPU at 5 fps | 8 | 4 |
| No-hard-hat / no-vest alert precision | 88% / 85% | 86% / 84% |
| Model file | 10 MB | 21 MB |
| Site config | `model: builtin` | `model: accurate` |

Project page with demo video and every measured number: **https://ammaran620-de.github.io/prompt2edge/**

## Install and run

```bash
pip install git+https://github.com/ammaran620-de/prompt2edge
p2e demo                      # default model + sample camera, dashboard at http://localhost:8080
p2e demo --accurate           # same, with the accurate model

p2e init site.yaml            # write a config, add your RTSP sub-streams
p2e serve --site site.yaml
```

With Docker (no Python on the host):

```bash
git clone https://github.com/ammaran620-de/prompt2edge.git && cd prompt2edge
docker compose up             # dashboard at http://localhost:8080
```

Python 3.10 or newer. CI installs the built package in a clean environment and runs `p2e demo` and a
health check, and builds and runs the Docker image, on every push.

## Results

<!-- RESULTS:START -->
Measured on a 4-core CPU with no GPU. Accuracy is on 200 held-out human-labelled images that nothing was trained or tuned on. Full tables on the project page.

| | Result |
|---|---|
| Detection accuracy, accurate model (YOLO26m INT8, `model: accurate`) | 92.0% mAP@50, 4 cameras per 4-core CPU, 21.5 MB |
| Detection accuracy, default model (YOLO26s INT8) | 89.8% mAP@50 (hard hat 87.8%, vest 92.7%, forklift 82.2%), 10.4 MB |
| No-hard-hat alerts, default model | precision 88.1%, recall 76.0% |
| No-vest alerts, default model | precision 85.2%, recall 71.1% |
| Cameras per 4-core CPU, default model (5 fps target, 4.5 fps pass mark) | 8 with the motion gate, 8 with every frame analysed |
| Soak test | 5 cameras, 20 min, memory 333 to 348 MB, network camera reconnect pass |
| New detector from text prompts only (no hand labels) | 82.7% mAP@50 |
<!-- RESULTS:END -->

## Dashboard

`p2e serve` (or `p2e demo`) opens a dashboard at http://localhost:8080 with four tabs:

- **Video wall:** every camera with live boxes (cream compliant, amber still checking, red violation), the newest alerts with snapshots,
  counters and a 3-minute alert timeline. The same screen is served as `/wall.jpg` and as an MJPEG stream at
  `/wall.mjpg` for a control-room TV.
- **Cameras:** one live view per camera with its speed, delay, people in view, reconnects and alerts.
- **Alerts:** full history from SQLite (kept across restarts) with filters by rule and camera, zoomable snapshots,
  CSV export, and Confirm / False alarm buttons. The reviews give a precision measured on the site's own footage,
  and `p2e export-reviews` copies the false alarms out as hard examples for the next training round.
- **Settings:** switch between the default and the accurate model without a restart (`POST /settings/model`,
  disable with `P2E_READONLY=1`), plus the thresholds, rules and cameras in use.

**Checked recording (accurate model, 140 s, 4 cameras at once, shadow mode).** `scripts/analyse_wall.py` checks
every alert. The real videos come from Intel's sample-videos library (CC BY 4.0); the people in them were counted by
hand, second by second (`TRUTH` in `scripts/record_wall.py`).

| Camera | What is in it | Alerts right | Violations caught |
|---|---|---|---|
| Gate, worker zone (real video) | 4 workers, all in hard hat and vest | 0 of 2 (2 false alarms) | nothing to catch |
| Entry hall (real video) | 20 people passing over 2.8 loops, nobody in PPE | 24 of 24 | 24 of 40 (60%) |
| Corridor (real video) | 6 people, one at a time, no PPE | 10 of 10 | 10 of 12 (83%) |
| Test photos (labelled) | 18 held-out photos, 4 s each | 33 of 39 | 17 of 21 (81%) |

Speed per camera 4.9 to 5.0 fps with all four running, delay p95 265 to 295 ms, model time 160 ms per batch.

What the numbers say. On real video the alerts are trustworthy: 34 of 36 were right. The two false alarms were
workers in vests flagged as "no vest" while turning. Misses in the entry hall come from the person detector: it
was trained on construction photos and loses people in dark office clothes seen from above for most frames, so
they never reach the 5-of-8-frame confirmation. The 6 wrong alerts on test photos are tiny, distant people in two
wide aerial shots, repeated as the clip looped. Before a pitch on a real site, run a week in shadow mode and
review the alerts in the dashboard: that gives the number that counts.

## What it does

- **Rules:** no hard hat, no vest, person near a forklift, person inside a drawn zone. Per-camera rule lists and zones.
- **Alerts people trust:** a rule must hold in 5 of the last 8 analysed frames, then a zoomed crop is re-checked
  before anything is sent. One alert per person per 30 s. Thresholds per class, tuned on held-in data.
- **Many cameras, one CPU:** a thread per camera (newest frame wins), automatic reconnect with back-off, a motion
  gate that skips empty scenes with a keep-alive, one scheduler for all cameras.
- **Dashboard:** live annotated view per camera, alert feed with snapshots, shadow-mode badge.
- **Integration:** webhook per alert (JSON, retries, bounded queue), JSON Lines log, snapshots,
  Prometheus `/metrics`, `/health` for Docker and load balancers, `/status`, `/alerts`.
- **Shadow mode:** `shadow: true` logs alerts for review and sends nothing, for the first weeks on a new site.
- **Operator review loop:** Confirm / False alarm on every alert, precision per camera and rule at `/reviews`,
  `p2e export-reviews` for retraining.
- **Access control:** set `P2E_TOKEN` and every route except `/health` needs it (Bearer header, or `?token=` once
  in the browser). Without it the service is meant for a trusted network only.
- **Small and distant people:** `min_subject_height` skips people shorter than a share of the frame (shown grey,
  "too far"). Measured on the 80 validation images, a 0.08 cut raises alert precision from 83% to 96% and lowers
  recall from 74% to 56% (`results/min_height_accurate.json`), so it is off by default and a per-site choice.
- **Forklift drivers:** a person mostly inside a forklift's box is treated as its driver, not as a person at risk.

## Architecture

```mermaid
flowchart LR
  subgraph Cameras
    C1[RTSP / HTTP / file<br>one reader thread each<br>newest frame wins, reconnect]
  end
  C1 --> M[Motion gate<br>skips empty scenes]
  M --> S[Scheduler<br>5 fps per camera, batches all cameras]
  S --> D[Detector<br>OpenVINO INT8, CPU]
  D --> T[Tracker<br>IoU, per class]
  T --> R[Rules<br>no hard hat, no vest, near forklift, zones<br>5 of 8 frames, 30 s cooldown]
  R --> V[Second look<br>zoomed crop re-check]
  V --> A[Alert sink]
  A --> DB[(SQLite history<br>operator reviews)]
  A --> J[JSON Lines + snapshots]
  A --> W[Webhook<br>retries, bounded queue]
  DB --> UI[Dashboard<br>video wall, cameras, alerts, settings]
  S --> P[/metrics, /health/]
```

One process runs every camera. Video analysis never waits on the network: webhooks have their own thread and
queue, and each camera reader drops stale frames. Deploy with `pip`, Docker or `compose.yaml`; CI builds the
Docker image and runs a clean install and the tests on Python 3.10 to 3.13.

## Site config

```yaml
spec: builtin             # bundled PPE classes, thresholds and rules (or a path to your own)
model: builtin            # builtin = YOLO26s, accurate = YOLO26m, or a path to an exported OpenVINO folder
analysis_fps: 5
motion: true
verify: true
shadow: true
webhook_url: null
cameras:
  - id: gate-02
    source: rtsp://user:pass@192.168.1.64:554/Streaming/Channels/102   # sub-stream
    rules: [no_helmet, no_vest]
  - id: dock-03
    source: rtsp://...
    zones:
      person_near_forklift: [[0.1, 0.5], [0.9, 0.5], [0.9, 1.0], [0.1, 1.0]]
```

## On a Jetson or GPU server (not tested here)

Both detectors are standard Ultralytics YOLO26 models, so the same weights export to ONNX and then to TensorRT
(`yolo export model=best.pt format=engine half=True` on the device, `trtexec` from ONNX, or `nvinfer` in DeepStream).
The engine, rules, verifier and alerts only need a detector that returns boxes, scores and classes, so a TensorRT
backend is a drop-in next to the OpenVINO one. This was not tested: everything here was built and measured without a GPU.

## Train on a client's dataset

Hand it a labelled dataset in YOLO, COCO or Pascal VOC format and one command checks the labels, trains, scores
the model on a held-out test split, exports it for CPUs, times it, and saves it in a model registry:

```bash
pip install "prompt2edge[train] @ git+https://github.com/ammaran620-de/prompt2edge"
p2e dataset check path/to/client_data           # label problems, duplicates, class counts: report.md
p2e build --dataset path/to/client_data --name site_a --compare site_a@v1
p2e models                                       # every version with its test score and speed
```

The check drops broken images and exact copies, clips boxes that leave the image, flags tiny boxes, rare classes
and unknown class ids, and keeps near copies inside one split so the test score is not inflated. Every build lands
in `models/<name>/vN` with its OpenVINO INT8 model, a `spec.yaml` for its classes and rules, `card.json` with every
number, and a readable `report.md`. Pick any version in the dashboard, or name it in a site config
(`model: site_a@v2`). Full steps: [docs/RETRAINING.md](docs/RETRAINING.md). Running a site: [docs/OPERATOR.md](docs/OPERATOR.md).

<!-- WILDLIFE:START -->
<!-- WILDLIFE:END -->

## A new detector from a text prompt

When a client asks for a new item, a first detector can be built with no hand labels: an open-vocabulary
model (YOLOE-26X) labels the client's own frames from text prompts, and YOLO26s learns from those labels.
On this dataset that model reaches 92% of the human-labelled model's accuracy. It is a fast first version;
the shipped model is trained on human labels.

```bash
pip install "prompt2edge[train] @ git+https://github.com/ammaran620-de/prompt2edge"
p2e autolabel --spec my_spec.yaml --videos /footage --out work/my_ds
p2e train --data work/my_ds/data.yaml --name my_det
p2e export --weights work/train/my_det/weights/best.pt --data work/my_ds/data.yaml
```

## Reproduce every number

```bash
pip install -e ".[train,dev]"
pytest -q
python scripts/select_models.py teacher          # teacher choice (also: thresholds, latency)
python scripts/experiments.py all                # data, labels, training, accuracy, export, rules, capacity
python scripts/tune_rules.py --val-dir work/human_ppe/images/val --labels-root data/construction-ppe/images/train
python scripts/ov_bench.py                       # network-only FP32 / bfloat16 / INT8 timing
python scripts/soak.py --minutes 20              # soak test with a network camera restart
python scripts/demo.py --test-images data/construction-ppe/images/val
python scripts/make_scene.py --test-dir data/construction-ppe/images/val --out work/scene
git clone --depth 1 https://github.com/intel-iot-devkit/sample-videos work/sample-videos   # real clips, CC BY 4.0
python scripts/tune_min_height.py --val-dir work/human_ppe/images/val --labels-root data/construction-ppe/images/train
python scripts/record_wall.py --videos work/sample-videos --scene work/scene --seconds 140 --keep-alerts work/wall_alerts
python scripts/analyse_wall.py --alerts work/wall_alerts --test-dir data/construction-ppe/images/val  # check every alert
python scripts/experiments.py report             # rebuilds docs/index.html and the table above
```

- **Test set:** the 200 human-labelled validation images of Ultralytics Construction-PPE (CC BY 4.0).
  Nothing is trained or tuned on them. Teacher choice and rule thresholds use 80 held-in training images.
- **Capacity:** simulated cameras from Intel IoT DevKit sample videos (CC BY 4.0), 640x360 at 15 fps in real time,
  run through the shipped runtime. Pass means every camera is served at 4.5 fps or more with p95 latency under 1 s.

## Layout

| Part | Where |
|---|---|
| Runtime: streams, motion gate, OpenVINO detector, tracker, rules, verifier, alerts, overlay, engine | `p2e/runtime/` |
| HTTP service and dashboard | `p2e/service.py` |
| CLI (`p2e demo / init / serve / dataset / build / models / export-reviews / autolabel / train / export`) | `p2e/cli.py` |
| Dataset import and checks (YOLO, COCO, VOC), build pipeline, model registry | `p2e/dataset.py`, `p2e/pipeline.py`, `p2e/registry.py` |
| Operator and retraining guides | `docs/OPERATOR.md`, `docs/RETRAINING.md` |
| Alert history and operator reviews (SQLite) | `p2e/runtime/store.py` |
| Bundled model, spec and sample clip | `p2e/assets/` |
| Teachers, auto-labelling, training, evaluation | `p2e/teachers.py`, `p2e/autolabel.py`, `p2e/train.py`, `p2e/evaluate.py` |
| Experiments and measurements | `scripts/`, results in `results/*.json` |

## Limits

- The public test set mixes real and generated images, and the real demo clips are short public samples, not a
  live site. Run a new site in shadow mode first and review its alerts in the dashboard.
- The person detector was trained on construction photos only. In the office-hall clip it loses people in dark
  clothes seen from above, which caps catches there at 60%. More varied person training data is the next step.
- The real-video check was also where the confirm-and-retry setting was chosen (2 s retry tripled false alarms on
  compliant workers, so it was dropped), so those clips are not a fully untouched test.
- Capacity was measured on one 4-core Xeon with public clips; real cameras, codecs and busy scenes will change it.
- On still images about one violator in five is missed, mostly small or partly hidden people.
- The accurate model finds hard hats and vests better, but on the test images its alerts were not more precise.

## Licence and attribution

AGPL-3.0 (see `LICENSE`), because Ultralytics is AGPL-3.0; closed-source commercial use needs an Ultralytics licence.
Data: Ultralytics Construction-PPE (CC BY 4.0); Intel IoT DevKit sample videos (CC BY 4.0,
github.com/intel-iot-devkit/sample-videos): worker-zone-detection (bundled as `p2e/assets/demo.mp4`),
people-detection and one-by-one-person-detection in the recorded demo. Models: YOLO26s (default), YOLO26m (accurate) and YOLOE-26X (teacher), Ultralytics.
