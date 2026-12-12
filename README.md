# Prompt2Edge

**Hard hat, vest and forklift-proximity alerts from the CCTV cameras a site already has, on a plain CPU.**

![Prompt2Edge video wall: four cameras with live detections, latest alerts with snapshots, alert timeline](docs/assets/wall/wall_040s.jpg)

The dashboard's video wall with the accurate model on four cameras ([90 s recording](docs/assets/wall/wall.mp4)). Camera 1 is a
sample site video; cameras 2 to 4 replay held-out test photos picked from the human labels only.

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
- **Alerts:** history with filters by rule and camera, zoomable snapshots and CSV export.
- **Settings:** switch between the default and the accurate model without a restart (`POST /settings/model`,
  disable with `P2E_READONLY=1`), plus the thresholds, rules and cameras in use.

**Checked recording (accurate model, 90 s, 4 cameras, shadow mode).** `scripts/analyse_wall.py` matched every
alert in the recording to the human labels of the photo on screen. Camera 1 is a real video where every worker is
compliant; cameras 2 to 4 replay held-out test photos for 4 s each.

| | Result |
|---|---|
| PPE alerts that were right | 47 of 54 (87%) |
| Labelled violators on screen that got an alert | 37 of 60 (62%) |
| False alerts on the compliant real video | 0 |
| Forklift alerts with a forklift in the labels | 19 of 19 (distance not checked) |
| Speed per camera / delay p95 | 4.9 fps / 220-250 ms |

All 7 wrong alerts were tiny, distant people in two wide shots, repeated as the clips looped. Most misses were
small or partly hidden people, or people on screen for less than the 5-of-8-frame confirmation. Photo replay is
not real video, so treat these numbers as a check of the whole pipeline, not as a site measurement.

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
python scripts/record_wall.py --scene work/scene --seconds 90 --keep-alerts work/wall_alerts   # video wall recording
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
| CLI (`p2e demo / init / serve / autolabel / train / export`) | `p2e/cli.py` |
| Bundled model, spec and sample clip | `p2e/assets/` |
| Teachers, auto-labelling, training, evaluation | `p2e/teachers.py`, `p2e/autolabel.py`, `p2e/train.py`, `p2e/evaluate.py` |
| Experiments and measurements | `scripts/`, results in `results/*.json` |

## Limits

- The public test set mixes real and generated images. Run a new site in shadow mode first and review its alerts.
- Capacity was measured on one 4-core Xeon with public clips; real cameras, codecs and busy scenes will change it.
- On still images about one violator in five is missed, mostly small or partly hidden people.
- The accurate model finds hard hats and vests better, but on the test images its alerts were not more precise.

## Licence and attribution

AGPL-3.0 (see `LICENSE`), because Ultralytics is AGPL-3.0; closed-source commercial use needs an Ultralytics licence.
Data: Ultralytics Construction-PPE (CC BY 4.0); Intel IoT DevKit sample videos (CC BY 4.0), one clip bundled
as `p2e/assets/demo.mp4`. Models: YOLO26s (default), YOLO26m (accurate) and YOLOE-26X (teacher), Ultralytics.
