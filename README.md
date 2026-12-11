# Prompt2Edge

**New CCTV detectors from a text prompt, running on the CPU boxes clients already own.**

Type a safety rule in plain words ("safety vest", "hard hat", "forklift"). Prompt2Edge labels your own
camera frames with an open-vocabulary model, trains a small detector on those labels, compresses it to
INT8, and runs it live on many cameras at once on a plain CPU, with debounced rules, a second-look
verifier and alerts.

Project page with every measured number: **https://ammaran620-de.github.io/prompt2edge/**

<!-- RESULTS:START -->
Measured on a 4-core CPU with no GPU, on the 200 human-labelled test images that no step ever trains or tunes on. Full tables: the project page.

| Model | mAP@50 | mAP@50-95 |
|---|---|---|
| Teacher YOLOE-26X (text prompts) | 72.5% | 55.6% |
| Distilled edge model YOLO26s, teacher labels | 82.7% | 61.0% |
| YOLO26s on human labels (baseline) | 89.8% | 71.5% |
| Distilled edge model, OpenVINO INT8 | 82.0% | 61.3% |

- OpenVINO INT8: 33 ms per frame, 10.4 MB.
- Cameras analysed in real time (5 fps each, p95 latency under 1 s): 4 with every frame analysed, 6 with the motion gate on the sample videos.
- No vest rule: precision 56.3% → 80.0% with the crop verifier, recall 85.1% → 79.3%.
- No hard hat rule: precision 80.7% → 86.9% with the crop verifier, recall 81.1% → 76.0%.
- Soak: 5 cameras, 20 minutes, network camera killed and restarted mid-run: reconnect pass.
<!-- RESULTS:END -->

## Why this exists

Every video-analytics client asks two things: *"can it also detect this?"* and *"can it run on what we
already have?"*. The first usually costs days of hand labelling; the second usually means a GPU the client
did not budget for. Prompt2Edge answers both, and measures the answer instead of claiming it.

## How it works

```
text prompts ─► open-vocabulary teacher (YOLOE-26X, picked on held-in data) ─► auto-labelled client frames
            ─► distilled edge model (YOLO26s, picked on measured CPU speed) ─► ONNX / OpenVINO INT8
            ─► multi-camera engine: motion gate ─► batched inference ─► tracking ─► rules ─► crop verifier ─► alerts
```

| Part | File | What it does |
|---|---|---|
| Detector spec | `configs/*.yaml`, `p2e/config.py` | Classes, prompts per class, teacher thresholds, alert rules |
| Teachers | `p2e/teachers.py` | YOLOE, YOLO-World, Grounding DINO behind one interface; prompt variants merged per class |
| Auto-labelling | `p2e/autolabel.py`, `p2e/frames.py` | Image folders or CCTV videos (deduplicated samples) to a YOLO dataset, with stats |
| Training | `p2e/train.py` | Ultralytics YOLO training, seeded, timed |
| Evaluation | `p2e/metrics.py`, `p2e/evaluate.py` | One mAP implementation for every model, on human-labelled held-out images |
| Camera streams | `p2e/runtime/streams.py` | Thread per camera, newest frame wins, reconnect with back-off (files, RTSP, HTTP, webcams) |
| Motion gate | `p2e/runtime/motion.py` | Skips the model on static scenes, keep-alive so still people are not missed |
| Tracking | `p2e/runtime/tracker.py` | IoU tracker giving stable ids for debouncing and cooldowns |
| Rules | `p2e/runtime/rules.py` | Missing item (vest, helmet), proximity (person near forklift), zone presence; k-of-n debounce, cooldown |
| Verifier | `p2e/runtime/verifier.py` | Re-checks each candidate on a zoomed crop before alerting |
| Alerts | `p2e/runtime/alerts.py` | JSON Lines, annotated snapshot, webhook with retries on its own thread |
| Engine | `p2e/runtime/engine.py` | One scheduler, per-camera target rate, batching across cameras, per-camera metrics |
| Service | `p2e/service.py` | `/health`, `/metrics` (Prometheus), `/status`, `/alerts`, `/snapshots`, live dashboard |

## Quick start (CPU)

```bash
git clone https://github.com/ammaran620-de/prompt2edge.git && cd prompt2edge
python -m venv .venv && . .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt --extra-index-url https://download.pytorch.org/whl/cpu
pytest -q                                   # unit + end-to-end tests, no weights needed

python scripts/select_models.py teacher     # teacher choice; also: thresholds, latency
python scripts/experiments.py all           # data, labels, training, accuracy, export, rules, capacity
python scripts/ov_bench.py                  # network-only FP32 / bfloat16 / INT8 timing
python scripts/soak.py --model work/train/edge_auto/weights/best_int8_openvino_model --videos data/substreams --minutes 20         # soak test with a network camera restart
```

Run the live service on your own cameras:

```bash
cp configs/site.example.yaml configs/site.yaml   # add your RTSP sub-streams
P2E_SITE=configs/site.yaml uvicorn p2e.service:app --host 0.0.0.0 --port 8080
# or: docker compose up --build
```

## A new detector for a new client

1. Write a spec: copy `configs/construction_ppe.yaml`, change the class names and prompts.
2. Point auto-labelling at the client's own footage (videos are sampled and deduplicated):
   `python -m p2e.cli autolabel --spec configs/my.yaml --videos /footage --out work/my_ds`
3. Train and export: `python -m p2e.cli train --data work/my_ds/data.yaml --name my_det` then `python -m p2e.cli export --weights work/train/my_det/weights/best.pt --data work/my_ds/data.yaml`
4. Run with `shadow: true` in the site config (alerts are logged for review, nothing is sent), then go live.

## What is measured, and how

`scripts/experiments.py` runs every step and writes `results/*.json`; `docs/index.html` is generated
from those files only. Hardware and package versions are stored with each result.

- **Human input:** 80 labelled images (10% of the training split) choose the teacher and set its per-class
  thresholds. No human label trains the edge model. The 200-image test set is never used for any choice.
- **Accuracy:** Construction-PPE (Ultralytics, CC BY 4.0). Two YOLO26s edge models train on the 800 training images,
  one on teacher labels and one on human labels, same recipe and split. All models are scored on the
  200 validation images with human labels, which no model trains or tunes on.
- **Speed:** one frame at a time on CPU for PyTorch, ONNX Runtime, OpenVINO FP32 and INT8.
- **Capacity:** simulated cameras from Intel IoT DevKit sample videos (CC BY 4.0), 640x360 at 15 fps,
  paced to real time. Pass = every camera served at 5 analysed fps with p95 latency under 1 s.
- **False alarms:** person-level PPE violations on the 200 held-out images, with and without the verifier.

## Honest limits

- The dataset mixes real and generated images; a new site needs its own check on its own footage.
- Capacity comes from simulated cameras on one CPU; real cameras and scenes will change it.
- Where the teacher is weak on a class, the distilled model is too. The per-class table shows it.
- Ultralytics is AGPL-3.0, so this project is AGPL-3.0. Closed commercial use needs an Ultralytics licence.

## Licence and attribution

AGPL-3.0 (see `LICENSE`). Data: Ultralytics Construction-PPE dataset, Ultralytics team, CC BY 4.0;
Intel IoT DevKit sample videos, CC BY 4.0. Models: Ultralytics YOLOE-26X (teacher) and YOLO26s (edge model).
