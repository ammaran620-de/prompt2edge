# Prompt2Edge

**Prompt2Edge watches the CCTV cameras a site already has and alerts the safety team when someone works without a
hard hat or vest, walks too close to a forklift, or steps into a no-go area.** It runs on one ordinary computer on
site, with no cloud and no graphics card, so the video stays on site.

[![A worker steps into a marked bay and the restricted-area alert follows. Recorded run on a public sample video.](docs/assets/clip/restricted_area_alert.gif)](https://ammaran620-de.github.io/prompt2edge/demo/)

*Recorded run on a public sample warehouse video (Intel, CC BY 4.0): the alert came 0.7 s after the worker stepped in.*

**[Try the live demo](https://ammaran620-de.github.io/prompt2edge/demo/)** (opens on a recorded run; it can then run
live on your own laptop or phone) · **[Ask for a free test on your footage](#free-test-on-your-own-footage)** ·
[One-page summary](https://ammaran620-de.github.io/prompt2edge/brief/)

| | Measured on real CCTV-style video |
|---|---|
| **20 of 20** | hard hat and vest alerts were right, each one checked against a hand count |
| **3 of 3** | people stepping into a marked no-go area were caught, with no false alarms |
| **6 cameras** | on one ordinary 4-core computer with no graphics card, each checked at least 4.5 times a second, with alert clips and the two-stage check on |

Where the numbers come from: `results/twostage/video_vote.json`, `results/zones/gate_eval_builtin.json` and
`results/twostage/capacity.json`. Each is written by a script in `scripts/`.

**Known limits**

- It does not catch everything. In the same videos it caught 20 of 26 violations (77%), and on the 200 test photos
  it finds 81% of people without a vest and 78% of people without a hard hat. Most misses are people the person
  detector never finds: in dark clothes, partly hidden, or far from the camera.
- The real-video sample is small (3 public clips, 26 violations). A site's own footage is the real test.
- It has been tested on public sample videos and photos, not yet on a working site. On a new site it runs in
  review-only mode first (on in the example setup), so you can check its alerts before anyone is alerted.
- A person walking in right under the camera, with only their head in view, is usually picked up a second later.
- Licence: AGPL-3.0, because the detection library it uses (Ultralytics) is AGPL-3.0. Building it into a
  closed-source product needs a commercial licence from Ultralytics.

## Free test on your own footage

Send video from one or two of your cameras (10 to 30 minutes, or 100 to 200 still frames). We run Prompt2Edge on
it, check every alert by hand and send you the counts: alerts that were right, alerts that were wrong and
violations it missed. Nothing goes live until the numbers on your own footage are good enough for you.

To ask, [open a free test request](https://github.com/ammaran620-de/prompt2edge/issues/new?template=free-test.md).
Please do not attach footage there, because that page is public; we will agree a private way to send it.

## The video wall

![Prompt2Edge video wall: four cameras with live detections, latest alerts with snapshots, alert timeline](docs/assets/wall/wall_032s.jpg)

The operator video wall running four cameras at once on a 4-core CPU ([140 s recording](docs/assets/wall/wall.mp4)).
Cameras 1 to 3 are real CCTV-style videos; camera 4 replays held-out test photos with human labels. Every alert in the
recording was checked by hand: 34 of 36 alerts on the real videos were right. The browser demo runs the newer rules
(the two-stage hard hat and vest check and the 5-of-8 vote): on the three real videos its own model files gave 19 of
19 alerts right and caught 19 of 26 violations (`results/browser/`).

Project page: **https://ammaran620-de.github.io/prompt2edge/**

## The problem

Construction sites and warehouses already record everything on CCTV, but nobody watches every screen. PPE
violations and people walking next to forklifts are seen after an accident, not before. Cloud video analytics
needs bandwidth, a GPU budget and sending footage off site, which many sites will not accept.

## The system

- **Runs on what the site has:** RTSP sub-streams in, one process for every camera, OpenVINO INT8 on an ordinary
  4-core CPU. No GPU, no cloud, no PyTorch at runtime. 6 cameras per CPU with the default model, the two-stage check and
  alert clips on, 4 with the accurate one.
- **Alerts people can trust:** the detector finds people, then two small classifiers look at each person's enlarged
  head and torso and decide hard hat and vest, yes or no. A violation must hold in 5 of the last 8 analysed frames
  before an alert goes out. On the 200 test photos this two-stage check raised 12 false hard hat or vest alerts where
  the detector alone raised 45 (`results/twostage/test.json`). Forklift drivers are not flagged as "near a forklift".
- **Restricted areas:** draw a zone on a camera, in the site file or by clicking on the camera image in the
  dashboard, and anyone whose feet are inside it raises an alert with a snapshot and a 10 s clip. A zone can also limit the other
  rules to one area, for example "near forklift" only in the loading lane.
- **Built for a control room:** a video wall with live boxes, the latest alerts with snapshots and a timeline;
  per-camera views; alert history with a clip of each alert (5 s before to 5 s after) and Confirm / False alarm review; model switching without a restart.
- **Built to deploy and run:** pip or Docker, automatic camera reconnect, health check and Prometheus metrics,
  webhook delivery with retries, shadow mode for a new site, access token, camera passwords kept out of logs,
  JSON logs, CI on every push.
- **Built to adapt:** `p2e build` takes a client's own labelled dataset (YOLO, COCO or Pascal VOC), checks the
  labels, trains, tests, exports and registers a new model ([docs/RETRAINING.md](docs/RETRAINING.md)). The new
  model can run next to the first one, on a toggle in the same dashboard (wildlife example below).

```mermaid
flowchart LR
  C[RTSP cameras<br>reader thread each, reconnect] --> M[Motion gate]
  M --> S[Scheduler<br>5 fps per camera, batched]
  S --> D[Detector<br>OpenVINO INT8, CPU]
  D --> T[Tracker]
  T --> P[Close-up check<br>hard hat and vest classifiers]
  P --> R[Rules<br>5 of 8 frames]
  R --> V[Second look<br>forklift and zone alerts]
  V --> A[Alerts]
  A --> DB[(History and reviews)]
  A --> W[Webhook]
  DB --> UI[Dashboard and video wall]
```

## Measured results

Everything below was measured here, on a 4-core Xeon with no GPU. The 200 test images were never used for
training or for choosing any setting.

| | Default: YOLO26s | Accurate: YOLO26m |
|---|---|---|
| Detection accuracy (mAP@50, 200 held-out images) | 90.1% (server, INT8); 89.7% in the browser demo (full precision) | 92.0% (server, INT8); 91.8% in the browser demo (full precision) |
| No-hard-hat / no-vest alerts that were right (200 test photos) | 94.5% / 96.1% with the two-stage check (83.6% / 84.6% without it) | 86% / 84% (one-stage check; the two-stage check has not been scored with this model) |
| Cameras per 4-core CPU at 5 fps | 6 with the two-stage check and alert clips on | 4 (not rechecked with clips) |
| Model files | 10 MB, plus 12 MB for the hard hat and vest classifiers | 21 MB |

**Live run, four cameras at once (accurate model, 140 s, shadow mode).** People in the real videos were counted
by hand, second by second, and every alert was checked against that (`scripts/analyse_wall.py`). The videos are
from Intel's sample-videos library (CC BY 4.0).

| Camera | What is in it | Alerts right | Violations caught |
|---|---|---|---|
| Gate, worker zone (real video) | 4 workers, all in hard hat and vest | 0 of 2 (2 false alarms) | nothing to catch |
| Entry hall (real video) | 20 people passing, nobody in PPE | 24 of 24 | 24 of 40 (60%) |
| Corridor (real video) | 6 people, one at a time, no PPE | 10 of 10 | 10 of 12 (83%) |
| Test photos (labelled) | 18 held-out photos, 4 s each | 33 of 39 | 17 of 21 (81%) |

Each camera was analysed at 4.9 to 5.0 frames per second with all four running, and alerts were 265 to 295 ms
behind the video (p95).

On real video the alerts were right 34 times out of 36. The two false alarms were workers in vests flagged
"no vest" while turning. Misses in the entry hall come from the person detector, trained on construction photos,
losing people in dark office clothes filmed from above.

**Restricted-area alert, hand-counted.** Every entry into a drawn zone was counted by eye, every half second, and
each alert was matched to that count (`scripts/zone_eval.py`, files in `results/zones/`). Default model, second
look on.

| Camera and zone | People | Entries caught | False alarms | Time to alert |
|---|---|---|---|---|
| Gate: the bay behind the hazard tape | 6, of whom 3 step in | 3 of 3 | 0 | 0.1 to 0.7 s |
| Entry hall: floor by the right window | 7, of whom 3 step in | 0 of 3 | 0 | none |

The accurate model gives the same counts. A person cut off by the bottom of the frame is judged by the lowest part of their visible body, so with the accurate model one alert came 0.3 s before the hand-counted step in, within the 1 s the count allows. In the gate clip one worker stood for 10 s with his feet just outside
the tape and raised nothing. The hall misses have the same cause as above: the person detector does not find the
people in dark clothes filmed from above. Without the second look the hall gets 1 of 3, because the zoomed pass
did not find that person again at the required confidence.

<details><summary>More measurements</summary>

<!-- RESULTS:START -->
Measured on a 4-core CPU with no GPU. Accuracy is on 200 held-out human-labelled images that nothing was trained or tuned on. Full tables on the project page.

| | Result |
|---|---|
| Detection accuracy, accurate model (YOLO26m INT8, `model: accurate`) | 92.0% mAP@50, 4 cameras per 4-core CPU, 21.5 MB (the full-precision copy in the browser demo: 91.8%) |
| Detection accuracy, default model (YOLO26s INT8) | 90.1% mAP@50 (hard hat 87.4%, vest 93.7%, forklift 82.6%), 9.7 MB (the full-precision copy in the browser demo: 89.7%) |
| No-hard-hat alerts, default model with the two-stage check | precision 94.5%, recall 78.3% |
| No-vest alerts, default model with the two-stage check | precision 96.1%, recall 81.0% |
| Hard hat and vest alerts on 3 real videos (hand-counted, 5-of-8-frame vote) | 20 of 20 alerts right, 20 of 26 violations caught |
| Cameras per 4-core CPU, default model (5 fps target, 4.5 fps pass mark) | 6 with the motion gate, 6 with every frame analysed (27 Dec, two-stage check on (one CPU thread per classifier), alert clips on, shipped default model) |
| Soak test | 5 cameras, 20 min, memory 333 to 348 MB, network camera reconnect pass |
| New detector from text prompts only (no hand labels) | 82.7% mAP@50 |
<!-- RESULTS:END -->

</details>

## Same system, new data: wildlife cameras

![Dashboard toggle switched to Wildlife cameras: four feeds with animal detections, latest sightings, test score](docs/assets/toggle/toggle_wildlife.jpg)

To show the system is not tied to one dataset, `p2e build` was run on a public dataset it had never seen:
Ultralytics African Wildlife (CC BY 4.0), 1,463 photos of buffalo, elephants, rhinos and zebras. One command
checked the labels (24 near-copy photos found, none crossing into test), trained for 62 minutes on this CPU with no
GPU, exported to INT8 and registered the model. The dashboard runs it as a second system: one toggle at the top
switches between site safety and wildlife cameras, each with its own cameras, events, history, settings and a
model card ([recording of the switch](docs/assets/toggle/toggle.mp4)).

| Wildlife model (INT8, 3.2 MB) | Result |
|---|---|
| Accuracy on 216 held-out test photos | 97.0% mAP@50, 81.8% mAP@50-95 |
| Per class (AP@50) | buffalo 95.9%, elephant 98.3%, rhino 99.5%, zebra 94.3% |
| Precision / recall | 96.4% / 90.9% |
| Split train / validation / test | 1,027 / 220 / 216 |
| Speed on this CPU | 12.6 ms per photo at 512 px |
| Whole build, data check to registered model | 63 minutes |

On the dashboard its four feeds replay 32 held-out single-species test photos, 3 s each, next to the site-safety
system on the same CPU. In a 70 s run it raised 62 sightings and all 62 named the animal in the human label
(`scripts/record_toggle.py` checks each one). With both systems sharing the 4 cores, the safety cameras were
analysed at 3.7 fps instead of 5. This dataset is easier than site safety (large animals, and the starting weights
already knew elephants and zebras), so the run proves the pipeline end to end; a real camera deployment needs its
own trial in shadow mode, as for site safety.

## What this project shows

- **Edge optimisation:** INT8 quantisation and OpenVINO on CPU, measured per model and per camera count, with
  the trade-off between the two models stated in numbers.
- **System design for video:** multi-camera ingestion with reconnect, a motion gate, batching across cameras,
  tracking, debounced rules, a second-stage verifier and a webhook that can never stall analysis.
- **False-alarm control:** the confirm window, the second look and the forklift-driver rule were each tested
  against measured false alarms; a change that tripled false alarms on compliant workers was measured and dropped.
- **Honest evaluation:** no tuning on the test set, hand-counted truth for the real videos, every number
  reproducible from a script, and the weak spots written down below.
- **Production habits:** Docker, health checks, metrics, logs, access control, shadow mode, an operator review
  loop, a retraining pipeline, tests and CI on Python 3.10 to 3.13.

## Install and run

```bash
pip install git+https://github.com/ammaran620-de/prompt2edge
p2e demo                      # sample camera, dashboard at http://localhost:8080
                              # the sample clip shows workers who all wear hard hats and vests,
                              # so the right result is boxes on every worker and no alerts
                              # (the toggle at the top switches to the bundled wildlife system)
p2e demo --accurate           # same, with the accurate model

p2e init site.yaml            # write a config, add your RTSP sub-streams
p2e serve --site site.yaml
p2e serve --site site.yaml --showcase site_b@v1   # add a model from p2e build as a second system
```

With Docker: `git clone https://github.com/ammaran620-de/prompt2edge.git && cd prompt2edge && docker compose up`.

Site setup, security and monitoring: [docs/OPERATOR.md](docs/OPERATOR.md). Training on a client's data:
[docs/RETRAINING.md](docs/RETRAINING.md).

## Limits

- The demo videos are short public samples, not a live site, and the public test set mixes real and generated
  images. The number that counts comes from a week in shadow mode on the client's cameras, reviewed in the dashboard.
- The person detector was trained on construction photos only, which caps catches in the office-hall clip at 60%.
- The confirm-and-retry setting was chosen while watching these real clips, so they are not a fully untouched test.
- On still images about one violator in five is missed, mostly small or partly hidden people.
- Capacity was measured on one 4-core Xeon; real cameras, codecs and busy scenes will change it. Rechecked on
  26 Dec 2026 with alert clips on, 6 cameras passed; 8 did not pass that day even with clips off
  (`results/clips/capacity_with_clips.json`).
- Not tested on a GPU or Jetson. The models are standard YOLO26, so they export to TensorRT, but that was not measured.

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
p2e build --dataset work/african-wildlife-coco --name wildlife --base yolo26n.pt --epochs 25 --imgsz 512
python scripts/record_toggle.py --videos work/sample-videos --scene work/scene   # both systems, checks every sighting
python scripts/export_browser.py                 # full-precision ONNX models for the browser demo (docs/demo)
python scripts/experiments.py report             # rebuilds docs/index.html and the table above
```

- **Test set:** the 200 human-labelled validation images of Ultralytics Construction-PPE (CC BY 4.0).
  Nothing is trained or tuned on them. Teacher choice and rule thresholds use 80 held-in training images.
- **Capacity:** simulated cameras from Intel IoT DevKit sample videos (CC BY 4.0), 640x360 at 15 fps in real time,
  run through the shipped runtime. Pass means every camera is served at 4.5 fps or more with p95 latency under 1 s.

## Licence and attribution

AGPL-3.0 (see `LICENSE`), because Ultralytics is AGPL-3.0; closed-source commercial use needs an Ultralytics licence.
Data: Ultralytics Construction-PPE (CC BY 4.0); Ultralytics African Wildlife (CC BY 4.0), 32 of its test
photos bundled for the wildlife system; Intel IoT DevKit sample videos (CC BY 4.0,
github.com/intel-iot-devkit/sample-videos): worker-zone-detection (bundled as `p2e/assets/demo.mp4`),
people-detection and one-by-one-person-detection in the recorded demo. Models: YOLO26s (default), YOLO26m (accurate) and YOLOE-26X (teacher), Ultralytics.
