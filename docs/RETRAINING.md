# Training on a client's dataset

One command takes a labelled dataset to a tested, CPU-ready model in the registry.

```bash
pip install "prompt2edge[train] @ git+https://github.com/ammaran620-de/prompt2edge"
p2e dataset check path/to/client_data          # read the report first
p2e build --dataset path/to/client_data --name site_a --base yolo26s.pt --epochs 30
p2e models                                      # list what is in the registry
```

## What the client can hand over

| Format | What it looks like |
|---|---|
| YOLO | `images/` and `labels/` folders (optionally `train/ val/ test/` inside), and a `data.yaml` with `names` |
| COCO | one or more JSON files with `images`, `annotations`, `categories` (for example `instances_train.json`) |
| Pascal VOC | `Annotations/*.xml` with `JPEGImages/`, optionally `ImageSets/Main/train.txt` |

The format is detected. Segmentation polygons in YOLO files are turned into boxes.

## What the check does

`p2e dataset check` reads every image and label and writes `report.md`. It:

- drops images that are missing or will not open, and exact duplicate files;
- clips boxes that stick out of the image and drops empty ones;
- counts tiny boxes (under 4 px), images with no boxes, classes with no boxes or fewer than 30;
- names labels with class ids that are not in the class list;
- finds near copies (two image hashes must both agree) and keeps each group of copies in one split.

If the dataset comes with train, validation and test splits, they are kept, but any test image that nearly copies
a training image is moved to train so the test score is not inflated. Without splits, it makes 70/15/15 by copy
group with a fixed seed.

Read the report before training. Rare classes and many tiny boxes are the usual reasons a model disappoints.

## What `p2e build` does

1. Imports and checks the dataset as above.
2. Trains from `--base` (`yolo26n.pt` small and fast, `yolo26s.pt` the default trade-off, `yolo26m.pt` most
   accurate). Validation picks the best epoch; the test split is never used for that.
3. Scores the trained model on the test split.
4. Exports OpenVINO INT8, calibrated on the validation split, and scores that exported model on the same test
   split, because it is the one that runs on site.
5. Times it on this CPU.
6. With `--compare site_a@v1`, scores the earlier model on the same test split.
7. Saves `models/site_a/vN/` with the model, `spec.yaml`, `card.json` (all numbers and settings),
   `report.md` and the dataset report.

Training time depends on the CPU and dataset. On a 4-core Xeon with no GPU, 1,027 training images at 512 px for
25 epochs with `yolo26n.pt` took 62 minutes, and the whole build 63 minutes. A GPU is used when there is one.

## Rules for the new classes

The new `spec.yaml` lists the classes with a starting threshold of 0.35 and no rules. Add rules there, or pass
them in at build time with `--rules rules.yaml`:

```yaml
thresholds: {person: 0.5, helmet: 0.25}
rules:
  - name: no_helmet
    kind: missing_item                     # a subject without an item in a region of its box
    params: {subject: person, item: helmet, region: top, min_overlap: 0.2}
  - name: near_machine
    kind: proximity                        # a subject within N of its own heights of another class
    params: {subject: person, other: excavator, max_gap_heights: 0.5}
  - name: in_zone
    kind: zone_presence                    # a subject's feet inside a polygon drawn per camera
    params: {subject: person}
```

The rule kinds are `missing_item`, `proximity`, `presence` and `zone_presence`. Any other kind stops the spec from
loading. A `polygon` in `params` limits a rule to one area on every camera; per-camera zones are set in the site
file (see the operator guide).

Then point a site config at it: `model: site_a` (latest) or `model: site_a@v2`.

## Improving a model over time

1. Run the site in shadow mode and review alerts in the dashboard.
2. `p2e export-reviews --alerts runs/alerts --out runs/reviews` copies the false alarms out.
3. Label those frames, add them to the dataset, and run `p2e build --compare site_a@v1`.
4. Switch in the Settings tab only if the new version scores better on the same test split.

## Honest limits

A test split is a sample of the client's own photos. It shows the model learned the classes; it does not prove
accuracy on live cameras with different angles, light and distances. That number comes from reviewed alerts in
shadow mode on the site.

## A first detector from text prompts, with no hand labels

When a client asks for a new item and has no labels yet, an open-vocabulary model (YOLOE-26X) can label their own
frames from text prompts, and a YOLO26s model learns from those labels. On Construction-PPE that model reached
82.7% mAP@50, against 89.8% for the same model trained on human labels. It is a fast first version, not the
finished one.

```bash
p2e autolabel --spec my_spec.yaml --videos /footage --out work/my_ds
p2e train --data work/my_ds/data.yaml --name my_det
p2e export --weights work/train/my_det/weights/best.pt --data work/my_ds/data.yaml
```

## Proof run on a second dataset

To check the whole loop on data it was not built for, the pipeline was given Ultralytics African Wildlife
(CC BY 4.0, 1,463 photos, 4 classes) in COCO format (`scripts/to_coco.py` made the COCO copy from the YOLO
download, to exercise the COCO importer):

```bash
p2e build --dataset work/african-wildlife-coco --name wildlife --base yolo26n.pt --epochs 25 --imgsz 512
```

| | Measured |
|---|---|
| Images | 1,463: 1,027 train, 220 validation, 216 test (the dataset's own split) |
| Label check | 0 broken images, 0 bad boxes, 24 near-duplicate photos found, none crossing into test |
| Test split, deployed OpenVINO INT8 model | mAP@50 97.0%, mAP@50-95 81.8%, precision 96.4%, recall 90.9% |
| Per class (AP@50, INT8) | buffalo 95.9%, elephant 98.3%, rhino 99.5%, zebra 94.3% |
| Same split, PyTorch before export | mAP@50 96.7%, mAP@50-95 83.2% |
| Speed, INT8 on the 4-core CPU | 12.6 ms per image at 512 px |
| Model file | 3.2 MB |
| Time | 62 min training, 63 min for the whole build |

This is an easier dataset than site safety: the animals are large and the starting weights were pretrained on
COCO, which already includes elephants and zebras. It proves the pipeline runs end to end; it says nothing about
accuracy on a client's cameras. The card and report are in `results/wildlife_build/`.

### Running a built model next to the site system

A model from `p2e build` can run in the same service as a second system, with its own cameras, events, history
and settings, and a model card with the numbers above. The dashboard shows a toggle at the top to switch between
them:

```bash
p2e serve --site site.yaml --showcase wildlife@v1   # any registry model that has a samples/ folder
```

The showcase plays the model's held-out test photos (`vN/samples/`, copied there by the build) as four camera
feeds. Its spec gets a `display:` block (title, the noun for what it tracks, the noun for an event) and
`presence` rules, one per class, so every confirmed detection becomes an event. `p2e demo` starts the bundled
wildlife model this way; `--showcase none` turns it off.
