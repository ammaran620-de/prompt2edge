# wildlife v1

Trained 2026-12-12 from `work/african-wildlife-coco` (coco).

| Held-out test split | PyTorch | OpenVINO INT8 (deployed) |
|---|---|---|
| mAP@50 | 96.7% | 97.0% |
| mAP@50-95 | 83.2% | 81.8% |
| Precision / recall | 94.4% / 92.8% | 96.4% / 90.9% |

Speed on this CPU (x86_64, 4 cores): 12.6 ms per image at 512 px.

| Class | AP@50 (INT8) |
|---|---|
| buffalo | 95.9% |
| elephant | 98.3% |
| rhino | 99.5% |
| zebra | 94.3% |

Dataset: 1463 images, split {'test': 216, 'train': 1027, 'val': 220}. Label problems found and fixed are in `dataset_report.md`.

Training: work/models/yolo26n.pt, 25 epochs, 62 min on cpu.
