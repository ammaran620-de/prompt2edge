# Data sources

Every dataset and video used by this project, with its licence as read at the source.
Check the licence again before using a source for a new purpose.

| Source | What it is | Licence | Read at | Checked | Used for |
|---|---|---|---|---|---|
| Ultralytics Construction-PPE (November 2026 archive) | 1,000 images (800 train, 200 val), 12 classes. Human-collected and generated images | CC BY 4.0 | Dataset page in the Ultralytics repo: `docs/en/datasets/detect/construction-ppe.md` and `ultralytics/cfg/datasets/construction-ppe.yaml` | 26 Dec 2026 | Training (train split). The 200 val images are the test set and are never trained or tuned on |
| Intel IoT DevKit sample videos | Short recorded videos (worker zone, entry hall, corridor) | CC BY 4.0 | https://github.com/intel-iot-devkit/sample-videos | Recorded in the README | Demo videos and hand-counted checks |
| Ultralytics African Wildlife | Wildlife photos, 4 classes | CC BY 4.0 | Recorded in the README | Recorded in the README | Wildlife retraining example |

Attribution: Construction-PPE and African Wildlife by the Ultralytics team; sample videos by Intel. Prompt2Edge remaps
Construction-PPE to 4 classes (person, helmet, vest, forklift).

Note: Construction-PPE mixes real photos with generated images. Results on it may not match real CCTV footage, which is
why the recorded-video checks are reported separately.
