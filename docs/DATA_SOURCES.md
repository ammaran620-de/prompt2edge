# Data sources

Every dataset and video used by this project, with its licence as read at the source.
Check the licence again before using a source for a new purpose.

| Source | What it is | Licence | Read at | Checked | Used for |
|---|---|---|---|---|---|
| Ultralytics Construction-PPE (November 2026 archive) | 1,000 images (800 train, 200 val), 12 classes. Human-collected and generated images | CC BY 4.0 | Dataset page in the Ultralytics repo: `docs/en/datasets/detect/construction-ppe.md` and `ultralytics/cfg/datasets/construction-ppe.yaml` | 26 Dec 2026 | Training (train split). The 200 val images are the test set and are never trained or tuned on |
| Intel IoT DevKit sample videos | Short recorded videos (worker zone, entry hall, corridor) | CC BY 4.0 | https://github.com/intel-iot-devkit/sample-videos | Recorded in the README | Demo videos and hand-counted checks |
| keremberke/forklift-object-detection (Hugging Face copy of the Roboflow project forklift-dsitv by Mohamed Traore) | 421 photos, 458 forklift and 415 person boxes, COCO format | Marked CC BY 4.0 on its dataset card | The dataset card as pasted by the project owner on 26 Dec 2026; Hugging Face and Roboflow are blocked from this machine, so the card was not read here | 26 Dec 2026 | **Not used.** The photos look collected from the web, and one carries a photographer's copyright mark, so the uploader's CC BY 4.0 may not cover the photos themselves. The owner chose to leave it out on 26 Dec 2026 (results/forklift/licence_check.json) |
| University of Maryland Forklift (Roboflow Universe forklift-u2ivk, version 1, export of 16 Dec 2024) | 1,842 images from 16 videos of an outdoor yard: a forklift and a signaller in a white hard hat and red vest. Each training frame comes 3 times, so 658 distinct frames | CC BY 4.0 | README.dataset.txt and data.yaml inside the export the project owner downloaded (26 Dec 2026); the Roboflow page itself is blocked from this machine. The original filming source is not named | 26 Dec 2026 | Used to fine-tune the shipped default model (26 Dec 2026): 422 training frames from 13 videos, 85 validation frames from 3 others, hard hats and vests added by the teacher and checked by eye (results/maryland, results/finetune). Attribution: University of Maryland workspace on Roboflow Universe |
| Ultralytics YOLO26n-cls weights (assets release v8.4.0) | Small image classifier pretrained on ImageNet, the starting point for the hard hat and vest classifiers of the two-stage check | AGPL-3.0, as the rest of the Ultralytics stack | https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-cls.pt | 27 Dec 2026 | Starting weights only; the classifiers are trained on the Construction-PPE and Maryland crops above (results/twostage). ImageNet images are not shipped |
| Ultralytics African Wildlife | Wildlife photos, 4 classes | CC BY 4.0 | Recorded in the README | Recorded in the README | Wildlife retraining example |

Attribution: Construction-PPE and African Wildlife by the Ultralytics team; sample videos by Intel. Prompt2Edge remaps
Construction-PPE to 4 classes (person, helmet, vest, forklift).

Note: Construction-PPE mixes real photos with generated images. Results on it may not match real CCTV footage, which is
why the recorded-video checks are reported separately.
