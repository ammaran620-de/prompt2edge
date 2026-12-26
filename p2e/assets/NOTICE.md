# Bundled files

- `model/`: YOLO26s detector, OpenVINO INT8. Trained with Ultralytics 8.4.233 (AGPL-3.0) on the
  Ultralytics Construction-PPE dataset (CC BY 4.0), human labels remapped to person, helmet, vest, forklift,
  then fine-tuned with frames from the University of Maryland Forklift dataset (Roboflow Universe forklift-u2ivk,
  CC BY 4.0), whose signallers' hard hats and vests were added by a teacher model and checked by eye.
- `model_accurate/`: YOLO26m detector, OpenVINO INT8, trained with Ultralytics 8.4.233 (AGPL-3.0) on the
  Ultralytics Construction-PPE human labels only (CC BY 4.0).
- `demo.mp4`: "worker-zone-detection" from the Intel IoT DevKit sample-videos repository (CC BY 4.0),
  re-encoded to 640x360 at 15 fps.
- `fonts/`: DejaVu Sans (Bitstream Vera licence, see `fonts/LICENSE_DEJAVU`), used to draw the video wall.
