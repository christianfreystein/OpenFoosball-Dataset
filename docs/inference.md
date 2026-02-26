# Inference Guide

This guide covers running trained YOLO models on images and videos. Both scripts produce annotated outputs that visualize the model's detections.

---

## Crop Modes

Both image and video inference support cropping the input before detection. This focuses the model on the relevant area and improves accuracy.

| Mode | Description |
|---|---|
| `fixed_margin` | Crops a fixed percentage from each edge. Configured via `fixed_margin_left_pct`, `fixed_margin_right_pct`, etc. |
| `playing_field_yolo` | Uses a separate YOLO model to detect the playing field bounding box, then crops to that region. Requires `playing_field_model_path`. |

---

## Image Folder Inference

Run object detection on a folder of images and save annotated results.

### Configuration

Edit `configs/inference/yolo_images.yaml`:

```yaml
input_dir: path/to/your/images
output_dir: path/to/your/output
yolo_model_path: weights/your_model.pt
prediction_confidence: 0.25
crop_mode: "playing_field_yolo"           # or "fixed_margin"
visualization_backend: "supervision"       # or "ultralytics"

# Playing field crop settings (only used when crop_mode is "playing_field_yolo")
playing_field_model_path: weights/yolo11n_playing_field_area.pt
playing_field_class_id: 0
playing_field_confidence: 0.25
playing_field_tolerance: 0.10
playing_field_make_square: true

# Optional: export YOLO-format label files alongside annotated images
export_yolo_labels: false
yolo_labels_dir: null
```

### Run

```bash
python scripts/run_yolo_images_inference.py --config configs/inference/yolo_images.yaml
```

### Output

- Annotated images are saved in the `output_dir` with bounding boxes drawn on them.
- If `export_yolo_labels: true`, YOLO-format `.txt` label files are written alongside the images (useful for semi-automatic labeling).

---

## Video Inference

Run object detection on a video file and produce an annotated output video.

### Configuration

Edit `configs/inference/yolo_video.yaml`:

```yaml
input_video_path: path/to/your/input_video.mp4
output_video_path: path/to/your/output_video.mp4
yolo_model_path: weights/your_model.pt
prediction_confidence: 0.25
crop_mode: "playing_field_yolo"

# Playing field crop settings
playing_field_model_path: weights/yolo11n_playing_field_area.pt
playing_field_class_id: 0
playing_field_confidence: 0.25
playing_field_tolerance: 0.10
playing_field_make_square: true
playing_field_refresh_every_n_frames: 50

# Optional: save per-frame detection data as JSON
json_output_path: null
```

### Run

```bash
python scripts/run_yolo_video_inference.py --config configs/inference/yolo_video.yaml
```

### Output

- An annotated video with bounding boxes and a crop region overlay (if `draw_crop_box: true`).
- If `json_output_path` is set, a JSON file with per-frame detection data is saved. This JSON is used as input for the [Tracking pipeline](tracking.md).

---

## Notes

- **Confidence threshold**: Lower values detect more objects but produce more false positives. Start with `0.25` and adjust based on your results.
- **Playing field cropping** is especially useful for ball detection, where the full frame contains large irrelevant areas (scoreboards, surroundings).
- Both scripts load their configuration from YAML files using dataclasses, so all parameters are type-checked at startup.
