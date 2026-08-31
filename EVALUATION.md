# Model Evaluation
- **Detector:** `models/best.pt` (custom YOLO, 4 classes: ball, goalkeeper, player, referee)
- **Device:** Apple M2 (MPS)
- **Eval config:** `training/data.eval.yaml`

## Detection accuracy
| Split | Images | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall |
|---|---|---|---|---|---|
| test | 13 | 78.2% | 52.4% | 83.2% | 77.5% |
| val | 38 | 74.7% | 52.7% | 83.6% | 72.3% |

### Per-class — `test` split
| Class | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| ball | 72.1% | 27.3% | 25.2% | 7.4% |
| goalkeeper | 91.6% | 98.6% | 98.0% | 73.9% |
| player | 94.2% | 94.6% | 96.9% | 72.9% |
| referee | 75.1% | 89.7% | 92.5% | 55.6% |

Plots (PR curve, confusion matrix): `runs/detect/val/`

### Per-class — `val` split
| Class | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| ball | 61.5% | 13.8% | 16.4% | 8.0% |
| goalkeeper | 90.9% | 92.6% | 95.3% | 68.4% |
| player | 95.1% | 95.4% | 97.1% | 73.7% |
| referee | 87.0% | 87.6% | 90.1% | 60.6% |

Plots (PR curve, confusion matrix): `runs/detect/val-2/`

## Inference throughput
- Detected **750 frames** in **10.1s** → **74.3 FPS** (detection only, batch 20, on Apple M2 (MPS)).

## Baseline contrast — stock COCO `yolov8n`
Stock yolov8n has **80 generic COCO classes** and no football roles. On frame 0 it produced: `{'person': 21}` — i.e. it collapses referees, goalkeepers, and outfield players into a single `person` class and offers no team/role signal, motivating the custom-trained detector.
