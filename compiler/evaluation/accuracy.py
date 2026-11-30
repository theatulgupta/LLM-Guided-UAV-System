"""Dataset-level object detection accuracy (mAP, Precision, Recall) for ONNX YOLO models."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any


def extract_yolo_box_metrics(metrics: Any) -> dict[str, Any]:
    """Extract mAP@50, mAP@50:95, precision, and recall without fabricating missing values."""
    box = getattr(metrics, "box", None)
    if box is None:
        return {
            "map50": None,
            "map50_95": None,
            "precision": None,
            "recall": None,
            "missing_metrics": ["map50", "map50_95", "precision", "recall"],
        }

    mapping = {
        "map50": "map50",
        "map50_95": "map",
        "precision": "mp",
        "recall": "mr",
    }
    out: dict[str, Any] = {}
    missing: list[str] = []
    for out_key, attr in mapping.items():
        val = getattr(box, attr, None)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            out[out_key] = float(val)
        else:
            out[out_key] = None
            missing.append(out_key)
    if missing:
        out["missing_metrics"] = missing
    return out


def evaluate_yolo_map(
    model_path: Path | str,
    *,
    data_yaml: Path | str = Path("experiments/data/coco128/coco128.yaml"),
    imgsz: int = 640,
    conf: float = 0.001,
    iou: float = 0.7,
    batch: int = 1,
) -> dict[str, Any]:
    """Run Ultralytics validation on coco128 for an ONNX model and return detection metrics."""

    import ultralytics
    from ultralytics import YOLO

    yaml_path = Path(data_yaml).resolve()
    if not yaml_path.is_file():
        root = yaml_path.parent.resolve()
        yaml_path.write_text(
            f"path: {root}\ntrain: images/train2017\nval: images/train2017\nnc: 80\n",
            encoding="utf-8",
        )

    model = YOLO(str(model_path), task="detect")
    metrics = model.val(
        data=str(yaml_path),
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        batch=batch,
        verbose=False,
        plots=False,
    )
    extracted = extract_yolo_box_metrics(metrics)
    extracted.update(
        {
            "dataset": str(yaml_path),
            "imgsz": imgsz,
            "conf": conf,
            "iou": iou,
            "batch": batch,
            "ultralytics_version": getattr(ultralytics, "__version__", None),
        }
    )
    return extracted
