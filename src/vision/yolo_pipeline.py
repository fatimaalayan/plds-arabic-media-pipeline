"""Task 1.2: YOLO object detection with 3 attributes and dynamic Python classes.

Runs YOLO on all images, keeps up to 3 objects per image, computes 3 attributes
per object (color, size, position), converts each detection into an instance of
DetectedObject (with dynamically generated subclasses via type()), exports
outputs/image_objects.json and annotated images.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO

logger = logging.getLogger(__name__)

DEFAULT_IMAGES_DIR = Path("data/images")
DEFAULT_OUTPUT_JSON = Path("outputs/image_objects.json")
DEFAULT_ANNOTATED_DIR = Path("outputs/annotated")
DEFAULT_MODEL = "yolov8n.pt"

# Reference palette for simple dominant-color naming (RGB)
COLOR_PALETTE: dict[str, tuple[int, int, int]] = {
    "black": (20, 20, 20),
    "white": (240, 240, 240),
    "gray": (128, 128, 128),
    "red": (200, 30, 30),
    "green": (40, 160, 60),
    "blue": (40, 80, 200),
    "yellow": (230, 210, 40),
    "orange": (230, 130, 30),
    "brown": (120, 75, 40),
    "purple": (130, 50, 160),
    "pink": (230, 130, 180),
    "cyan": (50, 190, 200),
}


@dataclass
class DetectedObject:
    """Base class for a single detection with its 3 attributes."""

    label: str
    confidence: float
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    color: str
    size: str
    position: str

    def to_dict(self) -> dict[str, Any]:
        """Convert the detection instance to a plain dict."""
        return asdict(self)

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"label={self.label!r}, confidence={self.confidence:.2f}, "
            f"bbox={self.bbox}, color={self.color!r}, "
            f"size={self.size!r}, position={self.position!r})"
        )


_CLASS_REGISTRY: dict[str, type[DetectedObject]] = {}


def make_detected_class(label: str) -> type[DetectedObject]:
    """Dynamically create (and cache) a subclass of DetectedObject per label."""
    clean = re.sub(r"[^a-zA-Z0-9]+", " ", label).strip()
    class_name = "".join(part.capitalize() for part in clean.split()) or "Object"

    if class_name not in _CLASS_REGISTRY:
        _CLASS_REGISTRY[class_name] = type(
            class_name,
            (DetectedObject,),
            {"__module__": __name__},
        )
        logger.debug("Dynamically created class %s", class_name)

    return _CLASS_REGISTRY[class_name]


@dataclass(frozen=True)
class VisionConfig:
    """Configuration for the YOLO vision pipeline."""

    images_dir: Path = DEFAULT_IMAGES_DIR
    output_json: Path = DEFAULT_OUTPUT_JSON
    annotated_dir: Path = DEFAULT_ANNOTATED_DIR
    model_name: str = DEFAULT_MODEL
    conf_threshold: float = 0.15
    max_objects_per_image: int = 3


class YoloVisionPipeline:
    """Runs YOLO inference, computes attributes, and builds Python objects."""

    def __init__(self, config: VisionConfig) -> None:
        self.config = config
        logger.info("Loading YOLO model '%s'...", config.model_name)
        self.model = YOLO(config.model_name)

    @staticmethod
    def _dominant_color_name(crop_rgb: np.ndarray) -> str:
        """Estimate a readable color name for the bbox crop."""
        if crop_rgb.size == 0:
            return "unknown"
        mean_rgb = crop_rgb.reshape(-1, 3).mean(axis=0)
        best_name = "unknown"
        best_dist = float("inf")
        for name, ref in COLOR_PALETTE.items():
            dist = float(np.linalg.norm(mean_rgb - np.array(ref)))
            if dist < best_dist:
                best_dist = dist
                best_name = name
        return best_name

    @staticmethod
    def _size_category(bbox: tuple[int, int, int, int], img_w: int, img_h: int) -> str:
        """Classify object size relative to the image area."""
        x1, y1, x2, y2 = bbox
        obj_area = max(0, x2 - x1) * max(0, y2 - y1)
        ratio = obj_area / float(img_w * img_h) if img_w and img_h else 0.0
        if ratio < 0.05:
            return "small"
        if ratio < 0.15:
            return "medium"
        return "large"

    @staticmethod
    def _position_category(bbox: tuple[int, int, int, int], img_w: int) -> str:
        """Classify horizontal position: left / center / right."""
        x1, _, x2, _ = bbox
        cx = (x1 + x2) / 2.0
        ratio = cx / float(img_w) if img_w else 0.5
        if ratio < 1 / 3:
            return "left"
        if ratio < 2 / 3:
            return "center"
        return "right"

    def _compute_attributes(
        self, image_rgb: np.ndarray, bbox: tuple[int, int, int, int]
    ) -> tuple[str, str, str]:
        """Compute (color, size, position) for a single bounding box."""
        img_h, img_w = image_rgb.shape[:2]
        x1, y1, x2, y2 = bbox
        x1c, y1c = max(0, x1), max(0, y1)
        x2c, y2c = min(img_w, x2), min(img_h, y2)
        crop = image_rgb[y1c:y2c, x1c:x2c]
        color = self._dominant_color_name(crop)
        size = self._size_category((x1, y1, x2, y2), img_w, img_h)
        position = self._position_category((x1, y1, x2, y2), img_w)
        return color, size, position

    def _draw_annotation(
        self, image: Image.Image, detections: list[DetectedObject]
    ) -> Image.Image:
        """Draw bounding boxes and attributes on a copy of the image."""
        annotated = image.copy()
        draw = ImageDraw.Draw(annotated)
        for obj in detections:
            x1, y1, x2, y2 = obj.bbox
            draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=3)
            caption = (
                f"{obj.label} {obj.confidence:.2f} | "
                f"{obj.color},{obj.size},{obj.position}"
            )
            draw.text((x1, max(0, y1 - 14)), caption, fill=(255, 255, 0))
        return annotated

    def process_image(self, image_path: Path) -> dict[str, Any]:
        """Run detection on one image and return structured results."""
        image = Image.open(image_path).convert("RGB")
        image_rgb = np.array(image)
        img_h, img_w = image_rgb.shape[:2]

        results = self.model.predict(
            source=image,
            conf=self.config.conf_threshold,
            verbose=False,
        )

        detections: list[DetectedObject] = []
        raw_dets: list[tuple[float, str, tuple[int, int, int, int]]] = []

        if results:
            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                names = results[0].names
                for i in range(len(boxes)):
                    conf = float(boxes.conf[i].item())
                    cls_id = int(boxes.cls[i].item())
                    label = str(names.get(cls_id, f"class_{cls_id}"))
                    x1, y1, x2, y2 = [int(v) for v in boxes.xyxy[i].tolist()]
                    raw_dets.append((conf, label, (x1, y1, x2, y2)))

        # Keep top-N detections by confidence (default 3)
        raw_dets.sort(key=lambda t: t[0], reverse=True)
        raw_dets = raw_dets[: self.config.max_objects_per_image]

        for conf, label, bbox in raw_dets:
            color, size, position = self._compute_attributes(image_rgb, bbox)
            cls = make_detected_class(label)
            obj = cls(
                label=label,
                confidence=round(conf, 4),
                bbox=bbox,
                color=color,
                size=size,
                position=position,
            )
            detections.append(obj)

        if not detections:
            logger.warning("No detections found in '%s'.", image_path.name)

        annotated = self._draw_annotation(image, detections)
        self.config.annotated_dir.mkdir(parents=True, exist_ok=True)
        annotated.save(self.config.annotated_dir / image_path.name)

        return {
            "image": image_path.name,
            "width": img_w,
            "height": img_h,
            "objects": [obj.to_dict() for obj in detections],
            "object_classes": [obj.__class__.__name__ for obj in detections],
        }

    def run(self) -> Path:
        """Process all images and export image_objects.json."""
        image_paths = sorted(
            p
            for p in self.config.images_dir.rglob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        )
        if not image_paths:
            raise FileNotFoundError(
                f"No images found in '{self.config.images_dir}'."
            )

        logger.info("Found %d image(s) in '%s'.", len(image_paths), self.config.images_dir)
        all_results: list[dict[str, Any]] = []
        for idx, img_path in enumerate(image_paths, start=1):
            logger.info("[%d/%d] Processing %s", idx, len(image_paths), img_path.name)
            all_results.append(self.process_image(img_path))

        self.config.output_json.parent.mkdir(parents=True, exist_ok=True)
        with self.config.output_json.open("w", encoding="utf-8") as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)

        logger.info(
            "Saved results for %d image(s) to '%s'.",
            len(all_results),
            self.config.output_json,
        )
        logger.info(
            "Annotated images saved to '%s'.", self.config.annotated_dir
        )
        return self.config.output_json


def configure_logging(level: str = "INFO") -> None:
    """Configure console logging."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Run YOLO on project images and export attributes + JSON."
    )
    parser.add_argument("--images-dir", type=Path, default=DEFAULT_IMAGES_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--annotated-dir", type=Path, default=DEFAULT_ANNOTATED_DIR)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument(
        "--max-objects",
        type=int,
        default=3,
        help="Maximum number of objects kept per image.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
    )
    return parser.parse_args()


def main() -> int:
    """CLI entrypoint."""
    args = parse_args()
    configure_logging(args.log_level)
    config = VisionConfig(
        images_dir=args.images_dir,
        output_json=args.output,
        annotated_dir=args.annotated_dir,
        model_name=args.model,
        conf_threshold=args.conf,
        max_objects_per_image=args.max_objects,
    )
    try:
        YoloVisionPipeline(config).run()
    except Exception:
        logger.exception("Vision pipeline failed.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())