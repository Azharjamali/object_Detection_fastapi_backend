"""Post-processing helpers for detection results."""

from __future__ import annotations

import hashlib

from app.models.detection_model import BoundingBox, DetectionObject

# Friendly display names for common detections
LABEL_ALIASES: dict[str, str] = {
    "tv": "LCD screen / TV",
    "television": "LCD screen / TV",
    "lcd screen": "LCD screen",
    "lcd monitor": "LCD monitor",
    "computer monitor": "Monitor",
    "monitor": "Monitor",
    "display screen": "Display",
    "flat screen tv": "LCD screen / TV",
    "air conditioner": "Air conditioner",
    "ac unit": "Air conditioner",
    "air conditioning unit": "Air conditioner",
    "split ac": "Air conditioner",
    "window air conditioner": "Air conditioner",
    "handbag": "Bag",
    "backpack": "Backpack",
    "suitcase": "Suitcase",
    "purse": "Bag",
    "shopping bag": "Bag",
    "tote bag": "Bag",
    "cell phone": "Phone",
    "smartphone": "Phone",
    "mobile phone": "Phone",
    "computer mouse": "Mouse",
    "remote control": "Remote",
}

# Indoor / daily objects — use relaxed confidence threshold
DAILY_USE_KEYWORDS: frozenset[str] = frozenset(
    {
        "person", "hand", "bag", "backpack", "handbag", "suitcase", "purse",
        "laptop", "tv", "television", "lcd", "monitor", "screen", "display",
        "air conditioner", "ac", "fan", "phone", "keyboard", "mouse", "remote",
        "cup", "bottle", "book", "chair", "sofa", "couch", "desk", "table",
        "clock", "lamp", "door", "window", "plant", "refrigerator", "microwave",
        "oven", "scissors", "watch", "glasses", "headphones", "speaker",
        "tablet", "printer", "camera", "box", "package", "curtain", "bin",
    }
)

SMALL_OBJECT_KEYWORDS: frozenset[str] = frozenset(
    {
        "mouse", "remote", "phone", "cup", "bottle", "watch", "glasses",
        "pen", "pencil", "scissors", "clock", "book", "keyboard", "switch",
        "outlet", "earphones", "headphones",
    }
)


def normalize_label(label: str) -> str:
    """Return a user-friendly display label."""
    key = label.lower().strip()
    if key in LABEL_ALIASES:
        return LABEL_ALIASES[key]
    # Partial match for compound labels
    for alias_key, display in LABEL_ALIASES.items():
        if alias_key in key:
            return display
    return label.strip().title()


def _matches_keywords(label: str, keywords: frozenset[str]) -> bool:
    """Return True if label contains any keyword."""
    lower = label.lower()
    return any(kw in lower for kw in keywords)


def filter_detections(
    detections: list[DetectionObject],
    global_threshold: float,
    small_object_threshold: float,
) -> list[DetectionObject]:
    """Keep detections using class-aware confidence thresholds."""
    kept: list[DetectionObject] = []
    for det in detections:
        label_lower = det.label.lower()
        base = label_lower.split(" (")[0]

        if base == "hand" or _matches_keywords(label_lower, SMALL_OBJECT_KEYWORDS):
            if det.confidence >= small_object_threshold:
                kept.append(det)
        elif _matches_keywords(label_lower, DAILY_USE_KEYWORDS):
            min_conf = min(global_threshold, small_object_threshold + 0.03)
            if det.confidence >= min_conf:
                kept.append(det)
        elif det.confidence >= global_threshold:
            kept.append(det)

    return kept


def _box_iou(a: BoundingBox, b: BoundingBox) -> float:
    """Compute IoU between two bounding boxes."""
    ax2, ay2 = a.x + a.width, a.y + a.height
    bx2, by2 = b.x + b.width, b.y + b.height
    inter_x1 = max(a.x, b.x)
    inter_y1 = max(a.y, b.y)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0:
        return 0.0
    area_a = a.width * a.height
    area_b = b.width * b.height
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0 else 0.0


def nms_detections(
    detections: list[DetectionObject],
    iou_threshold: float = 0.5,
) -> list[DetectionObject]:
    """Apply greedy NMS to remove duplicate overlapping boxes."""
    if len(detections) <= 1:
        return detections

    sorted_dets = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: list[DetectionObject] = []

    for candidate in sorted_dets:
        suppress = False
        for existing in kept:
            if _box_iou(candidate.bbox, existing.bbox) > iou_threshold:
                # Prefer hand labels and higher-confidence boxes
                if "hand" in candidate.label.lower() and "hand" not in existing.label.lower():
                    continue
                suppress = True
                break
        if not suppress:
            kept.append(candidate)

    return kept


def apply_label_aliases(detections: list[DetectionObject]) -> list[DetectionObject]:
    """Apply friendly display names to detection labels."""
    return [
        DetectionObject(
            label=normalize_label(d.label),
            confidence=d.confidence,
            bbox=d.bbox,
            color=d.color,
        )
        for d in detections
    ]


def sort_by_confidence(detections: list[DetectionObject]) -> list[DetectionObject]:
    """Sort detections by confidence descending."""
    return sorted(detections, key=lambda d: d.confidence, reverse=True)


def color_for_label(label: str, palette: list[str]) -> str:
    """Deterministic hex color from label string."""
    digest = hashlib.md5(label.lower().encode()).hexdigest()
    idx = int(digest[:8], 16) % len(palette)
    return palette[idx]
