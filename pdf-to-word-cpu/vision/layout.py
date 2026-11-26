"""
layout.py — DocLayout-YOLO ONNX CPU inference for document layout detection.

Responsibilities:
  1. Load DocLayout-YOLO ONNX model (CPU only)
  2. Preprocess a PIL image for YOLO inference
  3. Run inference and return detected bounding boxes + labels
  4. Apply NMS and confidence thresholding
  5. Map YOLO class IDs to our canonical block types

YOLO class map (DocLayout-YOLO D4 / publaynet-based):
  0  = text        -> paragraph
  1  = title       -> title
  2  = list        -> list
  3  = table       -> table
  4  = figure      -> image
  (extended classes in doclayout_yolo D4)
  5  = figure_caption -> caption
  6  = section_header -> heading
  7  = page_header    -> header
  8  = page_footer    -> footer
  9  = abandoned      -> (skip)
  
If model returns fewer classes, we fall back to 5-class mapping.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Class ID -> canonical block type mapping
# ---------------------------------------------------------------------------
# DocLayout-YOLO DocStructBench (YOLOv10m) class names:
#   {0: 'title', 1: 'plain text', 2: 'abandon', 3: 'figure',
#    4: 'figure_caption', 5: 'table', 6: 'table_caption',
#    7: 'table_footnote', 8: 'isolate_formula', 9: 'formula_caption'}
YOLO_NAME_TO_CANONICAL = {
    "title": "title",
    "plain text": "paragraph",
    "text": "paragraph",
    "abandon": None,
    "figure": "image",
    "figure_caption": "caption",
    "table": "table",
    "table_caption": "caption",
    "table_footnote": "paragraph",
    "isolate_formula": "paragraph",
    "formula_caption": "caption",
    "list": "list",
    "section_header": "heading",
    "page_header": "header",
    "page_footer": "footer",
}

YOLO_CLASS_MAP_EXTENDED = {
    0: "title",
    1: "paragraph",
    2: None,          # abandon (headers/footers/artifacts)
    3: "image",
    4: "caption",
    5: "table",
    6: "caption",
    7: "paragraph",
    8: "paragraph",
    9: "caption",
}

YOLO_CLASS_MAP_5 = {
    0: "paragraph",
    1: "title",
    2: "list",
    3: "table",
    4: "image",
}

# Confidence threshold: below this, mark block as low-confidence
YOLO_CONFIDENCE_THRESHOLD = 0.50   # detection threshold
FALLBACK_THRESHOLD = 0.70           # below this -> flag for SmolDocling fallback

# ---------------------------------------------------------------------------
# Model input size (DocLayout-YOLO expects 1024x1024 or 640x640)
# ---------------------------------------------------------------------------
MODEL_INPUT_SIZE = 1024  # DocLayout-YOLO D4 uses 1024


def load_onnx_model(model_path: str):
    """
    Load an ONNX model using onnxruntime with CPUExecutionProvider ONLY.
    Raises RuntimeError if GPU provider is somehow selected.
    """
    try:
        import onnxruntime as ort
    except ImportError:
        raise ImportError(
            "onnxruntime is not installed. Run: pip install onnxruntime"
        )

    # Force CPU only — NEVER allow CUDAExecutionProvider
    providers = ["CPUExecutionProvider"]
    
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # Limit threads to stay within CPU budget
    sess_options.intra_op_num_threads = 4
    sess_options.inter_op_num_threads = 2
    sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    logger.info(f"Loading ONNX model: {model_path} (CPU only)")
    session = ort.InferenceSession(
        model_path,
        sess_options=sess_options,
        providers=providers,
    )
    
    # Verify no GPU provider slipped in
    active_providers = session.get_providers()
    if any("CUDA" in p or "GPU" in p or "TensorRT" in p for p in active_providers):
        raise RuntimeError(f"GPU provider detected! Active providers: {active_providers}. This tool is CPU-only.")
    
    logger.info(f"Model loaded. Active providers: {active_providers}")
    return session


def preprocess_image(pil_img: Image.Image, target_size: int = MODEL_INPUT_SIZE):
    """
    Resize image to target_size x target_size, normalize to [0,1],
    return (tensor, scale_x, scale_y, pad_x, pad_y).
    
    Uses letterbox padding to maintain aspect ratio.
    """
    orig_w, orig_h = pil_img.size
    
    # Compute scale to fit in target_size while maintaining aspect ratio
    scale = min(target_size / orig_w, target_size / orig_h)
    new_w = int(orig_w * scale)
    new_h = int(orig_h * scale)
    
    # Resize
    resized = pil_img.resize((new_w, new_h), Image.LANCZOS)
    
    # Create canvas with gray padding (114 is YOLO standard)
    canvas = Image.new("RGB", (target_size, target_size), (114, 114, 114))
    pad_x = (target_size - new_w) // 2
    pad_y = (target_size - new_h) // 2
    canvas.paste(resized, (pad_x, pad_y))
    
    # Convert to numpy, normalize to [0, 1], change to CHW
    arr = np.array(canvas, dtype=np.float32) / 255.0
    arr = arr.transpose(2, 0, 1)   # HWC -> CHW
    arr = arr[np.newaxis, ...]     # add batch dim -> (1, 3, H, W)
    
    return arr, scale, pad_x, pad_y, orig_w, orig_h


def postprocess_yolo(
    raw_output: np.ndarray,
    scale: float,
    pad_x: int,
    pad_y: int,
    orig_w: int,
    orig_h: int,
    conf_threshold: float = YOLO_CONFIDENCE_THRESHOLD,
    iou_threshold: float = 0.45,
) -> list[dict]:
    """
    Parse raw YOLO output tensor and return list of detection dicts.
    
    Supports two output shapes:
      - (1, num_detections, 6)  : [x1, y1, x2, y2, conf, class_id]
      - (1, 4+num_classes, anchors): standard YOLOv8/v10 format
    
    Returns boxes in original image pixel coordinates.
    """
    # Squeeze batch dimension
    if raw_output.ndim == 3 and raw_output.shape[0] == 1:
        raw_output = raw_output[0]  # (num_det, 6) or (4+nc, anchors)
    
    detections = []
    
    # --- Handle YOLOv8/v10 format ---
    # (300, 6) = [x1, y1, x2, y2, conf, class_id] -> do NOT transpose!
    # (4+nc, num_anchors) where shape[1] > shape[0] -> transpose to (num_anchors, 4+nc)
    if raw_output.ndim == 2 and raw_output.shape[1] != 6 and raw_output.shape[0] < raw_output.shape[1]:
        raw_output = raw_output.T
    
    if raw_output.ndim == 2:
        num_boxes = raw_output.shape[0]
        num_cols = raw_output.shape[1]
        
        if num_cols == 6:
            # Format: [x1, y1, x2, y2, conf, class_id]
            for i in range(num_boxes):
                x1, y1, x2, y2, conf, cls = raw_output[i]
                if conf >= conf_threshold:
                    detections.append({
                        "x1": float(x1), "y1": float(y1),
                        "x2": float(x2), "y2": float(y2),
                        "conf": float(conf),
                        "class_id": int(cls),
                    })
        elif num_cols >= 5:
            # Format: [cx, cy, w, h, cls0_score, cls1_score, ...]
            # First 4 cols = box, rest = per-class scores
            for i in range(num_boxes):
                box = raw_output[i, :4]
                scores = raw_output[i, 4:]
                class_id = int(np.argmax(scores))
                conf = float(scores[class_id])
                if conf >= conf_threshold:
                    # Convert cx,cy,w,h -> x1,y1,x2,y2
                    cx, cy, w, h = box
                    detections.append({
                        "x1": float(cx - w/2), "y1": float(cy - h/2),
                        "x2": float(cx + w/2), "y2": float(cy + h/2),
                        "conf": conf,
                        "class_id": class_id,
                    })
    
    if not detections:
        logger.warning("No detections above threshold.")
        return []
    
    # --- Remove letterbox padding and rescale to original image coords ---
    for d in detections:
        d["x1"] = max(0.0, (d["x1"] - pad_x) / scale)
        d["y1"] = max(0.0, (d["y1"] - pad_y) / scale)
        d["x2"] = min(orig_w, (d["x2"] - pad_x) / scale)
        d["y2"] = min(orig_h, (d["y2"] - pad_y) / scale)
    
    # --- NMS ---
    detections = nms(detections, iou_threshold=iou_threshold)
    
    return detections


def nms(detections: list[dict], iou_threshold: float = 0.45) -> list[dict]:
    """Simple class-agnostic NMS."""
    if not detections:
        return []
    
    # Sort by confidence descending
    detections = sorted(detections, key=lambda d: d["conf"], reverse=True)
    keep = []
    
    while detections:
        best = detections.pop(0)
        keep.append(best)
        detections = [
            d for d in detections
            if compute_iou(best, d) < iou_threshold
        ]
    
    return keep


def compute_iou(a: dict, b: dict) -> float:
    """Compute IoU between two boxes."""
    ix1 = max(a["x1"], b["x1"])
    iy1 = max(a["y1"], b["y1"])
    ix2 = min(a["x2"], b["x2"])
    iy2 = min(a["y2"], b["y2"])
    
    inter_w = max(0, ix2 - ix1)
    inter_h = max(0, iy2 - iy1)
    inter_area = inter_w * inter_h
    
    area_a = max(0, a["x2"] - a["x1"]) * max(0, a["y2"] - a["y1"])
    area_b = max(0, b["x2"] - b["x1"]) * max(0, b["y2"] - b["y1"])
    union_area = area_a + area_b - inter_area
    
    return inter_area / union_area if union_area > 0 else 0.0


def map_class_to_type(class_id: int, num_classes: int) -> Optional[str]:
    """Map YOLO class ID to our canonical block type string."""
    if num_classes <= 5:
        return YOLO_CLASS_MAP_5.get(class_id)
    return YOLO_CLASS_MAP_EXTENDED.get(class_id)


class DocLayoutYOLO:
    """
    Wrapper around DocLayout-YOLO ONNX model.
    
    Usage:
        model = DocLayoutYOLO("models/doclayout_yolo.onnx")
        boxes = model.detect(pil_image)
    """

    def __init__(self, model_path: str):
        self.model_path = model_path
        self.session = load_onnx_model(model_path)
        
        # Inspect model I/O
        self.input_name = self.session.get_inputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape
        self.output_names = [o.name for o in self.session.get_outputs()]
        
        # Detect number of classes from output shape
        # Output typically: (1, 4+nc, num_anchors) or (1, num_anchors, 6)
        out_shape = self.session.get_outputs()[0].shape
        logger.info(f"Model input: {self.input_name} {self.input_shape}")
        logger.info(f"Model outputs: {[(o.name, o.shape) for o in self.session.get_outputs()]}")
        
        # Determine input size from model
        if isinstance(self.input_shape[2], int) and self.input_shape[2] > 0:
            self._input_size = self.input_shape[2]
        else:
            self._input_size = MODEL_INPUT_SIZE
        logger.info(f"Using input size: {self._input_size}")
        
        # Determine num_classes
        self._num_classes = self._detect_num_classes(out_shape)
        logger.info(f"Detected num_classes: {self._num_classes}")

    def _detect_num_classes(self, out_shape) -> int:
        """Heuristically detect number of classes from output shape."""
        # out_shape could be (1, 4+nc, num_anchors) or (1, num_det, 6)
        for dim in out_shape:
            if isinstance(dim, int) and dim not in (1, 6) and dim > 4:
                # Likely 4+nc
                nc = dim - 4
                if 5 <= nc <= 100:
                    return nc
        return 10  # DocLayout-YOLO default

    def detect(self, pil_img: Image.Image) -> list[dict]:
        """
        Run layout detection on a PIL image.
        Returns list of block dicts with keys:
          type, bbox [x1,y1,x2,y2], conf, low_confidence (bool)
        """
        t0 = time.time()
        
        # Preprocess
        tensor, scale, pad_x, pad_y, orig_w, orig_h = preprocess_image(
            pil_img, target_size=self._input_size
        )
        
        # Inference
        outputs = self.session.run(self.output_names, {self.input_name: tensor})
        raw = outputs[0]  # primary output
        
        # Postprocess
        raw_detections = postprocess_yolo(
            raw, scale, pad_x, pad_y, orig_w, orig_h,
            conf_threshold=YOLO_CONFIDENCE_THRESHOLD,
        )
        
        # Map to canonical types
        blocks = []
        for det in raw_detections:
            block_type = map_class_to_type(det["class_id"], self._num_classes)
            if block_type is None:
                continue   # skip abandoned or unknown
            
            blocks.append({
                "type": block_type,
                "bbox": [
                    round(det["x1"]), round(det["y1"]),
                    round(det["x2"]), round(det["y2"]),
                ],
                "conf": round(det["conf"], 4),
                "low_confidence": det["conf"] < FALLBACK_THRESHOLD,
            })
        
        elapsed = time.time() - t0
        logger.info(f"YOLO inference: {len(blocks)} blocks in {elapsed:.3f}s")
        return blocks


# ---------------------------------------------------------------------------
# Utility: sort blocks in reading order (top-to-bottom, left-to-right)
# ---------------------------------------------------------------------------
def sort_reading_order(blocks: list[dict], page_width: int) -> list[dict]:
    """
    Sort blocks in natural reading order.
    Handles two-column layouts: left column first, then right column.
    
    Heuristic: if blocks are arranged in two clusters of x-coords,
    we detect the column split and sort left column top-to-bottom,
    then right column top-to-bottom.
    """
    if not blocks:
        return blocks
    
    # Detect if page is two-column
    mid_x = page_width / 2
    left_blocks  = [b for b in blocks if b["bbox"][0] < mid_x * 0.8]
    right_blocks = [b for b in blocks if b["bbox"][0] >= mid_x * 0.8]
    
    # Check if there is genuine separation
    left_ratio = len(left_blocks) / len(blocks)
    is_two_column = 0.2 < left_ratio < 0.8
    
    if is_two_column:
        left_sorted  = sorted(left_blocks,  key=lambda b: b["bbox"][1])
        right_sorted = sorted(right_blocks, key=lambda b: b["bbox"][1])
        return left_sorted + right_sorted
    else:
        # Single column: sort by y then x
        return sorted(blocks, key=lambda b: (b["bbox"][1], b["bbox"][0]))
