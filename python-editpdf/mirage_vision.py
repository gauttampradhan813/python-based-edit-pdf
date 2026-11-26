import inspect
import os
from pathlib import Path
from typing import Any
from PIL import Image
import cactus


DEFAULT_MODELS_DIR = Path(__file__).resolve().parent / "models"


class MirageVisionAnalyzer:
    """Runs Cactus Mirage on CPU from local weights without requiring online Hub calls."""

    def __init__(self, models_dir: str | Path = DEFAULT_MODELS_DIR) -> None:
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        local_weight = self._find_local_weight_file()
        self._configure_local_environment(local_weight)
        try:
            self.model = cactus.Mirage()
        except RuntimeError:
            # Local weights may be incompatible (wrong hash/version).
            # Fall back to letting Cactus download the correct weights.
            if local_weight is not None:
                os.environ.pop("CACTUS_MIRAGE_WEIGHTS", None)
                os.environ.pop("HF_HUB_OFFLINE", None)
                os.environ.pop("TRANSFORMERS_OFFLINE", None)
            self.model = cactus.Mirage()

    def _find_local_weight_file(self) -> Path | None:
        """Find a local weight file (.cact or .onnx) in models/ or current working directory."""
        search_dirs = [
            self.models_dir,
            Path.cwd() / "models",
            Path.cwd(),
        ]
        for folder in search_dirs:
            if not folder.exists():
                continue
            for pattern in ("*.cact", "*.onnx"):
                weight_files = sorted(folder.glob(pattern))
                if weight_files:
                    return weight_files[0].resolve()
        return None

    def _configure_local_environment(self, local_weight: Path | None) -> None:
        """Point Mirage to local weights and enable offline mode when local weights exist."""
        if local_weight is not None:
            os.environ["CACTUS_MIRAGE_WEIGHTS"] = str(local_weight)
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        elif os.environ.get("CACTUS_MIRAGE_WEIGHTS"):
            os.environ.setdefault("HF_HUB_OFFLINE", "1")

    def _invoke_mirage(self, image_path: Path) -> Any:
        """Call Mirage using .describe() if available, or fall back to callable/detect/predict."""
        img_str = str(image_path)

        if hasattr(self.model, "describe") and callable(self.model.describe):
            sig = inspect.signature(self.model.describe)
            kwargs: dict[str, Any] = {}
            if "sections" in sig.parameters:
                kwargs["sections"] = ["objects", "text"]
            if "fields" in sig.parameters:
                kwargs["fields"] = ["bbox", "score"]
            return self.model.describe(img_str, **kwargs) if kwargs else self.model.describe(img_str)

        for method_name in ("detect", "predict", "run", "analyze"):
            fn = getattr(self.model, method_name, None)
            if callable(fn):
                return fn(img_str)

        if callable(self.model):
            return self.model(img_str)

        raise AttributeError(
            f"Unsupported cactus.Mirage interface: {dir(self.model)}"
        )

    @staticmethod
    def _scale_bbox_to_px(
        bbox: Any, width: int, height: int
    ) -> list[int] | None:
        """Convert Mirage normalized [0..1000] or [0..1] or pixel bbox to [x1, y1, x2, y2]."""
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            return None
        try:
            a, b, c, d = [float(v) for v in bbox]
        except (TypeError, ValueError):
            return None

        max_val = max(abs(a), abs(b), abs(c), abs(d))
        if max_val <= 1.0:
            x1 = int(round(a * width))
            y1 = int(round(b * height))
            x2 = int(round(c * width))
            y2 = int(round(d * height))
        elif max_val <= 1000.0:
            x1 = int(round((a / 1000.0) * width))
            y1 = int(round((b / 1000.0) * height))
            x2 = int(round((c / 1000.0) * width))
            y2 = int(round((d / 1000.0) * height))
        else:
            x1, y1, x2, y2 = int(round(a)), int(round(b)), int(round(c)), int(round(d))

        x1 = max(0, min(width, x1))
        y1 = max(0, min(height, y1))
        x2 = max(0, min(width, x2))
        y2 = max(0, min(height, y2))

        if x2 <= x1 or y2 <= y1:
            return None
        return [x1, y1, x2, y2]

    @staticmethod
    def _infer_block_type(label: str) -> str:
        """Map Mirage object/region labels to document block types."""
        normalized = (label or "").strip().lower()
        if "title" in normalized:
            return "title"
        if any(k in normalized for k in ("heading", "header", "section")):
            return "heading"
        if any(k in normalized for k in ("footer", "page number")):
            return "footer"
        if any(k in normalized for k in ("table", "grid", "spreadsheet")):
            return "table"
        if any(k in normalized for k in ("image", "photo", "figure", "chart", "logo", "diagram")):
            return "image"
        return "paragraph"

    def analyze_page_image(self, image_path: str | Path) -> dict[str, Any]:
        """Run Mirage on a single page image and return normalized blocks + raw response."""
        img_path = Path(image_path)
        if not img_path.exists():
            raise FileNotFoundError(f"Page image not found: {img_path}")

        with Image.open(img_path) as im:
            width, height = im.size

        raw_result = self._invoke_mirage(img_path)
        blocks: list[dict[str, Any]] = []

        if isinstance(raw_result, dict):
            for obj in raw_result.get("objects") or []:
                if not isinstance(obj, dict):
                    continue
                bbox = self._scale_bbox_to_px(obj.get("bbox"), width, height)
                if not bbox:
                    continue
                label = str(obj.get("name") or obj.get("label") or "paragraph")
                text_val = str(obj.get("string") or obj.get("text") or obj.get("value") or "").strip()
                blocks.append(
                    {
                        "type": self._infer_block_type(label),
                        "raw_label": label,
                        "bbox": bbox,
                        "text": text_val,
                        "score": obj.get("score"),
                    }
                )

            for item in raw_result.get("text") or []:
                if not isinstance(item, dict):
                    continue
                bbox = self._scale_bbox_to_px(item.get("bbox"), width, height)
                text_val = str(item.get("string") or item.get("text") or item.get("value") or "").strip()
                if not bbox and not text_val:
                    continue
                blocks.append(
                    {
                        "type": "text_line",
                        "raw_label": "text",
                        "bbox": bbox,
                        "text": text_val,
                        "score": item.get("score"),
                    }
                )

        return {
            "image_path": str(img_path),
            "image_size": {"width": width, "height": height},
            "block_count": len(blocks),
            "blocks": blocks,
            "raw": raw_result,
        }