"""
BRK (Breaker) detector — tailored to your schematic symbol

Symbol features (as in your image):
  • Vertical conductor with two small open circles (contacts)
  • Curved arc bridging between them

Conventions (compatible with main.py):
  1) load_detector() -> detector instance
  2) DETECTOR_CTOR callable
  3) Class named BRKDetector(template_gray=...) with .detect() and .draw_detections()

Recommended placement for the template image:
  assets/BRK_image.png   # grayscale or color; we convert to gray

Usage examples:
  # via runner
  python main.py --image assets/sample_schematic.png --out outputs

  # standalone
  python detectors/brk.py --image assets/sample_schematic.png --out outputs/brk_vis.png \
                          --template assets/BRK_image.png
"""
from dataclasses import dataclass, asdict
from typing import List, Tuple, Optional, Dict, Any
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


# -------------------------------
# Symbol data model
# -------------------------------
@dataclass
class Symbol:
    kind: str
    bbox: Tuple[int, int, int, int]  # x, y, w, h
    score: float
    angle: float = 0.0
    meta: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# -------------------------------
# Template utilities
# -------------------------------

def _to_gray(img: np.ndarray) -> np.ndarray:
    if img is None:
        raise ValueError("Template image is None")
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def load_brk_template(template_path: str = "assets/BRK_image.png") -> np.ndarray:
    """Load the breaker template (grayscale). Performs light normalization.
    If the path doesn't exist, raises a clear error.
    """
    if cv2 is None:
        raise RuntimeError("OpenCV not installed. pip install opencv-python")

    p = Path(template_path)
    if not p.exists():
        raise FileNotFoundError(
            f"BRK template not found at {template_path}. Place your image there or pass --template.")

    img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    gray = _to_gray(img)

    # Normalize contrast and thin strokes a bit to improve matching robustness
    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    gray = 255 - gray if gray.mean() > 127 else gray  # ensure dark strokes on light bg
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    gray = cv2.Canny(gray, 60, 140)  # edge emphasize; works well for thin schematic lines
    return gray


# Expose a default template for loader heuristics (loaded lazily in factory)
TEMPLATE_PATH = "assets/BRK_image.png"


# -------------------------------
# Detector implementation
# -------------------------------
class BRKDetector:
    def __init__(self,
                 template_gray: np.ndarray,
                 scales=(0.7, 0.8, 0.9, 1.0, 1.1, 1.25),
                 angles=(-12, -6, 0, 6, 12),
                 match_threshold: float = 0.74):
        if cv2 is None:
            raise RuntimeError("OpenCV not installed. pip install opencv-python")
        self.template_gray = template_gray
        self.scales = list(scales)
        self.angles = list(angles)
        self.match_threshold = match_threshold

    @staticmethod
    def _rotate(img: np.ndarray, angle: float) -> np.ndarray:
        (h, w) = img.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        cos = abs(M[0, 0]); sin = abs(M[0, 1])
        nW = int((h * sin) + (w * cos))
        nH = int((h * cos) + (w * sin))
        M[0, 2] += (nW / 2) - center[0]
        M[1, 2] += (nH / 2) - center[1]
        return cv2.warpAffine(img, M, (nW, nH))

    def detect(self, image_bgr: np.ndarray, max_hits: int = 32) -> List[Symbol]:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        # Edge-enhance schematic to align with edge-based template
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        gray_edges = cv2.Canny(gray, 60, 140)

        detections: List[Symbol] = []
        for scale in self.scales:
            tmpl = cv2.resize(self.template_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            for angle in self.angles:
                tmpl_rot = self._rotate(tmpl, angle) if angle != 0 else tmpl
                res = cv2.matchTemplate(gray_edges, tmpl_rot, cv2.TM_CCOEFF_NORMED)
                ys, xs = np.where(res >= self.match_threshold)
                for (x, y) in zip(xs, ys):
                    h, w = tmpl_rot.shape[:2]
                    detections.append(Symbol(
                        kind="BRK",
                        bbox=(int(x), int(y), int(w), int(h)),
                        score=float(res[y, x]),
                        angle=float(angle),
                        meta={"scale": scale}
                    ))

        detections = self._nms(detections, iou_thresh=0.3)
        detections = sorted(detections, key=lambda d: d.score, reverse=True)[:max_hits]
        return detections

    @staticmethod
    def _iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        x1 = max(ax, bx); y1 = max(ay, by)
        x2 = min(ax + aw, bx + bw); y2 = min(ay + ah, by + bh)
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        union = aw * ah + bw * bh - inter
        return inter / union if union > 0 else 0.0

    def _nms(self, dets: List[Symbol], iou_thresh: float = 0.3) -> List[Symbol]:
        dets = sorted(dets, key=lambda d: d.score, reverse=True)
        kept: List[Symbol] = []
        for d in dets:
            if all(self._iou(d.bbox, k.bbox) < iou_thresh for k in kept):
                kept.append(d)
        return kept

    @staticmethod
    def draw_detections(image_bgr: np.ndarray, detections: List[Symbol]) -> np.ndarray:
        vis = image_bgr.copy()
        for d in detections:
            x, y, w, h = d.bbox
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(vis, f"{d.kind} {d.score:.2f}", (x, max(0, y - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
        return vis


# -------------- Factories for main.py conventions --------------

def load_detector(template_path: str = TEMPLATE_PATH) -> BRKDetector:
    gray = load_brk_template(template_path)
    return BRKDetector(template_gray=gray)

DETECTOR_CTOR = lambda: load_detector(TEMPLATE_PATH)


# -------------- Standalone CLI --------------
if __name__ == "__main__":
    import argparse, sys
    if cv2 is None:
        print("OpenCV not installed. `pip install opencv-python`", file=sys.stderr)
        sys.exit(1)

    parser = argparse.ArgumentParser(description="Quick test for BRK detector")
    parser.add_argument("--image", required=True, help="Path to input schematic image")
    parser.add_argument("--out", default="outputs/brk_vis.png", help="Output visualization path")
    parser.add_argument("--template", default=TEMPLATE_PATH, help="Path to BRK template image (PNG)")
    args = parser.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        print(f"ERROR: Could not read image: {args.image}")
        sys.exit(1)

    det = load_detector(args.template)
    hits = det.detect(img)
    vis = det.draw_detections(img, hits)
    ok = cv2.imwrite(args.out, vis)
    print(f"Wrote: {args.out} (ok={ok}) | hits={len(hits)} | template={args.template}")
