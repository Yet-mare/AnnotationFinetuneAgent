"""Geometry helpers for bounding boxes in ``[x, y, w, h]`` (top-left) format."""
from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

BBox = Sequence[float]  # [x, y, w, h]


def area(box: BBox) -> float:
    return max(0.0, box[2]) * max(0.0, box[3])


def to_xyxy(box: BBox) -> Tuple[float, float, float, float]:
    x, y, w, h = box
    return x, y, x + w, y + h


def intersection_area(a: BBox, b: BBox) -> float:
    ax1, ay1, ax2, ay2 = to_xyxy(a)
    bx1, by1, bx2, by2 = to_xyxy(b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    return iw * ih


def iou(a: BBox, b: BBox) -> float:
    inter = intersection_area(a, b)
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def overlap_ratio(a: BBox, b: BBox) -> float:
    """Intersection area divided by the *smaller* box area.

    This is the metric used by the Stage-2 acceptance test: two boxes may touch,
    but their overlap must not exceed ``overlap_threshold`` of the smaller box.
    """
    inter = intersection_area(a, b)
    smaller = min(area(a), area(b))
    return inter / smaller if smaller > 0 else 0.0


def contains(outer: BBox, inner: BBox, tol: float = 0.92) -> bool:
    """True if ``inner`` is (almost) fully inside ``outer``."""
    inter = intersection_area(outer, inner)
    inner_area = area(inner)
    return inner_area > 0 and (inter / inner_area) >= tol


def max_pairwise_overlap(boxes: Sequence[BBox]) -> float:
    worst = 0.0
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            worst = max(worst, overlap_ratio(boxes[i], boxes[j]))
    return worst


def union_coverage(boxes: Sequence[BBox], grid: int = 200,
                   page_w: float | None = None, page_h: float | None = None) -> float:
    """Approximate union area of ``boxes`` via a raster grid.

    A grid approximation is used because exact polygon union is unnecessary for a
    relative comparison between candidate combinations. Returns the union area in
    pixel^2 (approximate).
    """
    if not boxes:
        return 0.0
    xs2 = [to_xyxy(b) for b in boxes]
    minx = min(v[0] for v in xs2)
    miny = min(v[1] for v in xs2)
    maxx = max(v[2] for v in xs2)
    maxy = max(v[3] for v in xs2)
    if page_w is not None:
        minx, maxx = 0.0, page_w
    if page_h is not None:
        miny, maxy = 0.0, page_h
    span_x = max(1e-6, maxx - minx)
    span_y = max(1e-6, maxy - miny)
    cell_w = span_x / grid
    cell_h = span_y / grid
    covered = 0
    for gi in range(grid):
        cx = minx + (gi + 0.5) * cell_w
        for gj in range(grid):
            cy = miny + (gj + 0.5) * cell_h
            for (x1, y1, x2, y2) in xs2:
                if x1 <= cx <= x2 and y1 <= cy <= y2:
                    covered += 1
                    break
    return covered * cell_w * cell_h


def selection_cost(boxes: Sequence[BBox], overlap_weight: float,
                   coverage_weight: float, page_area: float) -> float:
    """Lower is better. Penalise overlap, reward coverage (normalised by page)."""
    if not boxes:
        return float("inf")
    total_overlap = 0.0
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            total_overlap += overlap_ratio(boxes[i], boxes[j])
    coverage = union_coverage(boxes)
    norm_cov = coverage / page_area if page_area > 0 else 0.0
    return overlap_weight * total_overlap - coverage_weight * norm_cov


def cluster_by_iou(boxes: Sequence[BBox], iou_thr: float) -> List[List[int]]:
    """Union-find clustering of box indices whose pairwise IoU >= ``iou_thr``."""
    n = len(boxes)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    for i in range(n):
        for j in range(i + 1, n):
            if iou(boxes[i], boxes[j]) >= iou_thr:
                union(i, j)

    clusters: dict[int, List[int]] = {}
    for i in range(n):
        clusters.setdefault(find(i), []).append(i)
    return list(clusters.values())


def bbox_key(box: BBox) -> str:
    """Deterministic string key for a box, used as a JSON dict key."""
    return "[{},{},{},{}]".format(int(round(box[0])), int(round(box[1])),
                                  int(round(box[2])), int(round(box[3])))


def parse_bbox_key(key: str) -> List[int]:
    inner = key.strip().lstrip("[").rstrip("]")
    return [int(round(float(v))) for v in inner.split(",")]
