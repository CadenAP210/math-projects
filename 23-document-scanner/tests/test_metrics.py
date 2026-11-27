import cv2
import numpy as np

from scanner import metrics as M

RNG = np.random.default_rng(2)


def _convex(n=6):
    a = np.sort(RNG.uniform(0, 2 * np.pi, n))
    r = RNG.uniform(40, 60)
    return np.c_[100 + r * np.cos(a), 100 + r * np.sin(a)] + RNG.uniform(-20, 20, 2)


def test_intersection_matches_opencv():
    for _ in range(50):
        p, q = _convex(), _convex(5)
        area, _ = cv2.intersectConvexConvex(p.astype(np.float32), q.astype(np.float32))
        inter = M.clip_convex(p, q)
        ours = M.polygon_area(inter) if len(inter) >= 3 else 0.0
        assert abs(ours - area) < 1e-3 * max(area, 1)


def test_iou_extremes():
    sq = np.array([[0, 0], [2, 0], [2, 2], [0, 2]], float)
    assert M.iou(sq, sq) == 1.0
    assert M.iou(sq, sq + 5) == 0.0
    assert abs(M.iou(sq, sq + [1, 0]) - 1 / 3) < 1e-12


def test_smartdoc_score_is_one_for_perfect_and_drops_with_error():
    truth = np.array([[700, 220], [1130, 225], [1215, 800], [705, 820]], float)
    assert abs(M.smartdoc_jaccard(truth, truth, (2100, 2970)) - 1.0) < 1e-12
    off = truth + [[5, 0], [0, 0], [0, 0], [0, 0]]
    assert 0.98 < M.smartdoc_jaccard(off, truth, (2100, 2970)) < 1.0
