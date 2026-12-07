"""ODS F-score, the standard BSDS500 accuracy measure.

Each edge map is thinned to 1-pixel lines and swept over thresholds. A predicted edge
pixel is correct if a human-drawn edge lies within 0.75% of the image diagonal (about
4 pixels). Precision is checked against all annotators together; recall is averaged over
annotators. ODS ("optimal dataset scale") picks one threshold for the whole dataset.

This follows the official benchmark's rules with a simpler matching step (distance to the
nearest edge instead of one-to-one pixel matching), so scores come out close to, but a
little above, official BSDS figures. All three methods are scored the same way.
"""
import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.morphology import thin

THRESHOLDS = np.linspace(0.02, 0.98, 25)
TOLERANCE = 0.0075


def match_counts(edge_map: np.ndarray, gts: np.ndarray) -> np.ndarray:
    """Per-threshold counts for one image: [correct predicted, predicted, recalled, human edge pixels]."""
    tol = TOLERANCE * np.hypot(*edge_map.shape)
    dist_to_gt = distance_transform_edt(~gts.max(0).astype(bool))
    gt_pixels = sum(int((g > 0).sum()) for g in gts)
    rows = []
    for t in THRESHOLDS:
        pred = thin(edge_map >= t)
        n_pred = int(pred.sum())
        correct = int((pred & (dist_to_gt <= tol)).sum())
        dist_to_pred = distance_transform_edt(~pred) if n_pred else np.full(pred.shape, np.inf)
        recalled = sum(int(((g > 0) & (dist_to_pred <= tol)).sum()) for g in gts)
        rows.append((correct, n_pred, recalled, gt_pixels))
    return np.array(rows, dtype=np.float64)


def ods(edge_maps, gts_list) -> dict:
    counts = sum(match_counts(e, g) for e, g in zip(edge_maps, gts_list))
    precision = counts[:, 0] / np.maximum(counts[:, 1], 1)
    recall = counts[:, 2] / np.maximum(counts[:, 3], 1)
    f = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    i = int(f.argmax())
    return {"ods_f": round(float(f[i]), 3), "precision": round(float(precision[i]), 3),
            "recall": round(float(recall[i]), 3), "threshold": round(float(THRESHOLDS[i]), 2)}
