"""Offline post-processing, ROC-AUC, and discrete EER evaluation metrics."""

from typing import List, Tuple
import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn import metrics


def smooth_and_normalize(raw_anomaly_scores: np.ndarray, sigma: float = 15.0) -> np.ndarray:
    """Convert raw anomaly scores e_t to offline regularity scores S_t in [0, 1]."""
    reg = -np.asarray(raw_anomaly_scores, dtype=np.float64)
    if sigma > 0:
        reg = gaussian_filter1d(reg, sigma=sigma)
    return (reg - reg.min()) / (reg.max() - reg.min() + 1e-8)


def compute_auroc_and_eer(
    per_video_regularity: List[np.ndarray],
    per_video_labels: List[np.ndarray],
) -> Tuple[float, float]:
    """Compute scene-level frame AUROC (%) and discrete EER (%).

    Normal frames (label == 0) are treated as positive with regularity score S_t.
    EER reports FPR at the first discrete ROC point minimizing |FPR - FNR|, without interpolation.
    """
    scores = np.concatenate(per_video_regularity, axis=0)
    labels = np.concatenate(per_video_labels, axis=0)
    fpr, tpr, _ = metrics.roc_curve(labels, scores, pos_label=0)
    auroc = metrics.auc(fpr, tpr) * 100.0
    eer = fpr[int(np.nanargmin(np.abs((1.0 - tpr) - fpr)))] * 100.0
    return float(auroc), float(eer)
