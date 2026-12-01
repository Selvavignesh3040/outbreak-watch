import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def pick_threshold(y_true, scores, min_recall):
    """Highest threshold that still catches at least `min_recall` of the true surges."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    positives = y_true.sum()
    if positives == 0:
        return 0.5
    best = float(scores.min())
    for t in np.unique(scores)[::-1]:
        recall = ((scores >= t) & (y_true == 1)).sum() / positives
        if recall >= min_recall:
            best = float(t)
            break
    return best


def summarise(y_true, scores, threshold):
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    flagged = scores >= threshold
    tp = int((flagged & (y_true == 1)).sum())
    fp = int((flagged & (y_true == 0)).sum())
    fn = int((~flagged & (y_true == 1)).sum())
    tn = int((~flagged & (y_true == 0)).sum())
    both_classes = len(np.unique(y_true)) == 2
    return {
        "n": int(len(y_true)),
        "surge_rate": round(float(y_true.mean()), 3),
        "auroc": round(float(roc_auc_score(y_true, scores)), 3) if both_classes else None,
        "average_precision": round(float(average_precision_score(y_true, scores)), 3) if both_classes else None,
        "recall": round(tp / (tp + fn), 3) if tp + fn else None,
        "specificity": round(tn / (tn + fp), 3) if tn + fp else None,
        "precision": round(tp / (tp + fp), 3) if tp + fp else None,
    }


def calibration_table(y_true, probs, bins=10):
    y_true = np.asarray(y_true)
    probs = np.asarray(probs)
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        mask = (probs >= lo) & ((probs < hi) if hi < 1 else (probs <= hi))
        if mask.sum():
            rows.append(
                {
                    "range": f"{lo:.1f}-{hi:.1f}",
                    "n": int(mask.sum()),
                    "predicted": round(float(probs[mask].mean()), 3),
                    "observed": round(float(y_true[mask].mean()), 3),
                }
            )
    return rows


def brier(y_true, probs):
    return round(float(brier_score_loss(y_true, probs)), 4)
