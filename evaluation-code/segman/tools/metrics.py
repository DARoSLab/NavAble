"""MMSegmentation-style metrics from per-class pixel counts (shared by the NavAble test scripts)."""
import numpy as np

CLASSES = ("background", "elevator", "elevator_button", "door_button", "crosswalk",
           "pedestrian_signal", "aps_button", "bus_stop", "bus_stop_sign", "handrail",
           "escalator", "turnstile")
IGNORE_INDEX = 255


def sufficient_statistics(prediction, target):
    """Per-class intersection, union, predicted and labelled pixel counts (ignore label 255)."""
    prediction, target = np.asarray(prediction), np.asarray(target)
    assert prediction.shape == target.shape and target.ndim == 2
    valid = target != IGNORE_INDEX
    p, g = prediction[valid].astype(np.int64), target[valid].astype(np.int64)
    assert ((0 <= p) & (p < len(CLASSES))).all() and ((0 <= g) & (g < len(CLASSES))).all()
    intersection = np.bincount(g[g == p], minlength=len(CLASSES))
    predicted = np.bincount(p, minlength=len(CLASSES))
    labelled = np.bincount(g, minlength=len(CLASSES))
    return np.stack((intersection, predicted + labelled - intersection, predicted, labelled))


def summarize_counts(counts):
    """MMSeg-style metrics in percent; means skip NaN classes, fg_* means also skip background."""
    counts = np.asarray(counts, dtype=np.float64)
    assert counts.shape == (4, len(CLASSES))
    intersection, union, predicted, labelled = counts
    with np.errstate(divide="ignore", invalid="ignore"):
        precision, recall = intersection / predicted, intersection / labelled
        values = dict(IoU=intersection / union, Acc=recall,
                      Fscore=2 * precision * recall / (precision + recall),
                      Precision=precision, Recall=recall)
        aacc = intersection.sum() / labelled.sum()

    def percentage(value):
        return round(float(value) * 100, 2) if np.isfinite(value) else None

    def finite_mean(array):
        finite = array[np.isfinite(array)]
        return percentage(finite.mean()) if finite.size else None

    summary = {"aAcc": percentage(aacc)}
    rows = [{"Class": name} for name in CLASSES]
    for key, array in values.items():
        summary["m" + key] = finite_mean(array)
        summary["fg_m" + key] = finite_mean(array[1:])
        for index, value in enumerate(array):
            rows[index][key] = percentage(value)
    return {"summary": summary, "per_class": rows, "raw_counts": counts.astype(np.int64).tolist()}
