"""Turn SAM3 text-prompt instances into a semantic map and score it like MMSegmentation."""
import numpy as np
import torch

CLASSES = ("background", "elevator", "elevator_button", "door_button", "crosswalk",
           "pedestrian_signal", "aps_button", "bus_stop", "bus_stop_sign", "handrail",
           "escalator", "turnstile")
CONFIDENCE_THRESHOLD = 0.5
MASK_THRESHOLD = 0.5
IGNORE_INDEX = 255


def merge_class_instances(semantic, best_score, probabilities, scores, class_id,
                          confidence_threshold=CONFIDENCE_THRESHOLD):
    """Paint the instances of one class into `semantic` (in place).

    A pixel takes `class_id` if an instance with confidence > 0.5 has mask probability
    > 0.5 there and confidence x probability beats the best score so far. Ties keep the
    earlier (lower) class id; pixels no instance claims stay background (0).
    """
    assert 1 <= class_id < len(CLASSES)
    if probabilities.ndim == 4:
        assert probabilities.shape[1] == 1
        probabilities = probabilities[:, 0]
    scores = scores.reshape(-1)
    assert probabilities.ndim == 3 and probabilities.shape[0] == scores.numel()
    assert tuple(probabilities.shape[1:]) == tuple(semantic.shape) == tuple(best_score.shape)
    assert torch.isfinite(probabilities).all() and torch.isfinite(scores).all()
    for probability, confidence in zip(probabilities, scores):
        weighted = probability.float() * confidence.float()
        update = ((confidence > confidence_threshold) & (probability > MASK_THRESHOLD)
                  & (weighted > best_score))
        semantic[update] = class_id
        best_score[update] = weighted[update]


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
