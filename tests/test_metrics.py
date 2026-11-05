"""Scientific metric regressions: background false positives, ignore pixels, denominators."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from navable.common import confusion_matrix, summarize


def test_background_false_positives_and_ignored_pixels():
    gt = np.array([[11, 11, 0, 255]], dtype=np.uint8)
    pred = np.array([[11, 0, 11, 11]], dtype=np.uint8)
    counts = confusion_matrix(pred, gt)
    assert counts.sum() == 3
    result = summarize(counts, [11])
    door = result['per_class'][11]
    assert (door['tp'], door['fp'], door['fn']) == (1, 1, 1)
    assert np.isclose(door['iou'], 100/3)
    assert result['foreground']['precision'] == 50
    assert result['foreground']['recall'] == 50


def test_absent_class_does_not_change_fixed_benchmark_denominator():
    gt = np.array([[1, 2, 0]], dtype=np.uint8)
    pred = np.array([[1, 2, 11]], dtype=np.uint8)
    result = summarize(confusion_matrix(pred, gt), [1, 2])
    assert result['foreground']['iou'] == 100
    assert result['per_class'][11]['iou'] == 0
    assert result['per_class'][11]['recall'] is None


def test_no_predictions_contribute_zero_precision():
    gt = np.array([[1, 2]], dtype=np.uint8)
    pred = np.array([[1, 0]], dtype=np.uint8)
    result = summarize(confusion_matrix(pred, gt), [1, 2])
    assert result['foreground']['precision'] == 50
    assert result['foreground']['recall'] == 50
    assert result['foreground']['iou'] == 50


def test_pool_pixels_before_dividing():
    a = confusion_matrix(np.array([[11]]), np.array([[11]]))
    b = confusion_matrix(np.zeros((1, 9), dtype=np.uint8), np.full((1, 9), 11))
    assert summarize(a+b, [11])['foreground']['iou'] == 10


def test_invalid_label_rejected():
    import pytest
    with pytest.raises(ValueError):
        confusion_matrix(np.array([[12]]), np.array([[0]]))
    with pytest.raises(ValueError):
        confusion_matrix(np.array([[0]]), np.array([[12]]))


def test_sam3_custom_confidence_matches_requested_threshold():
    import pytest
    torch = pytest.importorskip('torch')
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'evaluation-code/sam3'))
    from navable_sam3.semantic import merge_class_instances
    semantic = torch.zeros((1, 1), dtype=torch.uint8)
    best = torch.zeros((1, 1))
    probabilities, scores = torch.tensor([[[0.9]]]), torch.tensor([0.4])
    merge_class_instances(semantic, best, probabilities, scores, 11)
    assert semantic.item() == 0
    merge_class_instances(semantic, best, probabilities, scores, 11, confidence_threshold=0.25)
    assert semantic.item() == 11
