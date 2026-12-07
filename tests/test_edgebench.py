import numpy as np
import torch

from edgebench import methods, metrics
from edgebench.train import balanced_bce


# 320 x 320, so the matching tolerance (0.75% of the diagonal) is about 3 pixels, as on BSDS.
def square_image(size=320):
    img = np.zeros((size, size, 3), np.uint8)
    img[80:240, 80:240] = 255
    return img


def square_boundary(size=320):
    gt = np.zeros((1, size, size), np.uint8)
    gt[0, 80, 80:240] = gt[0, 239, 80:240] = gt[0, 80:240, 80] = gt[0, 80:240, 239] = 1
    return gt


def test_perfect_prediction_scores_one():
    gt = square_boundary()
    assert metrics.ods([gt[0].astype(float)], [gt])["ods_f"] == 1.0


def test_empty_prediction_scores_zero():
    gt = square_boundary()
    assert metrics.ods([np.zeros(gt.shape[1:])], [gt])["ods_f"] == 0.0


def test_classical_methods_find_the_square():
    img, gt = square_image(), square_boundary()
    for fn in (methods.canny, methods.sobel):
        edges = fn(img)
        assert edges.shape == img.shape[:2] and 0 <= edges.min() and edges.max() <= 1
        assert metrics.ods([edges], [gt])["ods_f"] > 0.8


def test_unet_handles_any_image_size():
    model = methods.UNet(c=8).eval()
    for h, w in [(321, 481), (100, 37), (16, 16)]:
        with torch.no_grad():
            assert model(torch.rand(1, 3, h, w)).shape == (1, 1, h, w)


def test_loss_ignores_uncertain_pixels():
    logits = torch.randn(1, 1, 8, 8)
    label = torch.zeros(1, 1, 8, 8)
    label[..., :4] = 1
    flipped = label.clone()
    flipped[..., 0, 0] = 2  # mark one pixel "annotators disagree"
    changed = logits.clone()
    changed[..., 0, 0] += 100  # a wild prediction there must not matter
    assert torch.isclose(balanced_bce(logits, flipped), balanced_bce(changed, flipped), rtol=0.05)
