"""Load BSDS500 images and their human-drawn boundaries, and make training crops."""
import glob
import os
import subprocess

import numpy as np
import scipy.io
import cv2
import torch

BSDS_REPO = "https://github.com/BIDS/BSDS500"


def download(root: str = "data") -> str:
    """Clone BSDS500 (about 70 MB) once and return the folder holding images/ and groundTruth/."""
    target = os.path.join(root, "BSDS500")
    if not os.path.exists(target):
        os.makedirs(root, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", "-q", BSDS_REPO, target], check=True)
    return os.path.join(target, "BSDS500", "data")


def load_split(data_dir: str, split: str, limit: int | None = None):
    """Return (images, boundaries). Each image has 5-7 boundary maps from different people.

    Portrait images are rotated to landscape so every image is 321 x 481.
    """
    paths = sorted(glob.glob(f"{data_dir}/images/{split}/*.jpg"))[:limit]
    images, gts = [], []
    for p in paths:
        name = os.path.splitext(os.path.basename(p))[0]
        img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        mat = scipy.io.loadmat(f"{data_dir}/groundTruth/{split}/{name}.mat")["groundTruth"][0]
        bounds = np.stack([m["Boundaries"][0, 0] for m in mat]).astype(np.uint8)
        if img.shape[0] > img.shape[1]:
            img, bounds = np.rot90(img).copy(), np.rot90(bounds, axes=(1, 2)).copy()
        images.append(img)
        gts.append(bounds)
    return images, gts


class EdgeCrops(torch.utils.data.Dataset):
    """Random crops with flips for training.

    A pixel is an edge if at least 30% of annotators drew it. Pixels that fewer people drew
    are marked 2 ("ignore"), since people disagree about them.
    """

    def __init__(self, images, gts, crop: int = 320, crops_per_image: int = 4):
        self.images, self.gts, self.crop, self.per = images, gts, crop, crops_per_image

    def __len__(self):
        return len(self.images) * self.per

    def __getitem__(self, i):
        img, gt = self.images[i % len(self.images)], self.gts[i % len(self.images)]
        h, w = img.shape[:2]
        y, x = np.random.randint(0, h - self.crop + 1), np.random.randint(0, w - self.crop + 1)
        img = img[y:y + self.crop, x:x + self.crop].astype(np.float32) / 255
        consensus = gt[:, y:y + self.crop, x:x + self.crop].mean(0)
        label = np.where(consensus >= 0.3, 1.0, np.where(consensus > 0, 2.0, 0.0))
        if np.random.rand() < 0.5:
            img, label = img[:, ::-1], label[:, ::-1]
        return (torch.from_numpy(img.transpose(2, 0, 1).copy()),
                torch.from_numpy(label[None].copy()).float())
