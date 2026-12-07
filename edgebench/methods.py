"""The three edge detectors. Each takes an RGB uint8 image and returns an edge-strength map in [0, 1]."""
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def canny(img: np.ndarray) -> np.ndarray:
    """Canny averaged over a range of thresholds, so it can be compared at every threshold.

    Plain Canny gives a yes/no answer for one threshold pair; averaging 19 pairs turns
    that into a strength map like the other two methods produce.
    """
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (5, 5), 1.4)
    return np.mean([cv2.Canny(gray, lo, 2 * lo) > 0 for lo in range(10, 200, 10)], axis=0)


def canny_single(img: np.ndarray, low: int = 50, high: int = 100) -> np.ndarray:
    """Ordinary one-pass Canny, used for speed timing and the API."""
    return (cv2.Canny(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), low, high) > 0).astype(np.float32)


def sobel(img: np.ndarray) -> np.ndarray:
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (5, 5), 1.4).astype(np.float32)
    mag = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    return mag / (mag.max() + 1e-6)


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    """A standard 4-level U-Net (about 7.8M parameters).

    The encoder shrinks the image to see context; the decoder grows it back, and skip
    connections carry the fine detail that thin edges need. Works on any image size.
    """

    def __init__(self, c: int = 32):
        super().__init__()
        self.downs = nn.ModuleList([_block(3, c), _block(c, 2 * c), _block(2 * c, 4 * c), _block(4 * c, 8 * c)])
        self.mid = _block(8 * c, 16 * c)
        self.ups = nn.ModuleList([nn.ConvTranspose2d(16 * c >> i, 8 * c >> i, 2, stride=2) for i in range(4)])
        self.dec = nn.ModuleList([_block(16 * c >> i, 8 * c >> i) for i in range(4)])
        self.out = nn.Conv2d(c, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        x = F.pad(x, (0, (-w) % 16, 0, (-h) % 16), mode="reflect")
        skips = []
        for down in self.downs:
            x = down(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.mid(x)
        for up, dec, skip in zip(self.ups, self.dec, reversed(skips)):
            x = dec(torch.cat([up(x), skip], 1))
        return self.out(x)[..., :h, :w]


def to_tensor(img: np.ndarray, device: str = "cpu") -> torch.Tensor:
    return torch.from_numpy(img.transpose(2, 0, 1).astype(np.float32) / 255)[None].to(device)


@torch.no_grad()
def unet(img: np.ndarray, model: UNet, device: str = "cpu") -> np.ndarray:
    model.eval()
    return torch.sigmoid(model(to_tensor(img, device)))[0, 0].float().cpu().numpy()


def load_unet(path: str, device: str = "cpu") -> UNet:
    model = UNet().to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.eval()
