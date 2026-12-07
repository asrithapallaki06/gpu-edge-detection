"""Speed benchmarks: CPU vs. GPU, batch size, FP32 vs. FP16, and TensorRT.

Every timing warms up first. GPU timings call torch.cuda.synchronize() so they measure
finished work, not just launched work. Image size is the BSDS size, 321 x 481.
"""
import statistics
import subprocess
import threading
import time

import numpy as np
import torch

from edgebench import methods

H, W = 321, 481


def time_ms(fn, runs: int = 100, warmup: int = 10, cuda: bool = False) -> dict:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        if cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if cuda:
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    ordered = sorted(times)
    return {"median_ms": round(statistics.median(times), 2), "p95_ms": round(ordered[int(0.95 * (runs - 1))], 2)}


class PowerSampler:
    """Samples GPU power draw with nvidia-smi in a background thread (about 10 times a second)."""

    def __enter__(self):
        self.samples, self._stop = [], threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self):
        while not self._stop.is_set():
            out = subprocess.run(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True).stdout.strip()
            try:
                self.samples.append(float(out.splitlines()[0]))
            except (ValueError, IndexError):
                pass
            time.sleep(0.1)

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()

    @property
    def watts(self):
        return round(statistics.mean(self.samples), 1) if self.samples else None


def cpu_speed(img: np.ndarray, model: methods.UNet, runs: int = 20) -> dict:
    cpu_model = methods.UNet().eval()
    cpu_model.load_state_dict({k: v.cpu() for k, v in model.state_dict().items()})
    x = torch.rand(1, 3, H, W)
    with torch.no_grad():
        unet_cpu = time_ms(lambda: cpu_model(x), runs=runs, warmup=3)
    return {
        "Canny (CPU)": time_ms(lambda: methods.canny_single(img)),
        "Sobel (CPU)": time_ms(lambda: methods.sobel(img)),
        "U-Net FP32 (CPU)": unet_cpu,
    }


def gpu_batch_precision(model: methods.UNet, batches=(1, 8, 32), runs: int = 50) -> list[dict]:
    """Latency, throughput and images per joule for each batch size and precision."""
    rows = []
    model.eval()
    for precision, dtype in [("FP32", torch.float32), ("FP16", torch.float16)]:
        net = model.to(dtype)
        for bs in batches:
            x = torch.rand(bs, 3, H, W, device="cuda", dtype=dtype)
            with torch.no_grad(), PowerSampler() as power:
                t = time_ms(lambda: net(x), runs=runs, cuda=True)
            row = {"precision": precision, "batch": bs, **t,
                   "images_per_sec": round(bs * 1000 / t["median_ms"], 1), "avg_power_w": power.watts}
            row["images_per_joule"] = round(row["images_per_sec"] / row["avg_power_w"], 2) if power.watts else None
            rows.append(row)
    model.float()
    return rows


def tensorrt_speedup(model: methods.UNet) -> dict:
    """Compile with Torch-TensorRT (FP16) and compare to plain PyTorch FP16 at batch 1."""
    try:
        import torch_tensorrt
    except ImportError:
        return {"skipped": "torch-tensorrt is not installed"}
    try:
        x = torch.rand(1, 3, H, W, device="cuda").half()
        half = model.half().eval()
        trt = torch_tensorrt.compile(half, ir="dynamo", inputs=[x], enabled_precisions={torch.float16})
        with torch.no_grad():
            t_trt = time_ms(lambda: trt(x), cuda=True)
            t_pt = time_ms(lambda: half(x), cuda=True)
            diff = (torch.sigmoid(trt(x).float()) - torch.sigmoid(half(x).float())).abs().max().item()
        return {"pytorch_fp16": t_pt, "tensorrt_fp16": t_trt,
                "speedup": round(t_pt["median_ms"] / t_trt["median_ms"], 2),
                "max_output_difference": round(diff, 4)}
    except Exception as exc:  # noqa: BLE001 - TensorRT setup varies by machine; report, don't crash
        return {"skipped": f"{type(exc).__name__}: {exc}"[:300]}
    finally:
        model.float()
