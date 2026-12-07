"""Run the whole experiment: train, measure accuracy, benchmark speed, save results.

    python -m edgebench.run                 # full run (use a GPU; about 20 min on a T4)
    python -m edgebench.run --smoke         # tiny CPU run to check everything works
    python -m edgebench.run --skip-train    # reuse weights/unet_bsds.pt

Writes results/results.json, results/comparison.png and weights/unet_bsds.pt.
"""
import argparse
import json
import os
import platform

import numpy as np
import torch

from edgebench import data, methods, metrics, speed
from edgebench.train import train


def save_comparison(images, model, device, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(images), 4, figsize=(14, 3 * len(images)), squeeze=False)
    for row, img in zip(axes, images):
        panels = [("Image", img), ("Canny", methods.canny_single(img)), ("Sobel", methods.sobel(img)),
                  ("U-Net", methods.unet(img, model, device))]
        for ax, (title, im) in zip(row, panels):
            ax.imshow(im, cmap=None if im.ndim == 3 else "gray_r")
            ax.set_title(title)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None) -> dict:
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true", help="tiny CPU run to check the code works")
    p.add_argument("--skip-train", action="store_true", help="load weights/unet_bsds.pt instead of training")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--out", default="results")
    args = p.parse_args(argv)

    torch.manual_seed(0)
    np.random.seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and not args.smoke:
        print("WARNING: no GPU found. Training will be very slow; in Colab choose Runtime > Change runtime type > T4 GPU.")
    os.makedirs(args.out, exist_ok=True)
    os.makedirs("weights", exist_ok=True)
    results = {"gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
               "cpu": platform.processor() or platform.machine(), "torch": torch.__version__}

    data_dir = data.download()
    limit = 8 if args.smoke else None
    train_imgs, train_gts = data.load_split(data_dir, "train", limit)
    val_imgs, val_gts = data.load_split(data_dir, "val", limit)
    test_imgs, test_gts = data.load_split(data_dir, "test", 4 if args.smoke else None)
    print(f"{len(train_imgs) + len(val_imgs)} training images (train + val), {len(test_imgs)} test images")

    weights = "weights/unet_bsds.pt"
    if args.skip_train:
        model = methods.load_unet(weights, device)
    else:
        model, info = train(train_imgs + val_imgs, train_gts + val_gts, epochs=1 if args.smoke else args.epochs,
                            crop=128 if args.smoke else 320, batch=4 if args.smoke else 8, device=device)
        torch.save(model.state_dict(), weights)
        results["training"] = info

    print("\nAccuracy on the BSDS500 test set (ODS F-score):")
    results["accuracy"] = {}
    for name, fn in [("Canny", methods.canny), ("Sobel", methods.sobel),
                     ("U-Net", lambda im: methods.unet(im, model, device))]:
        results["accuracy"][name] = metrics.ods([fn(im) for im in test_imgs], test_gts)
        print(f"  {name:<6} {results['accuracy'][name]}")

    print("\nSpeed (321 x 481 image):")
    results["speed_single_image"] = speed.cpu_speed(test_imgs[0], model, runs=3 if args.smoke else 20)
    for k, v in results["speed_single_image"].items():
        print(f"  {k:<20} {v}")
    if device == "cuda":
        results["gpu_batch_precision"] = speed.gpu_batch_precision(model)
        for row in results["gpu_batch_precision"]:
            print(f"  {row}")
        results["tensorrt"] = speed.tensorrt_speedup(model)
        print(f"  TensorRT: {results['tensorrt']}")

    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    save_comparison(test_imgs[:3], model, device, os.path.join(args.out, "comparison.png"))
    print_summary(results)
    return results


def print_summary(r: dict) -> None:
    print("\n========== SUMMARY (paste this) ==========")
    print(f"GPU: {r['gpu']}   torch {r['torch']}")
    if "training" in r:
        print(f"Trained {r['training']['epochs']} epochs in {r['training']['train_minutes']} min")
    for name, a in r["accuracy"].items():
        print(f"{name:<6} ODS F={a['ods_f']:.3f}  P={a['precision']:.3f}  R={a['recall']:.3f}")
    cpu = r["speed_single_image"]
    for k, v in cpu.items():
        print(f"{k:<20} {v['median_ms']:>8.2f} ms")
    rows = r.get("gpu_batch_precision")
    if rows:
        g1 = next(x for x in rows if x["precision"] == "FP32" and x["batch"] == 1)
        best = max(rows, key=lambda x: x["images_per_sec"])
        print(f"U-Net FP32 (GPU, bs1) {g1['median_ms']:>7.2f} ms -> "
              f"{cpu['U-Net FP32 (CPU)']['median_ms'] / g1['median_ms']:.0f}x faster than CPU")
        for x in rows:
            print(f"  {x['precision']} batch {x['batch']:>2}: {x['images_per_sec']:>7} img/s, "
                  f"{x['avg_power_w']} W, {x['images_per_joule']} img/J")
        print(f"Best throughput: {best['images_per_sec']} img/s ({best['precision']}, batch {best['batch']})")
    trt = r.get("tensorrt") or {}
    if "speedup" in trt:
        print(f"TensorRT FP16: {trt['speedup']}x faster than PyTorch FP16 "
              f"(max output difference {trt['max_output_difference']})")
    elif trt:
        print(f"TensorRT skipped: {trt.get('skipped')}")
    print("==========================================")


if __name__ == "__main__":
    main()
