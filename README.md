# GPU-Accelerated Edge Detection

[![CI](https://github.com/asrithapallaki06/gpu-edge-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/asrithapallaki06/gpu-edge-detection/actions/workflows/ci.yml)

Classical edge detectors (Canny and Sobel in OpenCV) against a U-Net I trained on a GPU, compared
on the BSDS500 benchmark for both accuracy and speed. The trained model is served through a small
FastAPI service in Docker.

![Canny, Sobel and the U-Net on BSDS500 test images](results/comparison.png)

## Why I built this

I first did this as a class assignment, and my U-Net never got trained, so the comparison didn't
mean much. I came back to it because it bothered me that I never saw what the trained model could do, and because I'd gotten interested in how models actually run on GPUs, not just how accurate they are. This version trains it properly on a GPU and asks two questions: how much better is a learned model than the classic algorithms, and what does that accuracy cost in speed and power?

## Results

All numbers come from `python -m edgebench.run` on an NVIDIA Tesla T4 in Google Colab. Training
took 40 epochs and 16 minutes.

### Accuracy (BSDS500 test set, 200 images)

| Method | ODS F-score | Precision | Recall |
| --- | ---: | ---: | ---: |
| Canny | 0.622 | 0.545 | 0.723 |
| Sobel | 0.631 | 0.537 | 0.764 |
| U-Net (mine) | **0.774** | **0.812** | 0.740 |

### Speed (one 321 x 481 image)

| Method | Time |
| --- | ---: |
| Canny, CPU | 1.0 ms |
| Sobel, CPU | 1.9 ms |
| U-Net, CPU | 939 ms |
| U-Net, GPU FP32 | 21.2 ms |
| U-Net, GPU FP16 | 10.5 ms |

Compiling the FP16 model with TensorRT made it another **2.5x faster**, and its outputs differ from
PyTorch's by at most 0.0055 (on a 0 to 1 scale).

### Throughput on the GPU

| Precision | Batch | Images/sec | Power | Images per joule |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 1 | 47.2 | 62.5 W | 0.76 |
| FP32 | 8 | 44.2 | 66.2 W | 0.67 |
| FP32 | 32 | 53.3 | 66.2 W | 0.81 |
| FP16 | 1 | 95.5 | 62.6 W | 1.53 |
| FP16 | 8 | **105.2** | 67.4 W | **1.56** |
| FP16 | 32 | 98.8 | 66.8 W | 1.48 |

## What I learned

- **The U-Net wins on precision, not recall.** All three methods find about the same share of the
  real edges (recall 0.72 to 0.76). The difference is false alarms: Canny and Sobel also fire on
  texture like grass, fabric and water, so only about 54% of what they mark is a real boundary.
  For the U-Net it's 81%, because it learned which edges people actually trace.
- **Precision mattered more than batch size.** I expected bigger batches to speed up the GPU a
  lot, but going from 1 to 32 images only moved FP32 from 47 to 53 images per second. One
  321 x 481 image already keeps the T4 busy. Switching to FP16 doubled throughput at the same
  power, so it also doubled images per joule, because the T4's tensor cores work in FP16.
- **TensorRT added another 2.5x** on top of FP16 by fusing layers and choosing kernels for this
  exact GPU, with almost no change to the output.
- **The cost of accuracy is real.** The U-Net is 24% more accurate than Canny but takes 21 ms on a
  GPU versus 1 ms for Canny on a CPU. For a phone app or a tight real-time loop, Canny can still be
  the right choice.

## How it works

**The classical methods.** Sobel measures how sharply brightness changes at each pixel. Canny goes
further: it thins those gradients to 1-pixel lines and keeps only strong edges plus the weak
ones connected to them. Plain Canny gives a yes/no answer at one threshold, so for scoring I
average it over 19 threshold pairs to get an edge strength map like the other two methods.

**The U-Net.** A standard 4-level U-Net with about 7.8M parameters (`edgebench/methods.py`). The
encoder shrinks the image to see context, the decoder grows it back, and skip connections carry
the fine detail thin edges need. A few training details mattered:

- **Weighted loss.** Edges are under 10% of pixels, so a plain loss teaches the model to say "no
  edge" everywhere. I weight edge pixels up, the way the HED paper does.
- **Uncertain labels.** Each BSDS image was traced by 5 to 7 people who don't always agree. A
  pixel counts as an edge if at least 30% of them drew it, and pixels fewer people drew are left
  out of the loss.
- **Mixed precision.** Training runs in FP16 on the GPU, which is faster and uses less memory.

**Scoring.** The ODS F-score is the standard BSDS500 measure. Each edge map is thinned to 1-pixel
lines, and a predicted edge counts as correct if a human-drawn edge is within about 4 pixels.
ODS picks the single threshold that works best across the whole test set. My matching step is
simpler than the official MATLAB code (distance to the nearest edge rather than one-to-one
matching), so scores land a little above official figures. All three methods are scored
the same way, so the comparison is fair.

**Speed.** Every timing warms up first, runs many times, and reports the median. GPU timings wait
for the GPU to finish (`torch.cuda.synchronize`), or they would only measure how long it takes to
start the work. `scripts/gpu_benchmark.sh` logs power, temperature and clock speed from
`nvidia-smi` while the benchmark runs.

## Running it

**The experiment** needs a GPU. The easiest way is Google Colab: open
`notebooks/run_on_colab.ipynb`, pick a T4 GPU, and run all cells (about 20 minutes).

On your own NVIDIA machine:

```bash
pip install -r requirements.txt
python -m edgebench.run              # train, score, benchmark
./scripts/gpu_benchmark.sh           # rerun speed tests with a power/temperature log
python -m edgebench.run --smoke      # 1-minute CPU check that everything works
```

**The API** runs anywhere, with or without a GPU:

```bash
docker build -t edge-api .
docker run -p 8000:8000 edge-api
curl -F "file=@photo.jpg" "localhost:8000/detect?method=unet" -o edges.png
```

`method` can be `canny`, `sobel` or `unet`. The response header `X-Inference-Ms` says how long
detection took. Interactive docs are at http://localhost:8000/docs.

## Project layout

```
edgebench/
  data.py       downloads BSDS500, loads images and human boundaries, makes training crops
  methods.py    Canny, Sobel, and the U-Net
  train.py      weighted loss and the training loop
  metrics.py    ODS F-score
  speed.py      CPU/GPU, batch size, FP16 and TensorRT benchmarks with power sampling
  run.py        runs the whole experiment and saves results/results.json
api/main.py     FastAPI service
scripts/        gpu_benchmark.sh
notebooks/      run_on_colab.ipynb
tests/          metric, model and API tests (run on every push)
```

## Limitations

- My F-scores are close to the official BSDS500 benchmark but not identical, because of the
  simpler matching step described above.
- The U-Net is trained from scratch on 300 images. Edge models that start from ImageNet weights,
  like HED and RCF, score higher.
- Speed numbers depend on the GPU. They're from a Colab T4, which is a mid-range data center card.

## About

Built by Asritha Pallaki, Computer Science and Business at the University of Georgia.
[LinkedIn](https://www.linkedin.com/in/asritha-pallaki-0469b031a)
