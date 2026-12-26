# C++ runtime

This work moves the detector and tracker to C++ so they can run without Python or PyTorch. Memory, `ask`, narration and scoring stay in Python.

| Part | Status |
|---|---|
| ONNX export of SSDLite320 | Done |
| C++ tracker | Done |
| C++ detector on ONNX Runtime, CPU and CUDA | Done |
| YOLOX on the same runtime | Done |
| TensorRT, FP32 and FP16 | Done |
| Evaluation on a driving dataset | [Done on KITTI](kitti.md) |

## Export SSDLite to ONNX

Use a separate environment. This example is for CUDA 12.6 on Linux. Use the `cpu` index for a CPU-only PyTorch build.

```bash
python3 -m venv .venv-onnx
.venv-onnx/bin/python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
.venv-onnx/bin/python -m pip install -r scripts/onnx-requirements.txt pillow==11.3.0 pytest==8.4.2 -e .
.venv-onnx/bin/python scripts/export_onnx.py .cache/onnx/ssdlite320.onnx video.mp4
```

The script exports the model, then compares its detections with TorchVision's on every frame of the video or folder of `.jpg` or `.png` images you pass. It exits with an error if a box differs by more than one pixel or a score by more than 0.001. The checkpoint terms also apply to the exported file, so `.onnx` files are ignored by Git.

| Tensor | Shape | Contents |
|---|---|---|
| `image` (input) | N × 3 × 320 × 320 | RGB, `x / 127.5 - 1`, resized with half-pixel bilinear sampling and no antialiasing |
| `scores` | N × 3234 × 91 | Class probabilities. Class 0 is background |
| `boxes` | N × 3234 × 4 | Left, top, right, bottom in 320-pixel coordinates, before clipping |

N is any batch size. The file also stores the class names, which the C++ detector reads. The caller resizes the image and filters the output: clip boxes to 0–320, keep the best 300 scores per class above the threshold, apply per-class non-maximum suppression at IoU 0.55, keep the best 300 overall, then scale to the original frame and round. `scripts/ssd_reference.py` is the reference for this, and `cpp/src/ssd.cpp` is the C++ version.

## Prepare YOLOX

YOLOX is a stronger detector and [much more accurate on KITTI](kitti.md). The official ONNX files accept one image of one size, so this script frees the batch and image size and adds the class names. It checks that the output is identical at the original size. The weights are not in this repository. They come from the [YOLOX 0.1.1rc0 release](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0) by Megvii, under Apache-2.0.

```bash
curl -L --create-dirs -o .cache/yolox/yolox_s.onnx https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx
.venv-onnx/bin/python scripts/prepare_yolox.py .cache/yolox/yolox_s.onnx .cache/onnx/yolox_s.onnx
```

Pass the result to `perceptloop-run --model`. `--input WIDTHxHEIGHT` sets the size of the network input, 640x640 by default. Both sides must be multiples of 32. The image keeps its aspect ratio, so choose a shape close to the video, for example `--input 1248x384` for KITTI. `src/perceptloop/yolox.py` is the reference for the image transform and box decoding.

## Build the tracker

The tracker needs a C++20 compiler and no other library.

```bash
cmake -S cpp -B cpp/build
cmake --build cpp/build
```

Link `perceptloop_tracker` and include `perceptloop/tracker.hpp`, or run the `perceptloop-track` program. It reads one record per line from standard input:

| Record | Meaning |
|---|---|
| `frame T detect` | New frame at T seconds. The detector ran |
| `frame T predict` | New frame. The detector was skipped, so tracks are only predicted |
| `det LEFT TOP RIGHT BOTTOM SCORE LABEL` | A detection in this frame. The label can contain spaces |
| `look V1 V2 ...` | What the last detection shows, as a unit vector. Optional. A track does not take a detection that [looks different](architecture.md#looks-in-the-tracker) |
| `region LEFT TOP RIGHT BOTTOM` | The detector saw only this region |
| `motion`, `camera DX DY`, `local ID DX DY` | Optical-flow estimate for this frame |

It writes one line per track: frame index, ID, left, top, right, bottom, last score, observed, confirmed, misses, seconds since seen, position uncertainty in pixels, label. Options match the Python `Tracker` arguments, for example `--max-age 0.5 --flow`.

## Build the detector

The detector needs ONNX Runtime. The `perceptloop-run` program also needs OpenCV to read files. This example keeps both in the project cache, for Linux x64 and an installed CUDA 13 toolkit. ONNX Runtime also publishes CPU-only and CUDA 12 archives on its [release page](https://github.com/microsoft/onnxruntime/releases/tag/v1.32.0).

```bash
mkdir -p .cache/native/onnxruntime && cd .cache/native
curl -LO https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/onnxruntime-linux-x64-gpu_cuda13-1.32.0.tgz
echo "f7f4bdaa2db5edd0652e9c205f2cba18317f74af3bf2fdeefa34b5af160f10f0  onnxruntime-linux-x64-gpu_cuda13-1.32.0.tgz" | sha256sum -c
tar xzf onnxruntime-linux-x64-gpu_cuda13-1.32.0.tgz -C onnxruntime --strip-components=1
python3 -m pip install --target cudnn --no-deps nvidia-cudnn-cu13==9.29.0.40
conda create -y -p "$PWD/opencv" -c conda-forge --override-channels "libopencv=4.13.0=headless*"
cd ../..
cmake -S cpp -B cpp/build -DPERCEPTLOOP_DETECTOR=ON \
  "-DCMAKE_PREFIX_PATH=$PWD/.cache/native/onnxruntime;$PWD/.cache/native/opencv" \
  "-DPERCEPTLOOP_RUNTIME_DIRS=$PWD/.cache/native/cudnn/nvidia/cudnn/lib;/usr/local/cuda/lib64"
cmake --build cpp/build
```

`PERCEPTLOOP_RUNTIME_DIRS` tells the program where to find the CUDA and cuDNN libraries. Leave it out for a CPU-only build.

```bash
cpp/build/perceptloop-run --model .cache/onnx/ssdlite320.onnx --source video.mp4 \
  --device cuda --interval 3 --tracks tracks.txt
```

The source is a video or a folder of `.jpg` or `.png` images in name order. `--interval N` runs the detector on every Nth frame. `--keep-confidence 0.1` lets weaker detections [continue confirmed tracks](kitti.md#weak-detections). `--tracks` writes the output format above, and `--detections` writes a file that `perceptloop-track` can read. Neither file may exist already. A summary with timings goes to standard output.

Small objects in wide frames are easier to find with `--tiles`, which also runs the network on overlapping parts of the frame, in the same batch. `--tiles 4,7@0.3-0.9` means four full-height tiles, then seven smaller ones between 30% and 90% of the height. The whole frame is always included. On [KITTI](kitti.md) this raised mean HOTA from 12.6 to 49.0, with detection taking 10.3 ms instead of 2.3 ms on the A100.

With `--device cuda`, a missing GPU or library is an error: unlike the Python detector, this one never falls back to the CPU.

### TensorRT

TensorRT makes the network faster on NVIDIA GPUs. ONNX Runtime 1.32.0 needs TensorRT 10, not 11. NVIDIA's license applies to the library. The download is 3.7 GB. An A100 needs only the four files below, about 0.9 GB. Other GPUs need a different `builder_resource` file: the number after `sm` is the compute capability without the dot.

```bash
cd .cache/native
W=tensorrt_cu13_libs-10.16.1.11-py3-none-manylinux_2_28_x86_64.whl
curl -LO https://pypi.nvidia.com/tensorrt-cu13-libs/$W
echo "91142c8ab3c58bed213cf1a563a6eb4e4f0ac529d05b5f909073acece0e3b712  $W" | sha256sum -c
unzip $W 'tensorrt_libs/libnvinfer.so.10' 'tensorrt_libs/libnvinfer_plugin.so.10' \
  'tensorrt_libs/libnvonnxparser.so.10' 'tensorrt_libs/libnvinfer_builder_resource_sm80*' -d tensorrt
cd ../..
```

Add `$PWD/.cache/native/tensorrt/tensorrt_libs` to `PERCEPTLOOP_RUNTIME_DIRS`, run the two `cmake` commands again, then:

```bash
cpp/build/perceptloop-run --model .cache/onnx/yolox_s.onnx --source video.mp4 --input 1248x384 \
  --device tensorrt --precision fp16 --engine-cache .cache/engines --tracks tracks.txt
```

TensorRT first builds an engine for one model, input size, precision and GPU. For YOLOX-S on the A100 this took about 1 minute in FP32 and 3 minutes in FP16. `--engine-cache` keeps the engine, and later runs start in about 2 seconds. Without it, every run builds the engine again. The folder name includes a hash of the model file, so a changed model gets a new engine. Delete the folder after changing the TensorRT version or if a run reports that it cannot load an engine. TensorRT prints a warning about an empty initializer for YOLOX, which has no effect on the results below.

The whole network must run in TensorRT. A missing library, GPU or operation is an error.

| YOLOX-S at 1248 × 384 on the A100 | Median detector time | Network only | Mean HOTA on KITTI |
|---|---|---|---|
| ONNX Runtime, CUDA, FP32 | 4.97–4.99 ms | 3.2 ms | 57.70 |
| TensorRT, FP32 | 3.85–3.88 ms | 2.1 ms | 57.71 |
| TensorRT, FP16 | 3.34–3.36 ms | 1.6 ms | 57.69 |

Times cover three KITTI sequences of up to 100 frames, two runs each in alternating order. HOTA covers the nine held-out sequences in [the KITTI evaluation](kitti.md). Against the CPU at threshold 0.6, boxes moved by more than one pixel on 4 of 609 frames with CUDA, 2 with TensorRT FP32 and 25 with TensorRT FP16. The largest change was 2, 2 and 44 pixels. SSDLite with 12 tiles also runs in TensorRT FP32, in 8.9 ms instead of 10.3 ms on one sequence.

### Use it as a library

To use the detector in another program, link `perceptloop_detector` and include `perceptloop/detector.hpp`. It takes 8-bit BGR pixels and does not depend on OpenCV.

## Checks

`tests/test_cpp_tracker.py` compiles the tracker with `g++` (or `$CXX`) and compares it with `perceptloop.tracking.Tracker` on random scenes. `tests/test_cpp_detector.py` compares the image transform and box filtering with the NumPy reference. Both are skipped without a compiler. To compare the tracker on real detections:

```bash
.venv-onnx/bin/python scripts/tracker_parity.py cpp/build/perceptloop-track video.mp4 --device cuda
```

To compare the whole detector with PyTorch, detections and speed:

```bash
.venv-onnx/bin/python scripts/detector_benchmark.py cpp/build/perceptloop-run .cache/onnx/ssdlite320.onnx video.mp4 --device cuda
```

Results on DS4E, 24 December 2026, with g++ 14.2.0, ONNX Runtime 1.32.0 and PyTorch 2.6.0:

| Check | Input | Result |
|---|---|---|
| ONNX against TorchVision, both on CPU, threshold 0.4 | 285 DAVIS frames, 431 detections | Identical boxes, scores within 0.00002 |
| Same, threshold 0.05 | 72 DAVIS frames, 7,357 detections | Identical boxes, scores within 0.00001 |
| C++ detector against PyTorch, both on CPU | 285 DAVIS frames and 300 frames of the synthetic demo video | Identical boxes, scores within 0.00001 |
| C++ detector against PyTorch, both on the A100 with TF32 off | 285 DAVIS frames and 600 demo frames | Identical boxes, scores within 0.00001 |
| C++ YOLOX against the Python reference, both on CPU, threshold 0.2 | 180 KITTI frames, YOLOX-S and YOLOX-L | Same detections, boxes within 1 px, scores within 0.0001 |
| C++ against Python tracker, threshold 0.1, detector on every frame and every third frame | 285 DAVIS frames, 4 configurations | Every track identical |
| C++ against Python tracker, random scenes | 3,200 scenes (the test runs 100), 3.0 million track rows | 5 boxes shifted by one pixel, all rounding ties |

A rounding tie is a coordinate within a billionth of a pixel of a half, where the last bits of OpenCV's Kalman gain decide the direction. The comparison accepts a one-pixel shift only in that case.

These checks show that the ports reproduce the Python results. They do not measure accuracy. The [KITTI evaluation](kitti.md) does.

### TF32 on recent NVIDIA GPUs

PyTorch and ONNX Runtime both use TF32 convolutions by default on this GPU, even in FP32 mode. Scores then move by up to 0.005. When two overlapping candidates have almost the same score, the other one can win, so a box can jump: on 9 of 885 frames, C++ and PyTorch differed by more than one pixel, by up to 13. PyTorch on the GPU differs from PyTorch on the CPU in the same way, on 6 of 885 frames. Set `NVIDIA_TF32_OVERRIDE=0` for results that match the CPU. In one clip this raised the median C++ time from 2.74 to 2.91 ms.

### Speed

Median time from a decoded frame to final boxes, FP32, batch one. The ranges cover five clips with two runs each, in alternating order. Decoding, model loading and warmup are excluded.

| Device | PyTorch, default | PyTorch, `--cuda-byte-upload` | C++ |
|---|---|---|---|
| A100 80 GB PCIe | 12.7–14.3 ms | 12.0–12.6 ms | 2.77–2.80 ms |
| CPU, 8 threads | 22.1–30.3 ms | | 6.4–7.4 ms |

On the A100, the network itself takes about 3.4 ms of PyTorch's 12.5 ms per call. Most of the rest is TorchVision's image transform, anchor generation and per-class filtering, which run as many small GPU operations. The C++ version bakes the anchors into the graph and does the other steps on the CPU in about 1 ms. Much of the gain therefore comes from this split, and a Python program built the same way could get part of it.

The C++ image transform has since become about twice as fast with identical output. On three KITTI sequences the whole C++ call now takes 2.3 ms on the A100. The table has not been measured again.

Raw results: `runs/cpp-detector-20261224/`, which is not in the repository.
