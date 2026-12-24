# C++ runtime

This work moves the detector and tracker to C++ so they can run without Python or PyTorch. Memory, `ask`, narration and scoring stay in Python.

| Part | Status |
|---|---|
| ONNX export of SSDLite320 | Done, checked on CPU |
| C++ tracker | Done |
| C++ detector on ONNX Runtime | Planned |
| TensorRT | Planned |
| Evaluation on a driving dataset | Planned |

## Export SSDLite to ONNX

Use a separate environment. This example is for CUDA 12.6 on Linux. Use the `cpu` index for a CPU-only PyTorch build.

```bash
python3 -m venv .venv-onnx
.venv-onnx/bin/python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
.venv-onnx/bin/python -m pip install -r scripts/onnx-requirements.txt pillow==11.3.0 pytest==8.4.2 -e .
.venv-onnx/bin/python scripts/export_onnx.py .cache/onnx/ssdlite320.onnx video.mp4
```

The script exports the model, then compares its detections with TorchVision's on every frame of the video or JPEG folder you pass. It exits with an error if a box differs by more than one pixel or a score by more than 0.001. The checkpoint terms also apply to the exported file, so `.onnx` files are ignored by Git.

| Tensor | Shape | Contents |
|---|---|---|
| `image` (input) | 1 × 3 × 320 × 320 | RGB, `x / 127.5 - 1`, resized with half-pixel bilinear sampling and no antialiasing |
| `scores` | 1 × 3234 × 91 | Class probabilities. Class 0 is background |
| `boxes` | 1 × 3234 × 4 | Left, top, right, bottom in 320-pixel coordinates, before clipping |

The caller resizes the image and filters the output: clip boxes to 0–320, keep the best 300 scores per class above the threshold, apply per-class non-maximum suppression at IoU 0.55, keep the best 300 overall, then scale to the original frame and round. `postprocess` in the script is the reference for this.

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
| `region LEFT TOP RIGHT BOTTOM` | The detector saw only this region |
| `motion`, `camera DX DY`, `local ID DX DY` | Optical-flow estimate for this frame |

It writes one line per track: frame index, ID, left, top, right, bottom, last score, observed, confirmed, misses, seconds since seen, position uncertainty in pixels, label. Options match the Python `Tracker` arguments, for example `--max-age 0.5 --flow`.

## Checks

`tests/test_cpp_tracker.py` compiles the tracker with `g++` (or `$CXX`) and compares it with `perceptloop.tracking.Tracker` on random scenes. It is skipped without a compiler. To compare on real detections:

```bash
.venv-onnx/bin/python scripts/tracker_parity.py cpp/build/perceptloop-track video.mp4 --device cuda
```

Results on DS4E, 24 December 2026, with g++ 14.2.0, ONNX Runtime 1.32.0 (CPU) and PyTorch 2.6.0:

| Check | Input | Result |
|---|---|---|
| ONNX against TorchVision, both on CPU, threshold 0.4 | 285 DAVIS frames, 431 detections | Identical boxes, scores within 0.00002 |
| Same, threshold 0.05 | 72 DAVIS frames, 7,357 detections | Identical boxes, scores within 0.00001 |
| C++ against Python tracker, threshold 0.1, detector on every frame and every third frame | 285 DAVIS frames, 4 configurations | Every track identical |
| C++ against Python tracker, random scenes | 3,200 scenes (the test runs 100), 3.0 million track rows | 5 boxes shifted by one pixel, all rounding ties |

A rounding tie is a coordinate within a billionth of a pixel of a half, where the last bits of OpenCV's Kalman gain decide the direction. The comparison accepts a one-pixel shift only in that case.

These checks show that the ports reproduce the Python results. They do not measure accuracy, and no GPU runtime has been compared yet.
