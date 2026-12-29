# Hardware profiles and model selection

On 13 December 2026 the initially empty workspace had no Git metadata. Windows 11 build 26300, CPython 3.13.2 x64 and Git 2.48.1 were present. The default interpreter ran a CUDA tensor with torch 2.6.0+cu126 and torchvision 0.21.0+cu126. Anaconda pytest was on PATH. Ruff, uv, nvcc and FFmpeg CLI were absent from PATH. OpenCV handled MJPG without a separate executable.

nvidia-smi reported NVIDIA RTX 500 Ada Generation Laptop GPU, compute capability 8.9, driver 597.13, 4094 MiB total and 3884 MiB free at inspection. The driver's reported CUDA 13.2 differs from the tested PyTorch CUDA 12.6 build. Free VRAM fluctuates. No system installations were changed.

| Packaged profile | Requested execution | Input | Queue |
|---|---|---|---|
| local_4gb | CUDA if available, FP32 | 1280×720 camera, 320 detector | 2 |
| cpu | CPU FP32 | same | 2 |
| endurance | Automatic device, FP32, paced or live SSDLite with adaptive memory | same | 2 |
| a100 | CUDA autocast FP16 | same | 4 |

The `a100` profile has not shown a benefit. In matched runs on an A100, neither FP16 nor its four-frame queue met the acceptance gates, so `local_4gb` is recommended there too ([details](development_roadmap.md#phase-2-follow-up)). Its FP16 setting affects only SSDLite. All profiles use batch one. CPU fallback forces FP32. Test --precision fp16 per device and compare accuracy before adoption. BF16 has not been evaluated. TensorRT is available only in the [C++ runtime](cpp_runtime.md). Monitor total device pressure separately with nvidia-smi.

On the same laptop GPU, release 0.8.2 was measured with YOLOX-S and RF-DETR Medium. Both fit in 4 GB. See [real time on a laptop](benchmarking.md#real-time-on-a-laptop).

## Detector decision

Since 0.3.0 the default detector is YOLOX-S in FP32, at 640 pixels on the longer side with every profile except `endurance`, which uses SSDLite. See the [YOLOX backend](architecture.md#yolox-backend). On an NVIDIA GPU, the opt-in [RF-DETR backend](architecture.md#rf-detr-backend) finds more objects. The table above and the notes below describe the original SSDLite choice.

[TorchVision SSDLite320 MobileNetV3 Large](https://docs.pytorch.org/vision/0.21/models/generated/torchvision.models.detection.ssdlite320_mobilenet_v3_large.html) has 3,440,060 parameters, a COCO label set and a native 320 input. It fits the existing runtime and measured local budget. It cannot answer arbitrary text prompts. The [TorchVision repository](https://github.com/pytorch/vision#license) uses BSD-3-Clause for code and cautions that weights can have separate dataset-derived terms. No redistribution or commercial clearance for these weights is assumed. Do not bundle weights. Review dataset and model permissions for each intended use before release. Other candidate models remain unevaluated.

Verified local SHA-256 for ssdlite320_mobilenet_v3_large_coco-a79551df.pth is `a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2`. The original [PyTorch Hub dog sample](https://github.com/pytorch/hub/blob/master/images/dog.jpg) yielded dog confidences 0.7493 on CPU, 0.7516 on CUDA FP32 and 0.7546 on CUDA autocast. An exploratory 640 CUDA FP32 run returned no boxes above 0.4 on the same image. This single case motivates keeping the trained resolution. It does not estimate accuracy.
