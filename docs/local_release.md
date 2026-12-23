# PerceptLoop 0.1.1 · Local release

This folder contains a Python wheel, a generated-video example, the Windows dependency lock and SHA256SUMS. PerceptLoop is released under the MIT License; see LICENSE in the repository.

## Install on Windows

Start in the folder containing the wheel. Use 64-bit CPython 3.13 (verified on 3.13.2). No activation or PowerShell execution policy change is necessary. Compare hashes against a trusted copy of SHA256SUMS before installing. The checksum list detects changes and does not authenticate its own origin.

```powershell
Get-Content .\SHA256SUMS
Get-FileHash .\*.whl, .\smoke.py, .\release-win313.txt, .\local_release.md -Algorithm SHA256
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
$pl = ".\.venv\Scripts\perceptloop.exe"
& $py -m pip install .\perceptloop-0.1.1-py3-none-any.whl
& $py -m pip check
& $pl --version
& $pl doctor
```

The simple install fetches core dependencies. For the verified Windows build and test environment, replace the wheel installation line with the following. Prepare the dependency cache while connected, or use an existing matching cache and omit the download. The repository build used `.cache/release26-wheels` as its cache.

```powershell
& $py -m pip download --only-binary=:all: --require-hashes -r release-win313.txt -d wheelhouse
& $py -m pip install --no-index --find-links wheelhouse --require-hashes -r release-win313.txt
& $py -m pip install --no-index .\perceptloop-0.1.1-py3-none-any.whl
```

The Windows hash list includes build and verification tools. It excludes the optional detector and CUDA packages. On Linux use a fresh Python 3.11–3.13 virtual environment, its bin/python and bin/perceptloop executables, and the simple wheel install. A clean offline install and both CPU mock examples passed on DS4E with CPython 3.13.5. The A100 profile is experimental.

## Camera-free replay

Run from the wheel folder. The first example runs full inference. The second uses a fixed interval. Both generate and discard the same 30-frame moving rectangle, run headlessly with the mock detector, and require no network, weights or camera.

```powershell
& $py smoke.py --profile cpu
& $py smoke.py --profile cpu --policy fixed --interval 5
```

Expect 30 processed frames, zero dropped and zero rendered. Full inference makes 30 calls. The fixed policy makes six and skips 24. These are functional checks. Offline playback has no live timing guarantee.

## Real detection

Use a separate environment for optional detector packages if the clean mock installation must remain unchanged. In a wheel environment install the matching detector pair first. Use the cpu index in place of cu126 for CPU-only installations.

```powershell
& $py -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
& $py -m pip install pillow==11.3.0
& $py -m pip check
& $pl doctor
& $py smoke.py --backend ssdlite --profile cpu --frames 10
```

First use may download the [official SSDLite checkpoint](https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth). For offline use set PERCEPTLOOP_CACHE to a local cache containing checkpoints/ssdlite320_mobilenet_v3_large_coco-a79551df.pth. Expected SHA-256 is `a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2`.

The default local_4gb profile runs full inference with automatic device selection and FP32. The cpu profile requests CPU FP32. The proposed a100 profile requests FP16. The opt-in endurance profile uses FP32, asynchronous resource scheduling, event delivery, selective recovery, cached robust memory and immediate assignment. It needs SSDLite and live or paced input. It uses a three-hour matching horizon and a 200 ms deadline. Without a local calibration file, matching is uncalibrated. Supply the Milestone 14 counts explicitly to reproduce the calibrated settings. From the repository root with the detector installed, use the following example.

```powershell
.\.venv\Scripts\python.exe scripts/smoke.py --backend ssdlite --profile endurance --paced --frames 90 --warmup 5 --match-calibration runs/confidence14/calibration.json
```

Paced runs can drop frames under load. The smoke script fails if any drop. Use `perceptloop benchmark --source path-to-video --profile endurance --paced` for direct measurements. The original six seeded ten-minute trials are documented in docs/endurance.md in the checkout. CPU delivery missed 16.93% of deadlines in those trials. The synthetic replay does not replicate that workload.

## Privacy and terms

The example uses a temporary synthetic video and in-memory state. Persistence requires an explicit database path. Treat databases, descriptors, traces, paths and exported reports as private. Keep personal settings in ignored *.local.yaml files. Person tracks are excluded from appearance matching. No recording is enabled by default.

The wheel excludes weights, calibration results, videos, data, private settings and databases. [TorchVision's model notice](https://github.com/pytorch/vision#pre-trained-model-license) calls for separate review of pretrained model permissions. Consult the [DAVIS provider](https://davischallenge.org/davis2017/code.html) for the study data. Redistribution rights for either asset have not been established, and the MIT License for PerceptLoop does not extend to them.
