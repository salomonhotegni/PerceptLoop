# Local release verification · 14 December 2026

[Installation guide](local_release.md) · [Checksums](../dist/local-0.1.1/SHA256SUMS) · [Endurance limits](endurance.md)

Verified on Windows 11 x64 with CPython 3.13.2, pip 24.3.1, setuptools 80.9.0 and wheel 0.45.1. Two clean builds from identical source bytes produced the same 0.1.1 wheel SHA-256.

```text
5a836ff4368ae85d006fee520c141577139b6eda7c7b40b8b9def27d22d00c29
```

## Repeat from the repository root

Use fresh environment and output names. The download can be skipped with a populated local cache. The dependency list pins Windows x64 CPython 3.13 wheels. The interpreter, bundled pip and source checkout are separate inputs.

```powershell
python -m venv .venv-rebuild
$py = ".\.venv-rebuild\Scripts\python.exe"
& $py -m pip download --only-binary=:all: --require-hashes -r configs/release-win313.txt -d .cache/release26-wheels
& $py -m pip install --no-index --find-links .cache/release26-wheels --require-hashes -r configs/release-win313.txt
& $py scripts/local_release.py dist/rebuilt
& $py -m pip install --no-index dist/rebuilt/perceptloop-0.1.1-py3-none-any.whl
& $py -m pip check
& $py -I -c "import perceptloop; print(perceptloop.__file__)"
& $py -I -m pytest -q -rs
& $py dist/rebuilt/smoke.py --profile cpu
& $py dist/rebuilt/smoke.py --profile cpu --policy fixed --interval 5
Get-FileHash dist/rebuilt/*.whl -Algorithm SHA256
```

Check for an import under the new environment's site-packages. A rebuild with a different toolchain or source line endings can have a different hash. The fixed archive timestamp is unrelated to measurement dates.

## Observations

- The isolated wheel environment loaded all four profiles and reported version 0.1.1. The dependency check passed. The offline suite passed 287 tests and skipped the optional CUDA allocator test because PyTorch was absent.
- Full and fixed mock replays processed all 30 frames with 30 and six detector calls respectively. No frames dropped. The fixed replay skipped 24 calls.
- The existing detector environment passed all 288 tests, both Ruff checks, the dependency check and the 30-frame smoke test. Real CPU SSDLite processed all ten example frames.
- In the detector environment, the calibrated CUDA replay processed all 90 frames, with 21 requests and one stale. A separate install of the wheel into an isolated import directory using the same detector dependencies processed 90 frames with 18 requests, 17 accepted, one stale and none pending. The wheel's resolved calibrated CUDA configuration matched trial 0 of Milestone 25. Scheduling varies with elapsed time.
- Only generated fixtures were used for release replays. The Windows installation and replay checks do not establish Linux, A100 or webcam performance. No license was assigned, and nothing was uploaded or published.
