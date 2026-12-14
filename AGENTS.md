# PerceptLoop contributor instructions

Build toward memory-aware adaptive inference under measured resource constraints. Keep the full-inference baseline reproducible. Make no novelty or performance claims without primary sources and matched experiments.

- Work in a project virtual environment. Never change drivers, system Python, CUDA or OS settings. No cloud provisioning, publishing or uploads without authorization.
- Support Windows CPU and 4 GB CUDA locally, batch one and one model resident. Keep Linux headless operation possible. The A100 profile is a proposal until tested. Probe device capabilities before changing precision.
- Use typed Python in src/perceptloop. Preserve the Detector boundary, original-frame pixel coordinates and monotonic timestamps. Keep model imports optional. Validate YAML and CLI overrides. Package built-in profiles with the module.
- Bound queues, histories and GPU outputs. Release capture on every exit. Keep rendered, captured, dropped and inferred counts distinct. Synchronize asynchronous work before timing completion.
- A skipped detection means prediction only. An empty detection is negative evidence. Preserve provenance and confidence in memory and events. Keep memory on CPU, bound retention and never add face recognition, biometric identity or default recording. Only persist with an explicit database path. Exclude person tracks from appearance matching. Keep tests on temporary databases and validate schema compatibility before changes.
- Use ignored private/ and *.local.yaml for personal settings. Exclude credentials, weights, clips, databases, data and runs. Check weight and data terms independently before distribution.
- Run ruff format --check ., ruff check ., python -m pytest -q and python scripts/smoke.py. Keep default tests offline and independent of accelerators. Add regression tests for changed behavior. Exercise the real backend separately when available.
- Document changes to contracts and trade-offs in docs/architecture.md. Update roadmap and benchmark protocols as needed. Report skipped checks and deviations, failures and environment details. Never conflate unpaced throughput with live responsiveness.
