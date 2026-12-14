"""Check hybrid re-entry on three local, non-person sample images."""

import argparse
import hashlib
import json
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np

from perceptloop.core import settings
from perceptloop.episodes import Episodes
from perceptloop.inference import SSDLite
from perceptloop.memory import ObjectMemory, descriptor
from perceptloop.tracking import Tracker


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args()
    cfg = settings("local_4gb", appearance="hybrid", device=args.device, confidence=0.05)
    model = SSDLite(cfg)
    vectors = {}
    images = {}
    observations = {}
    hashes = {}
    for name in ("dog", "dog1", "dog2"):
        path = args.folder / f"{name}.jpg"
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        images[name] = cv2.imread(str(path))
    for level in (95, 85):
        images[f"brightness{level}"] = cv2.convertScaleAbs(images["dog"], alpha=level / 100)
    for name, image in images.items():
        dogs = [d for d in model.predict(image) if d.label == "dog"]
        if not dogs:
            if name == "dog":
                raise RuntimeError("Missing reference")
            continue
        det = max(dogs, key=lambda d: d.confidence)
        if not det.embedding:
            raise RuntimeError("Missing learned descriptor")
        observations[name] = det
        vectors[name] = (descriptor(image, det.box), np.frombuffer(det.embedding, dtype="<f4"))
    scores = {name: dict(outcome="miss") for name in images if name not in vectors}
    for name, (color, feature) in vectors.items():
        a = float(color @ vectors["dog"][0])
        b = float(feature @ vectors["dog"][1])
        with closing(Episodes(None, create=True)) as store:
            m = ObjectMemory(store, cfg)
            tr = Tracker()
            for t, key in ((0, "dog"), (0.1, "dog"), (2, name), (2.1, name)):
                det = observations[key]
                m.update(t, images[key], tr.update(t, [det]), True, detections=[det])
            scores[name] = dict(
                confidence=det.confidence,
                color=a,
                learned=b,
                hybrid=0.35 * a + 0.65 * b,
                outcome=m.last_events[0]["kind"] if det.confidence >= 0.4 else "miss",
            )
    if model.device != args.device:
        raise RuntimeError("Device changed")
    print(
        json.dumps(
            dict(device=model.device, hashes=hashes, scores=scores, gpu=model.memory()), indent=2
        )
    )


if __name__ == "__main__":
    main()
