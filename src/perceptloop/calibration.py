"""Estimate same-object confidence for 64-bin color scores."""

import json
from bisect import bisect_right
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

CUTS = (0.80, 0.90, 0.96)
VERSION = "color64-pair-v1"
MIN_SUPPORT = 3


def bucket(score: float) -> int:
    if not isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Invalid color similarity")
    return bisect_right(CUTS, score)


@dataclass(frozen=True)
class Calibration:
    counts: tuple[tuple[int, int], ...]
    probabilities: tuple[float, ...]

    @classmethod
    def load(cls, path: Path) -> "Calibration":
        with path.open("rb") as f:
            raw = f.read(4097)
        if len(raw) > 4096:
            raise ValueError("Oversized calibration file")
        data = json.loads(raw)
        if (
            not isinstance(data, dict)
            or set(data) != {"version", "counts"}
            or data["version"] != VERSION
            or not isinstance(data["counts"], list)
            or len(data["counts"]) != len(CUTS) + 1
            or any(
                not isinstance(row, list)
                or len(row) != 2
                or any(type(n) is not int or not 0 <= n <= 1000000 for n in row)
                for row in data["counts"]
            )
        ):
            raise ValueError("Invalid match calibration")
        counts = tuple((a, b) for a, b in data["counts"])
        if not all(sum(row[i] for row in counts) for i in (0, 1)):
            raise ValueError("Calibration requires positive and negative pairs")
        # Pool adjacent violations after adding one success and one failure per populated bin.
        blocks: list[tuple[int, int, list[int]]] = []
        for i, (yes, no) in enumerate(counts):
            if not yes + no:
                continue
            blocks.append((yes + 1, yes + no + 2, [i]))
            while len(blocks) > 1:
                a, n, left = blocks[-2]
                b, m, right = blocks[-1]
                if a * m <= b * n:
                    break
                blocks[-2:] = [(a + b, n + m, left + right)]
        values = [0.0] * len(counts)
        for wins, total, indices in blocks:
            for index in indices:
                values[index] = wins / total
        return cls(counts, tuple(values))

    def estimate(self, score: float) -> float | None:
        i = bucket(score)
        return self.probabilities[i] if sum(self.counts[i]) >= MIN_SUPPORT else None
