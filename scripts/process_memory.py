"""Sample Linux resident memory from outside a benchmark process."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryFile
from time import perf_counter
from typing import TextIO

MEMORY_FIELDS = ("Rss", "Pss", "Pss_Anon", "Pss_File", "Pss_Shmem", "Private_Dirty", "Anonymous")
INTERVAL = 10


def fields(path: Path, keys: tuple[str, ...]) -> dict[str, int]:
    result = {}
    for line in path.read_text().splitlines():
        key, _, value = line.partition(":")
        if key in keys:
            result[key] = int(value.split()[0])
    return result


def source_frame(trace: Path) -> int | None:
    try:
        with trace.open("rb") as stream:
            size = stream.seek(0, 2)
            stream.seek(max(0, size - 256 * 1024))
            data = stream.read(size - stream.tell())
    except FileNotFoundError:
        return None
    lines = data.split(b"\n")
    if len(lines) < 2 or (len(lines) == 2 and size > len(data)):
        return None
    return json.loads(lines[-2])["frame"]


def run_sampled(cmd: list[str], log: TextIO, base: Path) -> dict:
    with (
        base.with_name(f"{base.name}-memory.jsonl").open("x") as samples,
        TemporaryFile(mode="w+") as stdout,
        subprocess.Popen(cmd, text=True, stdout=stdout, stderr=log) as process,
    ):
        start = perf_counter()
        proc = Path("/proc") / str(process.pid)
        try:
            while True:
                try:
                    code = process.wait(timeout=INTERVAL)
                    break
                except subprocess.TimeoutExpired:
                    pass
                try:
                    memory = fields(proc / "smaps_rollup", MEMORY_FIELDS)
                    threads = fields(proc / "status", ("Threads",))
                except (FileNotFoundError, ProcessLookupError):
                    continue
                sample = dict(
                    elapsed_s=perf_counter() - start,
                    frame=source_frame(base.with_suffix(".jsonl")),
                    kib=memory,
                    threads=threads.get("Threads"),
                )
                samples.write(json.dumps(sample) + "\n")
                samples.flush()
        finally:
            if process.poll() is None:
                process.terminate()
        if code:
            raise subprocess.CalledProcessError(code, cmd)
        stdout.seek(0)
        return json.load(stdout)
