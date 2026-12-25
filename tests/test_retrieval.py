from contextlib import closing
from dataclasses import replace
from time import time

import numpy as np
import pytest

from perceptloop.core import settings
from perceptloop.enrollment import corroborated
from perceptloop.episodes import Episodes
from perceptloop.memory import ObjectMemory
from perceptloop.tracking import Track

CFG = settings("cpu", robust_memory=True, long_reid_hours=2, fast_retrieval=True)
BOX = (0, 0, 32, 32)
IMAGE = np.zeros((32, 32, 3), np.uint8)
QUERY = np.eye(1, 64, dtype="<f4")[0]


def seed(store, cfg=CFG, ids=(1,), label="cup"):
    memory = ObjectMemory(store, cfg)
    for t in range(3):
        # Side by side, because tracks of one class on the same box count as one object.
        boxes = [(32 * k, 0, 32 * k + 32, 32) for k in range(len(ids))]
        tracks = [
            Track(i, label, box, 0.95, True, True, 0, 0, 0, box)
            for i, box in zip(ids, boxes, strict=True)
        ]
        memory.update(t, np.zeros((32, 32 * len(ids), 3), np.uint8), tracks, True)
    return memory


def lookup(store, now, ids=(1,), t=120, matches=()):
    cache = store.view_cache
    with cache.synchronize(now):
        return cache.search(list(ids), QUERY, t, now, list(matches))


def test_cache_reuse_and_forget():
    with closing(Episodes(None, create=True)) as store:
        m = seed(store)
        cache = store.view_cache
        now = time()
        assert lookup(store, now, t=32) is None
        assert lookup(store, now, t=7200) == (1, 1, 1, 3)
        assert lookup(store, now, t=7201) is None
        assert (cache.reads, cache.hits, cache.misses) == (1, 2, 1)
        m.update(4, IMAGE, [], False)
        assert cache.slots
        # Another color, so it is a second object.
        m.update(5, IMAGE + 255, [Track(2, "cup", BOX, 0.95, True, True, 0, 0, 0, BOX)], True)
        assert lookup(store, time(), (1, 2)) is not None
        store.forget(1)
        assert 1 not in cache.slots
        assert lookup(store, time()) is None
    assert not cache.slots and not cache.bank.any()


def test_enrollment_invalidates_and_expiry_reloads():
    with closing(Episodes(None, create=True)) as store:
        m = seed(store)
        assert lookup(store, time())
        m.update(3, IMAGE, [Track(1, "cup", BOX, 0.95, True, True, 0, 0, 0, BOX)], True)
        assert not store.view_cache.slots
        now = time()
        with store.db:
            store.db.execute("UPDATE identity_views SET expires=? WHERE slot=0", (now + 1,))
        assert lookup(store, now) == (1, 1, 1, 4)
        assert lookup(store, now + 1) == (1, 1, 1, 3)
        assert lookup(store, now) == (1, 1, 1, 4)
        store.purge(now + CFG.retention_hours * 3600 + 5)
        assert not store.view_cache.bank.any()


def test_external_delete_restart_and_rollback(tmp_path):
    p = tmp_path / "test.sqlite"
    with closing(Episodes(p, create=True)) as store:
        seed(store)
    with closing(Episodes(p)) as store:
        ObjectMemory(store, CFG)
        now = time() + 120
        cache = store.view_cache
        with pytest.raises(RuntimeError), cache.synchronize(now), store.db:
            assert cache.search([1], QUERY, 0, now, [])
            store.db.execute("DELETE FROM identity_views")
            raise RuntimeError
        assert not cache.slots and not cache.bank.any()
        assert lookup(store, now, t=0)
        with closing(Episodes(p)) as other, other.db:
            other.db.execute("DELETE FROM identity_views")
        assert lookup(store, now, t=0) is None
        assert not cache.bank.any()


@pytest.mark.parametrize(
    "top,second,rival",
    [
        (0.96, 0.95, 0.83),
        (0.96001, 0.94, 0.838),
        (0.96001, 0.94001, 0.84),
        (0.96001, 0.94001, 0.84002),
        (1, 0.99, 0.87999),
        (1, 0.99, 0.88001),
        (1, 0.99, 0.99),
    ],
)
def test_scalar_parity_at_boundaries(top, second, rival):
    with closing(Episodes(None, create=True)) as store:
        m = seed(store, ids=(1, 2))
        with store.db:
            for oid, values in enumerate(((top, second, 0.01), (rival, 0.4, 0.3)), 1):
                for slot, value in enumerate(values):
                    v = QUERY.copy()
                    v[:2] = (value, np.sqrt(1 - value**2))
                    store.db.execute(
                        "UPDATE identity_views SET vector=? WHERE object_id=? AND slot=?",
                        (v.tobytes(), oid, slot),
                    )
        now = time()
        views = {i: m.enrollment.scores(i, QUERY, 120, now) for i in (1, 2)}
        expected = corroborated(views, [])
        assert lookup(store, now, (2, 1)) == ((*expected, 3) if expected else None)
        assert lookup(store, now, (1, 2), matches=[(0.95, 2)]) is None


def test_capacity_batches_and_eviction():
    with closing(Episodes(None, create=True)) as store:
        seed(store, replace(CFG, memory_capacity=513), ids=(1, 2))
        now = time()
        assert lookup(store, now, range(1, 514)) is None
        cache = store.view_cache
        assert cache.reads == 2 and cache.nbytes == 513 * 4248
        store.bound(replace(CFG, memory_capacity=1), {2})
        assert 1 not in cache.slots and 2 in cache.slots
        assert lookup(store, now, (2,)) == (2, 1, 1, 3)


def test_opt_in_and_people():
    with pytest.raises(ValueError, match="fast_retrieval"):
        settings("cpu", fast_retrieval=True)
    with pytest.raises(ValueError, match="fast_retrieval"):
        settings("cpu", robust_memory=True, long_reid_hours=2, fast_retrieval="yes")
    with closing(Episodes(None, create=True)) as store:
        seed(store, label="person")
        assert not store.db.execute("SELECT 1 FROM identity_views").fetchone()
        assert store.view_cache.nbytes == 0
        ObjectMemory(store, replace(CFG, fast_retrieval=False))
        assert store.view_cache is None
