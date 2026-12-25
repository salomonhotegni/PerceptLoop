"""Recognizing objects that return within a session."""

from contextlib import closing

import numpy as np
import pytest

from perceptloop.core import settings
from perceptloop.episodes import Episodes
from perceptloop.memory import ObjectMemory
from perceptloop.tracking import Track
from perceptloop.views import COUNT, Views, view

LEFT, RIGHT = (0, 0, 40, 40), (60, 0, 100, 40)
RED, BLUE, WHITE = (0, 0, 255), (255, 0, 0), (255, 255, 255)


def cup(tid, box=LEFT, score=0.9, misses=0):
    seen = None if misses else box
    return Track(tid, "cup", box, score, not misses, True, misses, 0.0, 2.0, seen)


def scene(*parts):
    """A gray image with colored boxes."""
    image = np.full((40, 100, 3), 128, np.uint8)
    for (x, y, r, b), color in parts:
        image[y:b, x:r] = color
    return image


@pytest.fixture
def memory():
    with closing(Episodes(None, create=True)) as store:
        yield ObjectMemory(store, settings("cpu"))


def test_an_object_returns_elsewhere_after_unsure_sightings(memory):
    memory.update(0, scene((LEFT, RED)), [cup(1)], True)
    memory.update(1, scene((LEFT, RED)), [cup(1, score=0.2)], True)
    memory.update(2, scene(), [], True)
    memory.update(12, scene((RIGHT, RED)), [cup(2, RIGHT, 0.4)], True)
    assert memory.links == {2: 1}
    assert memory.last_events[0]["kind"] == "reappeared"


def test_the_last_partial_view_does_not_replace_the_others(memory):
    whole = scene((LEFT, RED), ((0, 0, 40, 15), WHITE))
    for t in range(5):
        memory.update(t, whole, [cup(1)], True)
    strip = (0, 0, 10, 40)  # Mostly hidden behind something blue.
    memory.update(5, scene((LEFT, BLUE), ((0, 0, 3, 40), RED)), [cup(1, strip)], True)
    memory.update(6, scene(), [], True)
    memory.update(15, whole, [cup(2)], True)
    assert memory.links == {2: 1}


def test_another_look_is_another_object(memory):
    memory.update(0, scene((LEFT, RED)), [cup(1)], True)
    memory.update(1, scene(), [], True)
    memory.update(1.5, scene((LEFT, BLUE)), [cup(2)], True)
    assert memory.links == {2: 2}


@pytest.mark.parametrize("t,joined", [(1.5, True), (5, False), (45, False)])
def test_a_changed_look_is_accepted_only_after_a_short_absence(memory, t, joined):
    memory.update(0, scene((LEFT, RED)), [cup(1)], True)
    memory.update(1, scene(), [], True)
    memory.update(t, scene((LEFT, RED), ((0, 0, 14, 40), WHITE)), [cup(2)], True)
    assert (memory.links[2] == 1) == joined


@pytest.mark.parametrize("misses,joined", [(1, False), (2, True)])
def test_a_new_track_takes_over_from_one_that_lost_sight(memory, misses, joined):
    memory.update(0, scene((LEFT, RED)), [cup(1)], True)
    image = scene((RIGHT, RED))
    memory.update(0.2, image, [cup(1, misses=misses), cup(2, RIGHT)], True)
    assert memory.links == ({2: 1} if joined else {1: 1, 2: 2})
    assert memory.events["handovers"] == joined
    # If the first track finds another object after all, that one gets a new identity.
    memory.update(0.4, scene((LEFT, RED), (RIGHT, RED)), [cup(1), cup(2, RIGHT)], True)
    assert len(set(memory.links.values())) == 2


def test_no_guess_between_objects_that_were_seen_together(memory):
    both = scene((LEFT, RED), (RIGHT, RED))
    memory.update(0, both, [cup(1), cup(2, RIGHT)], True)
    memory.update(1, scene(), [], True)
    memory.update(2, scene((LEFT, RED)), [cup(3)], True)
    assert memory.links[3] == 3 and memory.last_events[0]["kind"] == "uncertain"


def test_equally_similar_identities_never_seen_together_are_one_object(memory):
    memory.update(0, scene((LEFT, RED)), [cup(1)], True)
    memory.update(1, scene(), [], True)
    memory.update(40, scene((LEFT, RED)), [cup(2)], True)  # Too late for the first identity.
    memory.update(41, scene(), [], True)
    memory.store.db.execute("UPDATE objects SET source_s=39 WHERE id=1")
    memory.update(42, scene((LEFT, RED)), [cup(3)], True)
    assert memory.links[3] in (1, 2)


@pytest.mark.parametrize("options", [dict(gallery_size=2), dict(appearance="adaptive")])
def test_other_appearance_options_keep_their_own_matching(options):
    with closing(Episodes(None, create=True)) as store:
        assert ObjectMemory(store, settings("cpu", **options)).views is None


def test_a_view_matches_itself():
    noise = np.random.default_rng(0).integers(0, 256, (32, 32, 3), np.uint8)
    for patch in (noise, np.full_like(noise, 200), np.zeros_like(noise)):
        v = view(patch)
        assert v.shape == (240,) and float(v @ v) == pytest.approx(1)


def test_views_are_bounded_and_spread_over_time():
    views = Views()
    for i in range(1000):
        views.learn(1, np.array([i], "<f4"))
    kept = [int(v[0]) for v in views.kept[1]]
    assert COUNT / 2 <= len(kept) <= COUNT
    assert kept[0] == 0 and kept[-1] >= 900 and len(set(np.diff(kept))) == 1


def test_unsure_views_give_way_and_forgotten_objects_leave_nothing():
    views = Views()
    views.learn(1, np.array([1, 0], "<f4"), sure=False)
    views.learn(1, np.array([0, 1], "<f4"))
    views.learn(1, np.array([1, 0], "<f4"), sure=False)
    assert views.score(1, np.array([1, 0], "<f4")) == 0
    views.learn(2, np.array([1, 0], "<f4"), sure=False)
    views.meet({1, 2})
    assert views.together(1, 2)
    views.keep({2})
    assert 1 not in views and not views.together(2, 1)
    views.keep(set())
    assert not views.kept and not views.steps and not views.weak and not views.met
