"""Recognizing objects that return within a session."""

from contextlib import closing

import numpy as np
import pytest

from perceptloop.camera import Move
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


@pytest.mark.parametrize("t,joined", [(1.5, True), (25, True), (45, False)])
def test_a_changed_look_is_accepted_in_the_same_place(memory, t, joined):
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


@pytest.mark.parametrize("box,oid", [(LEFT, 1), (RIGHT, 2), ((30, 0, 70, 40), 3)])
def test_only_the_place_tells_twins_apart(memory, box, oid):
    both = scene((LEFT, RED), (RIGHT, RED))
    memory.update(0, both, [cup(1), cup(2, RIGHT)], True)
    memory.update(1, scene(), [], True)
    memory.update(2, scene((box, RED)), [cup(3, box)], True)
    assert memory.links[3] == oid
    assert memory.last_events[0]["kind"] == ("uncertain" if oid == 3 else "reappeared")


def test_a_place_moves_with_the_camera(memory):
    """The camera pans by 300 pixels while two twins are out of sight."""
    twins, after = [(0, 0, 40, 40), (300, 0, 340, 40)], (300, 0, 340, 40)
    for move, oid in ((None, 2), (Move(1, 0, 300, 0), 1)):
        with closing(Episodes(None, create=True)) as store:
            memory = ObjectMemory(store, settings("cpu"))
            start = street(*((box, 0) for box in twins))
            memory.update(0, start, [cup(i + 1, box) for i, box in enumerate(twins)], True)
            memory.update(1, street(), [], True)
            if move:
                memory.carry(move)
            memory.update(2, street((after, 0)), [cup(3, after)], True)
            assert memory.links[3] == oid


def street(*cups):
    """A wide image with one red cup per box, and a white strip over the given share of it."""
    image = np.full((80, 600, 3), 128, np.uint8)
    for (x, y, r, b), strip in cups:
        image[y:b, x:r] = RED
        image[y:b, x : x + round(strip * (r - x))] = WHITE
    return image


@pytest.mark.parametrize(
    "box,joined",
    [
        ((60, 0, 100, 40), True),  # 1.5 sizes away
        ((300, 0, 340, 40), False),  # 7.5 sizes away
    ],
)
def test_a_changed_look_must_be_near(memory, box, joined):
    memory.update(0, street((LEFT, 0)), [cup(1)], True)
    memory.update(1, street(), [], True)
    memory.update(1.5, street((box, 0.2)), [cup(2, box)], True)
    assert (memory.links[2] == 1) == joined


@pytest.mark.parametrize(
    "t,box,strip,alone,crowded",
    [
        (1.5, (30, 0, 70, 40), 0.2, True, True),  # A changed look at the same place.
        (1.5, (150, 0, 190, 40), 0.2, True, False),  # The same farther away.
        (9, (60, 0, 100, 40), 0, True, True),  # The same look later.
        (9, (500, 0, 540, 40), 0, True, False),  # The same look far away.
    ],
)
def test_a_match_must_be_clearer_among_many_objects(t, box, strip, alone, crowded):
    for crowd in (False, True):
        with closing(Episodes(None, create=True)) as store:
            memory = ObjectMemory(store, settings("cpu"))
            colors = (BLUE, (0, 255, 0), (0, 255, 255)) if crowd else ()
            places = [(200 + 100 * i, 0, 240 + 100 * i, 40) for i in range(len(colors))]
            others = [cup(10 + i, place) for i, place in enumerate(places)]

            def image(*cups, places=places, colors=colors):
                out = street(*cups)
                for (x, y, r, b), color in zip(places, colors, strict=True):
                    out[y:b, x:r] = color
                return out

            memory.update(0, image((LEFT, 0)), [cup(1), *others], True)
            memory.update(1, image(), others, True)
            first = next(e["object_id"] for e in memory.last_events if e["track_id"] == 1)
            memory.update(t, image((box, strip)), [cup(2, box), *others], True)
            assert (memory.links[2] == first) == (crowded if crowd else alone)


def test_an_object_that_looks_more_like_one_in_view_is_new(memory):
    other, new = (300, 0, 340, 40), (200, 0, 240, 40)
    memory.update(0, street((LEFT, 0.2), (other, 0.5)), [cup(1), cup(2, other)], True)
    memory.update(1, street((other, 0.5)), [cup(2, other)], True)
    image = street((other, 0.5), (new, 0.4))
    memory.update(5, image, [cup(2, other), cup(3, new)], True)
    assert memory.links[3] == 3


def test_a_match_must_beat_the_look_of_another_object_seen_alongside():
    views = Views()
    views.learn(1, np.array([1, 0], "<f4"))
    views.learn(2, np.array([0.8, 0.6], "<f4"))
    assert views.rival(1) == 0
    views.meet({1, 2, 3})
    assert views.rival(1) == pytest.approx(0.8)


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
