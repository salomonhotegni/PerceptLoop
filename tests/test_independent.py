from types import SimpleNamespace

import pytest

from perceptloop.tracking import Track


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    import independent
    import independent_report

    return independent, independent_report


def test_split_checks_names_and_hashes(study):
    runner, _ = study
    seq = SimpleNamespace(digest="abc")
    runner.check_split({"new": seq}, {"old"}, {"def"})
    for seqs, used, digests in [
        ({"old": seq}, {"old"}, set()),
        ({"new": seq}, set(), {"abc"}),
        ({"a": seq, "b": seq}, set(), set()),
    ]:
        with pytest.raises(ValueError, match="Overlapping"):
            runner.check_split(seqs, used, digests)


def test_disjoint_windows_and_full_pair_grid(study):
    runner, report = study
    reference, middle, end = runner.windows(52)
    assert len(set(reference + middle + end)) == 40
    with pytest.raises(ValueError):
        runner.windows(42)
    names = runner.TARGETS | runner.BOX_ONLY
    meta = dict(
        targets=runner.TARGETS,
        controlled_only=runner.BOX_ONLY,
        windows={n: runner.windows(52) for n in names},
        lengths=runner.LENGTHS,
    )
    assert len(report.expected(meta, "detector")) == 204
    assert len(report.expected(meta, "weak")) == 408
    assert len(report.expected(meta, "boxes")) == 408


def test_match_no_wrong_label_prediction_or_double_claim(study):
    runner, _ = study
    box = (1, 1, 25, 25)
    tracks = [
        Track(i, label, box, 0.9, obs, True, 0, 0, 0, box)
        for i, label, obs in [(1, "cat", True), (2, "dog", False), (3, "dog", True)]
    ]
    assert runner.match(tracks, {1: box, 2: box}, "dog") == {1: 3}
    assert not runner.match(tracks, {1: (30, 40, 50, 60)}, "dog")


def row(runner, ids, positive=True):
    def item(oid):
        return dict(oid=oid, matched=True, visible=True, waited=oid is None)

    return dict(
        reference="a/1",
        query="a/1" if positive else "a/2",
        start=41,
        frames=len(ids),
        label="dog",
        **runner.score([item(8), item(1), item(None)], [item(i) for i in ids], positive),
    )


def test_unsupported_is_neither_a_match_nor_a_correct_rejection(study):
    runner, report = study
    lost = row(runner, [None, None], False)
    before = row(runner, [None, 3], False)
    c = report.compare([before], [lost])
    assert c["immediate"]["neg"] == 1 and not c["deferred"]["neg"]
    assert c["deferred"]["unsupported"] == {"unassigned": 1}
    assert c["deferred"]["median"] is None
    assert c["changes"][0]["lost"] and c["shared"] == 0


def test_first_link_and_later_false_link_are_separate(study):
    runner, report = study
    later = row(runner, [None, 2, 1], False)
    assert later["ever_same"] and not later["same"]
    assert later["delay_ms"] == pytest.approx(1000 / 24)
    cell = report.compare([row(runner, [2, 2, 2], False)], [later])
    assert cell["deferred"]["ever_false"] == 1
    assert "New false links" in report.decision([cell | dict(lane="detector")])["reasons"]


def test_rule_blocks_fewer_linked_frames_despite_more_returns(study):
    runner, report = study
    a, b = row(runner, [2, 2, 2]), row(runner, [None, None, 1])
    c = report.compare([a], [b]) | dict(lane="detector")
    assert c["median_delta"] == pytest.approx(2000 / 24, abs=0.0005)
    assert report.decision([c])["reasons"] == ["Reduced linked frame coverage"]
    assert (
        report.decision([report.compare([a], [row(runner, [1, 1, 1])]) | dict(lane="detector")])[
            "reasons"
        ]
        == []
    )


def test_unpaired_or_malformed_results_fail(study):
    runner, report = study
    a = row(runner, [1, 1])
    grid = {report.key(a)}
    report.validate([a], grid)
    with pytest.raises(ValueError):
        report.validate([a, a], grid)
    with pytest.raises(ValueError):
        report.validate([a | dict(linked=3)], grid)
    with pytest.raises(ValueError):
        report.compare([a], [a | dict(start=42)])
