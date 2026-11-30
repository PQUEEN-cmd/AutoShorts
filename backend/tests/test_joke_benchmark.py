import json
from types import SimpleNamespace

import pytest

from autoshorts import joke_benchmark as bench
from autoshorts import media


def span(start, end, kind="spoken"):
    return dict(start_s=start, end_s=end, kind=kind, note="")


def test_matching_prefers_two_hits_over_one_exact_match():
    # The first pick fits both jokes. Only the first joke can use the second pick.
    jokes = [span(0, 10), span(3, 13, "visual")]
    result = bench.score(jokes, [span(0, 10), span(0, 5)])
    assert [r["rank"] for r in result["details"]] == [2, 1]
    assert result["details"][0]["end_delta_s"] == -5
    assert result["details"][1]["start_delta_s"] == -3
    assert result["hits"] == 2


def test_top_five_one_to_one_misses_and_empty_cases():
    jokes = [span(0, 10), span(1, 10), span(50, 60, "silent")]
    picks = [span(1, 10), *[span(i, i + 2) for i in (16, 20, 25, 30)], span(50, 60)]
    result = bench.score(jokes, picks)
    assert (result["hits"], result["returned"], result["labelled"]) == (1, 5, 3)
    assert result["details"][2]["result"] == "miss"
    assert [p["rank"] for p in result["unmatched_ai"]] == [2, 3, 4, 5]
    assert bench.score(jokes, [])["labelled"] == 3
    assert bench.score([], picks)["hits"] == 0


@pytest.fixture
def kit(tmp_path, monkeypatch):
    monkeypatch.setattr(media, "probe", lambda _: SimpleNamespace(width=100, has_audio=True, duration=60))
    inputs = []
    for day in ("2026-02-04", "2026-01-03", "2026-02-01"):
        path = tmp_path / f"{day}.mp4"
        path.write_bytes(day.encode())
        inputs.append((day, path))
    dest = tmp_path / "kit"
    bench.initialize(dest, inputs)
    return dest, inputs


def test_requires_distinct_days_and_distinct_content(kit, tmp_path):
    _, inputs = kit
    with pytest.raises(ValueError, match="dates"):
        bench.initialize(tmp_path / "bad", [inputs[0], inputs[1], inputs[1]])
    with pytest.raises(ValueError, match="identical"):
        bench.initialize(tmp_path / "bad", [inputs[0], inputs[1], (inputs[2][0], inputs[1][1])])
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize("row", ["", "nan,3,visual,", "1,61,mixed,", "1,1,silent,", "1,4,other,",
                                 ",,none,\n1,4,spoken,", "2,5,visual,\n2,5,mixed,", "1,5,visual,a,b"])
def test_rejects_incomplete_or_invalid_annotations(tmp_path, row):
    sheet = tmp_path / "notes.csv"
    sheet.write_text("start_s,end_s,kind,note\n" + row, encoding="utf-8-sig")
    with pytest.raises(ValueError):
        bench.read_jokes(sheet, 60)


@pytest.mark.parametrize("enabled", [False, True])
def test_seal_is_immutable_and_holdout_uses_only_its_own_source(kit, tmp_path, monkeypatch, enabled):
    folder, inputs = kit
    with pytest.raises(ValueError, match="unfinished"):
        bench.seal(folder)
    for sheet in folder.glob("*.csv"):
        with sheet.open("a", encoding="utf-8") as stream:
            print("1,6,visual,ล้มตอนหันกลับ" if sheet.stem != "2026-02-04" else ",,none,", file=stream)
    locked = bench.seal(folder)
    with pytest.raises(FileExistsError):
        bench.seal(folder)
    (folder / "2026-02-04.csv").write_text("edited after seal")
    inputs[1][1].write_bytes(b"changed development file")
    with pytest.raises(ValueError, match="changed"):
        bench.run_split(folder, tmp_path / "before", tmp_path, "eco", "dev")
    called = []

    class Worker:
        def __init__(self, target, args, kwargs):
            source, _, profile, dest, _ = args
            assert kwargs == {"selection_only": True, "visual_scan": enabled}
            called.append(source)
            bench.write_json(dest / f"{profile}.json", dict(top_five=[], status="ready", wall_s=1, studio_version="test",
                                                        performance={"stages": []}, visual_scan_enabled=enabled))
            self.exitcode = 0

        def start(self):
            pass

        def join(self):
            pass

    monkeypatch.setattr(bench.mp, "get_context", lambda _: SimpleNamespace(Process=Worker))
    report = bench.run_split(folder, tmp_path / "after", tmp_path, "eco", "holdout", enabled)
    assert report["dataset_sha256"] == locked
    assert called == [inputs[0][1]]
    assert report["recall_at_5"] is None
    assert report["labelled"] == 0
    assert report["visual_scan_enabled"] is enabled
    assert report["fp_per_negative_hour"] == 0
    assert "2026-02-01" not in json.dumps(report)
    with pytest.raises(ValueError, match="new run directory"):
        bench.run_split(folder, tmp_path / "after", tmp_path, "eco", "holdout", enabled)
    lock = bench.read_json(folder / "reference.json")
    lock["recordings"][0]["jokes"] = []
    bench.write_json(folder / "reference.json", lock)
    with pytest.raises(ValueError, match="sealed reference"):
        bench.run_split(folder, tmp_path / "altered", tmp_path, "eco", "holdout")
