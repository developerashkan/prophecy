import json

import sva.listening.persian_tts as lt


def test_score_unblinds_and_ranks(tmp_path, monkeypatch):
    monkeypatch.setattr(lt, "OUT", tmp_path)
    key = {
        "s1-a": {"voice": "mana", "sentence": "s1"},
        "s1-b": {"voice": "amir", "sentence": "s1"},
        "s2-a": {"voice": "mana", "sentence": "s2"},
        "s2-b": {"voice": "amir", "sentence": "s2"},
    }
    (tmp_path / "key.json").write_text(json.dumps(key), encoding="utf-8")
    (tmp_path / "speed.json").write_text(
        json.dumps({"mana": {"ttfa_p50_s": 0.38, "rtf_p50": 0.14}, "amir": {"ttfa_p50_s": 0.36, "rtf_p50": 0.13}}),
        encoding="utf-8",
    )
    r1 = {"who": "a", "native": "yes", "ratings": {"s1-a": 5, "s1-b": 3, "s2-a": 4, "s2-b": 2},
          "best": {"s1": "s1-a", "s2": "s2-a"}, "rated": 4}
    r2 = {"who": "b", "native": "yes", "ratings": {"s1-a": 4, "s1-b": 4, "s2-a": 4, "s2-b": 3, "bogus": 1},
          "best": {"s1": "s1-b"}, "rated": 4}
    f1, f2 = tmp_path / "r1.json", tmp_path / "r2.json"
    f1.write_text(json.dumps(r1), encoding="utf-8")
    f2.write_text(json.dumps(r2), encoding="utf-8")

    report = lt.score([str(f1), str(f2)])
    ranking = report["ranking"]
    assert [r["voice"] for r in ranking] == ["mana", "amir"]
    assert ranking[0]["mos"] == 4.25 and ranking[0]["n"] == 4 and ranking[0]["best_picks"] == 2
    assert ranking[1]["mos"] == 3.0 and ranking[1]["best_picks"] == 1
    assert ranking[0]["ttfa_ms"] == 380
    assert report["per_sentence"]["s1"]["mana"] == 4.5
