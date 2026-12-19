from kgqa.data import ScoredPath, load_paths, load_test, save_paths


def test_load_test_handles_missing_answers(tmp_path):
    f = tmp_path / "test.txt"
    f.write_text("who directed inception [m.1]\tm.2|m.3\tfilm.film.directed_by\nwho won [m.4]\n")
    a, b = load_test(f)
    assert (a.text, a.topic, a.answers) == ("who directed inception", "m.1", {"m.2", "m.3"})
    assert b.topic == "m.4" and b.answers == set()


def test_paths_round_trip(tmp_path):
    paths = [[ScoredPath(("a.b", "c.d"), 0.75)], []]
    save_paths(tmp_path / "p.jsonl", paths)
    assert load_paths(tmp_path / "p.jsonl") == paths
