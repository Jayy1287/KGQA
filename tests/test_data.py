import pytest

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


def test_prepare_picks_the_id_files_that_match_the_checkpoint(tmp_path):
    import sys
    sys.path.insert(0, "scripts")
    from prepare_data import matching_ids

    (tmp_path / "entity_ids.del").write_text("0\tm.a\n1\tm.b\n")
    (tmp_path / "relation_ids.del").write_text("0\tr.x\n")
    (tmp_path / "entity_ids_full.del").write_text("0\tm.b\n1\tm.a\n2\tm.c\n")
    (tmp_path / "relation_ids_full.del").write_text("0\tr.x\n1\tr.y\n")
    assert matching_ids(tmp_path, "full", 3, 2)[1] == ["m.b", "m.a", "m.c"]
    assert matching_ids(tmp_path, "half", 2, 1)[1] == ["m.a", "m.b"]
    with pytest.raises(SystemExit):
        matching_ids(tmp_path, "full", 4, 2)
