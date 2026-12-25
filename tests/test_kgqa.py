import math

import pytest
import torch

from kgqa.cross_attention import RelationSelector
from kgqa.executor import BeamExecutor
from kgqa.kg import KnowledgeGraph
from kgqa.losses import contrastive_loss, triplet_loss
from kgqa.metrics import bootstrap_ci, hits, mcnemar
from kgqa.scoring import PathEvidence, final_score, noisy_or, rank_answers
from kgqa.sparql import relation_path

ENTITIES = ["inception", "nolan", "london", "uk", "tenet"]
RELATIONS = ["directed_by", "born_in", "located_in", "directed"]


def one_hot_kg(triples, believed):
    """Graph whose ComplEx scores are high exactly for the ``believed`` triples."""
    n, m = len(ENTITIES), len(RELATIONS)
    # one real dimension per (head, relation) pair: head*relation selects it
    dim = n * m
    E, R = torch.zeros(n, 2 * (dim + dim)), torch.zeros(m, 2 * (dim + dim))
    for h in range(n):
        for r in range(m):
            E[h, h * m + r] = 1.0
            R[r, h * m + r] = 1.0
    # tails are matched through the imaginary half: Im(h * r) . Im(t)
    half = 2 * dim
    for h in range(n):
        for r in range(m):
            R[r, half + h * m + r] = 1.0
    for h, r, t, strength in believed:
        E[t, half + h * m + r] = strength
    # a tail's imaginary part must not change what it predicts as a head
    R[:, dim:half] = 0
    return KnowledgeGraph(ENTITIES, RELATIONS, triples, E, R, device="cpu")


def test_path_follows_observed_edges():
    kg = one_hot_kg([(0, 0, 1), (1, 1, 2)], [])
    ranked = BeamExecutor(kg, beam=3).run([(0, ["directed_by", "born_in"])])[0]
    assert ENTITIES[ranked[0].entity] == "london"
    assert ranked[0].score == 1.0


def test_missing_edge_is_bridged_by_link_prediction():
    kg = one_hot_kg([(0, 0, 1)], [(1, 1, 2, 12.0)])  # nolan-born_in-london is not in the graph
    ranked = BeamExecutor(kg, beam=3).run([(0, ["directed_by", "born_in"])])[0]
    assert ENTITIES[ranked[0].entity] == "london"
    assert 0.9 < ranked[0].score < 1.0


def test_observed_only_does_not_bridge_missing_edges():
    kg = one_hot_kg([(0, 0, 1)], [(1, 1, 2, 12.0)])
    assert BeamExecutor(kg, beam=3, predict_missing=False).run([(0, ["directed_by", "born_in"])])[0] == []


def test_link_policy_orders_tied_edges_by_embedding_score():
    kg = one_hot_kg([(1, 3, 0), (1, 3, 4)], [(1, 3, 4, 3.0)])  # nolan directed both films
    assert BeamExecutor(kg, ties="link").run([(1, ["directed"])])[0][0].entity == 4
    assert BeamExecutor(kg, ties="index").run([(1, ["directed"])])[0][0].entity == 0
    firsts = {BeamExecutor(kg, ties="random", seed=s).run([(1, ["directed"])])[0][0].entity
              for s in range(20)}
    assert firsts == {0, 4}


def test_topic_entity_is_never_an_answer():
    kg = one_hot_kg([(0, 0, 1), (1, 3, 0)], [])
    ranked = BeamExecutor(kg).run([(0, ["directed_by", "directed"])])[0]
    assert 0 not in [c.entity for c in ranked]


def test_graph_lookups():
    kg = one_hot_kg([(1, 3, 4), (1, 3, 0), (1, 3, 4), (1, 1, 2), (0, 0, 1)], [])
    assert kg.tails(1, 3) == [0, 4]
    assert kg.tails(4, 0) == []
    assert kg.out_relations(1) == [1, 3]
    assert kg.out_relations(4) == []


def test_unknown_relation_and_empty_path_give_none():
    kg = one_hot_kg([(0, 0, 1)], [])
    assert BeamExecutor(kg).run([(0, ["nope"]), (0, [])]) == [None, None]


def test_scoring_matches_the_formulas():
    e = PathEvidence(entity=1, path_score=0.5, entity_score=0.8, similarity=0.6)
    assert final_score(e, 1.0) == pytest.approx(0.4)
    assert final_score(e, 0.7) == pytest.approx(0.7 * 0.4 + 0.3 * 0.6)
    assert noisy_or([0.5, 0.5]) == pytest.approx(0.75)


def test_noisy_or_rewards_agreement_between_paths():
    evidence = [PathEvidence(1, 0.5, 1.0), PathEvidence(2, 0.4, 1.0), PathEvidence(2, 0.4, 1.0)]
    assert rank_answers(evidence, aggregate="max")[0] == 1
    assert rank_answers(evidence, aggregate="noisy_or")[0] == 2


def test_losses():
    a, b = torch.tensor([[0.0, 0.0]]), torch.tensor([[3.0, 4.0]])
    assert contrastive_loss(a, b, torch.tensor([1])).item() == pytest.approx(12.5, abs=1e-3)
    assert contrastive_loss(a, b, torch.tensor([0])).item() == 0.0
    assert triplet_loss(a, b, a, margin=1.0).item() == 0.0
    assert triplet_loss(b, a, a, margin=1.0).item() == pytest.approx(6.0, abs=1e-3)


def test_selector_ignores_padding():
    logits = RelationSelector(8, 4, hidden=16).eval()(
        torch.randn(2, 8), torch.randn(2, 5, 4), torch.tensor([[1, 1, 0, 0, 0], [1, 1, 1, 1, 1]]).bool())
    assert logits.shape == (2, 5)
    assert torch.isinf(logits[0, 2:]).all() and torch.isfinite(logits[1]).all()


def test_sparql_one_hop():
    q = """PREFIX ns: <http://rdf.freebase.com/ns/> SELECT DISTINCT ?x WHERE {
    FILTER (?x != ns:m.03_r3) FILTER (!isLiteral(?x) || lang(?x) = '' || langMatches(lang(?x), 'en'))
    ns:m.03_r3 ns:location.country.languages_spoken ?x . }"""
    assert relation_path(q) == ["location.country.languages_spoken"]


def test_sparql_two_hops_with_constraint_comment_and_shorthand():
    q = """SELECT DISTINCT ?x WHERE {
    ns:m.1 ns:film.actor.film ?y . # an actor
    ?y ns:film.performance.character ?x ; ns:film.performance.film ns:m.2 . }"""
    assert relation_path(q) == ["film.actor.film", "film.performance.character"]


def test_sparql_without_a_path():
    assert relation_path("SELECT ?x WHERE { ns:m.1 ns:a.b ?y . }") == []
    assert relation_path("not sparql") == []


def test_metrics():
    assert hits([["a", "b"], ["c"]], [{"b"}, {"d"}], 1) == [False, False]
    assert hits([["a", "b"], ["c"]], [{"b"}, {"d"}], 2) == [True, False]
    low, high = bootstrap_ci([True] * 50 + [False] * 50)
    assert 0.35 < low < 0.5 < high < 0.65
    only_a, only_b, p = mcnemar([True] * 10, [False] * 10)
    assert (only_a, only_b) == (10, 0) and p == pytest.approx(2 * 0.5 ** 10)
    assert math.isclose(mcnemar([True], [True])[2], 1.0)


def test_enumerate_paths_lists_one_and_two_hop_paths():
    from kgqa.candidates import enumerate_paths

    kg = one_hot_kg([(0, 0, 1), (1, 1, 2), (2, 2, 3)], [])
    assert enumerate_paths(kg, 0) == [("directed_by",), ("directed_by", "born_in")]


def test_merge_candidates_keeps_proposals_missing_from_the_graph():
    from kgqa.candidates import merge_candidates
    from kgqa.data import ScoredPath

    grounded = [("directed_by",)]
    bart = [ScoredPath(("directed_by", "born_in"), 0.7), ScoredPath(("unknown",), 0.3)]
    candidates, priors = merge_candidates(grounded, [bart, []], set(RELATIONS))
    assert candidates == [("directed_by",), ("directed_by", "born_in")]
    assert priors["0"] == {("directed_by", "born_in"): 0.7} and priors["1"] == {}


def test_reranker_learns_to_prefer_the_gold_path():
    pytest.importorskip("transformers")
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

    from kgqa.reranker import PathReranker

    import tempfile
    from pathlib import Path

    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "who", "directed", "by", "born", "in", "film",
             "people", "person", "place", "of", "birth", "director"]
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "vocab.txt").write_text("\n".join(words))
        BertTokenizerFast(str(Path(tmp) / "vocab.txt")).save_pretrained(tmp)
        config = BertConfig(vocab_size=len(words), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                            intermediate_size=32, num_labels=1)
        torch.manual_seed(0)
        BertForSequenceClassification(config).save_pretrained(tmp)
        reranker = PathReranker(tmp)
    gold, other = ("film.film.directed_by",), ("people.person.place_of_birth",)
    groups = [("who directed it", [gold], [other])] * 16 + [("where was he born", [other], [gold])] * 16
    reranker.fit(groups, epochs=8, negatives=1, questions_per_step=4, lr=3e-3, log=lambda m: None)
    a, b = reranker.score("who directed it", [gold, other])
    assert a > b


def test_reach_follows_observed_edges_only():
    from kgqa.candidates import reach

    kg = one_hot_kg([(0, 0, 1), (1, 1, 2)], [(1, 1, 3, 12.0)])
    assert reach(kg, 0, ("directed_by", "born_in")) == {2}
    assert reach(kg, 0, ("born_in",)) == set()


def inverse_kg():
    """Directors and films stored in both directions, with one direction missing for tenet."""
    entities = [f"film{i}" for i in range(8)] + [f"director{i}" for i in range(8)] + ["tenet", "nolan"]
    relations = ["directed_by", "directed"]
    triples = []
    for i in range(8):
        triples += [(i, 0, 8 + i), (8 + i, 1, i)]
    triples.append((17, 1, 16))  # nolan directed tenet, but tenet-directed_by-nolan is missing
    dim = 4
    E, R = torch.zeros(len(entities), 2 * dim), torch.zeros(len(relations), 2 * dim)
    return KnowledgeGraph(entities, relations, triples, E, R, device="cpu")


def test_rules_learn_inverse_relations_and_complete_missing_edges():
    from kgqa.completion import RuleCompleter
    kg = inverse_kg()
    completer = RuleCompleter(kg, min_support=3)
    rule = completer.rules[0][0]
    assert (rule.body, rule.inverse, rule.confidence) == (1, True, 1.0)
    assert completer.infer(16, 0) == {17: 1.0}
    assert 0 in completer.inferred_relations(16)


def test_executor_marks_answers_that_needed_an_inferred_edge():
    from kgqa.completion import RuleCompleter
    from kgqa.executor import INFERRED, OBSERVED
    kg = inverse_kg()
    executor = BeamExecutor(kg, beam=3, predict_missing=False, completer=RuleCompleter(kg, min_support=3))
    tenet, film = executor.run([(16, ["directed_by"]), (0, ["directed_by"])])
    assert (kg.entities[tenet[0].entity], tenet[0].kind) == ("nolan", INFERRED)
    assert (kg.entities[film[0].entity], film[0].kind) == ("director0", OBSERVED)
    assert BeamExecutor(kg, beam=3, predict_missing=False).run([(16, ["directed_by"])])[0] == []


def test_enumerate_paths_with_rules_adds_inferred_first_hops():
    from kgqa.candidates import enumerate_paths
    from kgqa.completion import RuleCompleter
    kg = inverse_kg()
    assert ("directed_by",) not in enumerate_paths(kg, 16)
    assert ("directed_by",) in enumerate_paths(kg, 16, completer=RuleCompleter(kg, min_support=3))


def test_metaqa_index_adds_inverses_and_half_splits():
    from kgqa.metaqa import INVERSE, half_edges, half_kb, index, verbalise

    facts = [(f"film{i}", "directed_by", f"person{i % 7}") for i in range(400)]
    entities, relations, triples = index(facts)
    assert relations == ["directed_by", "directed_by" + INVERSE]
    assert len(triples) == 2 * len(facts)

    kept = half_kb(facts, seed=0)
    assert 150 < len(kept) < 250
    _, _, t = index(kept, entities)
    assert len(t) == 2 * len(kept)  # a kept fact keeps both directions

    edges = half_edges(facts, seed=0)
    _, _, t = index(edges, entities)
    assert len(t) == len(edges)  # one triple per kept direction
    forward = {(s, o) for s, _, o, f in edges if f}
    backward = {(s, o) for s, _, o, f in edges if not f}
    assert forward - backward and backward - forward  # directions are dropped independently

    assert verbalise(["directed_by" + INVERSE, "starred_actors"]) == "is directed by of , then starred actors"


def _script(name):
    import importlib
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module(name)


def test_incomplete_graph_drops_every_edge_between_a_pair_and_ignores_embeddings():
    ikg = _script("evaluate_ikg")
    # inception-directed_by-nolan and nolan-directed-inception link the same pair; nolan-born_in-london stays
    kg = one_hot_kg([(0, 0, 1), (1, 3, 0), (1, 1, 2)], [(0, 0, 1, 12.0)])
    reduced, removed = ikg.incomplete(kg, {(0, 1), (1, 0)})
    assert removed == 2
    assert reduced.tails(0, 0) == [] and reduced.tails(1, 3) == [] and reduced.tails(1, 1) == [2]
    assert kg.tails(0, 0) == [1]  # the full graph is untouched
    assert float(reduced.tail_probabilities([0], [0]).abs().sum()) == 0.0
    ranked = BeamExecutor(reduced, beam=3, predict_missing=False).run([(0, ["directed_by"])])[0]
    assert ranked == []


def test_llm_answers_are_parsed_and_matched_by_name():
    llm = _script("llm_answer")
    scoring = _script("evaluate_llm_answers")
    assert llm.parse("1. The Beatles\n- Paul McCartney.\nthe beatles\n") == ["The Beatles", "Paul McCartney"]
    assert llm.parse("<think>hmm</think>\nLondon") == ["London"]
    assert scoring.exact("the Beatles", ["The Beatles"]) and not scoring.exact("Beatles band", ["The Beatles"])
    assert scoring.lenient("Jamaican English language", ["Jamaican English"])
    assert not scoring.lenient("Englishman", ["English"])  # whole words only
    assert scoring.exact("Pelé", ["Pele"])
