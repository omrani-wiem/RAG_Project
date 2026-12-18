from hybrid_rag.retrieval.fusion import rrf
from hybrid_rag.retrieval.router import classify
from hybrid_rag.retrieval.types import Hit


def hits(channel, ids):
    return [Hit(i, 1.0, channel) for i in ids]


def test_rrf_rewards_agreement_between_channels():
    fused = rrf({"lexical": hits("lexical", [1, 2, 3]), "dense": hits("dense", [2, 1, 4])}, k=60)
    assert [c.chunk_id for c in fused][:2] in ([1, 2], [2, 1])
    assert fused[-1].chunk_id in (3, 4)
    assert fused[0].channels.keys() == {"lexical", "dense"}


def test_rrf_weights_and_zero_weight_channel():
    fused = rrf({"lexical": hits("lexical", [1]), "dense": hits("dense", [2])}, weights={"lexical": 0.0})
    assert [c.chunk_id for c in fused] == [2]


def test_rrf_source_boost_prevents_code_domination():
    channel_hits = {"structural": hits("structural", [1]), "dense": hits("dense", [2])}
    types = {1: "code", 2: "doc"}
    no_boost = rrf(channel_hits, source_types=types)
    boosted = rrf(channel_hits, source_types=types, source_boost={"code": 0.5})
    assert boosted[0].chunk_id == 2
    assert {c.chunk_id for c in no_boost} == {1, 2}


def test_router_classification():
    assert classify("reciprocal_rank_fusion function").qtype == "code"
    assert classify("quelle décision en réunion ?").qtype == "meeting"
    assert classify("who owns HNSW tuning?").qtype == "relational"
    assert classify("comment fonctionne la sécurité ?").lang == "fr"
    assert classify("كيف يتم تصفية المستندات").lang == "ar"
