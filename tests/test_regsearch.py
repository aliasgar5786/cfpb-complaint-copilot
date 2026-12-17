from copilot.regsearch.answer import Claim, answer, check_citation
from copilot.regsearch.index import RegChunk, RegIndex

TXT = {
    "b-1": "(1) Timely notice given. If the consumer notifies the financial institution within two business days "
           "after learning of the loss or theft of the access device, the consumer's liability shall not exceed "
           "the lesser of $50 or the amount of unauthorized transfers.",
    "b-2": "(2) Timely notice not given. If the consumer fails to notify the financial institution within two "
           "business days, the consumer's liability shall not exceed the lesser of $500 or the sum of transfers.",
    "c": "(c) Debt collectors may not call more than seven times within seven consecutive days about a debt.",
}


def chunks():
    return [RegChunk(f"1005-6-{k}", "Regulation E", "1005", "6", "Liability for unauthorized transfers", k,
                     "12 CFR 1005.6" + "".join(f"({x})" for x in k.split("-")), "rule", v) for k, v in TXT.items()]


def test_bm25_and_hybrid_find_the_paragraph():
    ix = RegIndex(chunks(), dense="lsa")
    for mode in ("bm25", "dense", "hybrid"):
        assert ix.search("how many calls in seven days can a collector make", k=1, mode=mode)[0].chunk.label == "c"


def test_citation_check_blocks_near_miss_and_wrong_number():
    t = TXT["b-1"]
    ok = check_citation(Claim("the consumer's liability shall not exceed the lesser of $50 or the amount of "
                              "unauthorized transfers", "1005-6-b-1"), t, {"1005-6-b-1"})
    assert ok.ok
    bad_num = check_citation(Claim("the consumer's liability shall not exceed $500", "1005-6-b-1"), t, {"1005-6-b-1"})
    assert not bad_num.ok and "500" in bad_num.why
    off = check_citation(Claim("Debt collectors may not call more than seven times", "1005-6-b-1"), t, {"1005-6-b-1"})
    assert not off.ok
    unretrieved = check_citation(Claim("liability shall not exceed $50", "1005-6-b-1"), t, set())
    assert not unretrieved.ok


def test_answer_cites_retrieved_paragraphs_only():
    ix = RegIndex(chunks(), dense="lsa")
    a = answer(ix, "customer reported stolen card within two business days, max liability?", rerank=False)
    assert not a.declined and a.claims
    assert all(c.ok and c.cite in a.retrieved for c in a.claims)
    assert "12 CFR 1005.6(b)(1)" in a.render(ix)  # the $50 paragraph is cited (the $500 one may be too)
