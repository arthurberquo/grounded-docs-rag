from grounded_docs.citations import Claim, verify_claims

SOURCES = {
    "a#0": "Set `delta.appendOnly` to\n  true to block deletes.",
    "b#0": "VACUUM keeps files for 7 days.",
}


def claim(chunk_id: str, quote: str) -> Claim:
    return Claim(text="statement", chunk_id=chunk_id, quote=quote)


def test_exact_quote_is_supported():
    good = claim("b#0", "keeps files for 7 days")
    check = verify_claims([good], SOURCES)
    assert (check.supported, check.rejected) == ([good], [])


def test_line_breaks_do_not_matter():
    assert verify_claims([claim("a#0", "to true to block")], SOURCES).supported


def test_changed_number_is_rejected():
    assert verify_claims([claim("b#0", "keeps files for 30 days")], SOURCES).rejected


def test_real_quote_with_the_wrong_source_is_rejected():
    assert verify_claims([claim("a#0", "keeps files for 7 days")], SOURCES).rejected


def test_source_that_was_not_retrieved_is_rejected():
    assert verify_claims([claim("zzz#9", "keeps files for 7 days")], SOURCES).rejected


def test_blank_quote_is_rejected():
    assert len(verify_claims([claim("b#0", ""), claim("b#0", " \n ")], SOURCES).rejected) == 2


def test_case_matters_in_identifiers():
    assert verify_claims([claim("a#0", "delta.appendonly")], SOURCES).rejected


def test_order_is_kept():
    first, bad, last = claim("b#0", "VACUUM"), claim("b#0", "nope"), claim("a#0", "true")
    check = verify_claims([first, bad, last], SOURCES)
    assert (check.supported, check.rejected) == ([first, last], [bad])
