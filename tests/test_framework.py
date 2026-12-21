from uae_ct_rag.framework import FRAMEWORK, LABELS, tag_factors


def test_penalty_text_tags_d3():
    assert "D3" in tag_factors(["A penalty of AED 10,000 applies for late registration."])


def test_bare_numbers_do_not_trigger_article_tags():
    # Years and page numbers used to match article numbers like "18" or "56".
    assert tag_factors(["Issued in 2018 on page 56."]) == []


def test_article_references_do_trigger():
    tags = tag_factors(["See Article 34 on arm's length pricing and Article 18."])
    assert {"B1", "B3"} <= set(tags)


def test_framework_matches_report():
    assert len(FRAMEWORK) == 9
    assert sum(f.tier == "Core" for f in FRAMEWORK) == 5
    assert {f.severity for f in FRAMEWORK} == {"Recoverable", "Compounding", "Irrecoverable"}
    assert set(LABELS) == {"A1", "A2", "B1", "B2", "B3", "C1", "C2", "D1", "D2", "D3"}
