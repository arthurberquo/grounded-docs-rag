from evaluation.dataset import contains_evidence, load_questions
from grounded_docs.corpus import clean_mdx, load_sections, split_sections


def test_layout_is_removed_and_title_is_read():
    raw = (
        '---\ntitle: "Page"\n---\nimport { Aside } from "x";\n\n'
        '<Aside type="note">\nKeep me\n</Aside>\n'
    )
    assert clean_mdx(raw) == ("Page", "Keep me")


def test_comments_inside_code_are_not_headings():
    body = "intro\n\n## Real\n```python\n# comment\nx = 1\n```\n"
    assert [s.heading for s in split_sections("p", "Page", body)] == ["Page", "Real"]


def test_every_evidence_passage_exists_in_the_docs():
    texts = [s.text for s in load_sections()]
    missing = [
        (q.question, passage)
        for q in load_questions()
        for passage in q.evidence
        if not any(
            contains_evidence(t, q.model_copy(update={"evidence": [passage]})) for t in texts
        )
    ]
    assert not missing
