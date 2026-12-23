from types import SimpleNamespace

import pytest

from grounded_docs.answer import DraftAnswer, GenerationError, answer_question
from grounded_docs.chunking import Chunk
from grounded_docs.citations import Claim

CHUNKS = [Chunk("b#0", "b", "Vacuum", "VACUUM keeps files for 7 days.")]
GOOD = Claim(text="Files are kept for 7 days", chunk_id="b#0", quote="keeps files for 7 days")
INVENTED = Claim(text="Files are kept for 90 days", chunk_id="b#0", quote="keeps files for 90 days")


class FakeClient:
    """Stands in for the Anthropic client and records the prompts it receives."""

    def __init__(self, *drafts: DraftAnswer | None, stop_reason: str = "end_turn") -> None:
        self.drafts, self.stop_reason, self.prompts = list(drafts), stop_reason, []
        self.messages = self

    def parse(self, **kwargs):
        self.prompts.append(kwargs["messages"][0]["content"])
        return SimpleNamespace(
            parsed_output=self.drafts.pop(0),
            stop_reason=self.stop_reason,
            usage=SimpleNamespace(input_tokens=10, output_tokens=5),
        )


def test_supported_answer_is_returned_at_once():
    answer = answer_question("q", CHUNKS, FakeClient(DraftAnswer(answerable=True, claims=[GOOD])))
    assert (answer.answerable, answer.claims, answer.attempts) == (True, [GOOD], 1)


def test_invented_quote_triggers_one_retry_that_names_it():
    client = FakeClient(
        DraftAnswer(answerable=True, claims=[INVENTED]), DraftAnswer(answerable=True, claims=[GOOD])
    )
    answer = answer_question("q", CHUNKS, client)
    assert (answer.claims, answer.attempts, answer.input_tokens) == ([GOOD], 2, 20)
    assert INVENTED.quote in client.prompts[1]


def test_answer_that_stays_invented_becomes_a_refusal():
    draft = DraftAnswer(answerable=True, claims=[INVENTED])
    answer = answer_question("q", CHUNKS, FakeClient(draft, draft))
    assert (answer.answerable, answer.claims, answer.rejected) == (False, [], [INVENTED])


def test_refusal_is_not_retried():
    answer = answer_question("q", CHUNKS, FakeClient(DraftAnswer(answerable=False, claims=[])))
    assert (answer.answerable, answer.attempts) == (False, 1)


def test_truncated_response_is_an_error():
    with pytest.raises(GenerationError, match="max_tokens"):
        answer_question("q", CHUNKS, FakeClient(None, stop_reason="max_tokens"))


def test_no_chunks_means_no_model_call():
    client = FakeClient()
    assert not answer_question("q", [], client).answerable
    assert client.prompts == []
