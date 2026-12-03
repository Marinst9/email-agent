"""Classifier output is schema-validated; when it never validates, the email waits for a human (fail closed)."""

from types import SimpleNamespace
from typing import Any, cast

import pytest
from anthropic import AsyncAnthropic
from anthropic.types import Message
from pydantic import ValidationError

from app.schemas.agent import Citation, Classification, DraftAction, DraftResult
from app.schemas.email import GmailMessage
from app.services.ai_agents import CLASSIFICATION_PROMPT, ClassificationAgent, ReviewAgent
from tests.fakes import FakeAnthropicMessages, FakeKnowledge
from tests.test_structured_output import FakeMessages

EMAIL = GmailMessage(id="m1", thread_id="t1", sender="ana@example.com", subject="Жалба", body="Картите се оштетени.")
VALID = '{"category": "COMPLAINT", "priority": "HIGH", "language": "mk", "sentiment": "negative"}'
CITED = [Citation(chunk_id=7, filename="pricing.md", snippet="Визит карти ...")]


def _client(*outputs: str) -> tuple[AsyncAnthropic, FakeMessages]:
    messages = FakeMessages([(text, "end_turn") for text in outputs])
    return cast(AsyncAnthropic, SimpleNamespace(messages=messages)), messages


def test_category_and_priority_are_normalized_and_restricted() -> None:
    assert Classification.model_validate({"category": " complaint ", "priority": "high"}).category == "COMPLAINT"
    with pytest.raises(ValidationError):
        Classification.model_validate({"category": "COMPLAINTS"})
    with pytest.raises(ValidationError):
        Classification.model_validate({"priority": "URGENT"})


def test_unavailable_flag_is_not_part_of_the_schema_or_output() -> None:
    assert "unavailable" not in Classification.model_json_schema()["properties"]
    assert "unavailable" not in Classification(unavailable=True).model_dump()


async def test_valid_fenced_output_is_accepted_in_one_call() -> None:
    client, messages = _client(f"```json\n{VALID}\n```")
    result = await ClassificationAgent(client, "m").execute(EMAIL)
    assert (result.category, result.priority, result.unavailable) == ("COMPLAINT", "HIGH", False)
    assert len(messages.calls) == 1


async def test_invalid_output_is_corrected_on_retry() -> None:
    client, messages = _client('{"category": "COMPLAINTS", "priority": "HIGH"}', VALID)
    result = await ClassificationAgent(client, "m").execute(EMAIL)
    assert result.category == "COMPLAINT" and not result.unavailable
    assert "not valid JSON" in messages.calls[1][-1]["content"]


async def test_output_that_never_validates_is_marked_unavailable() -> None:
    client, messages = _client("not json", '{"category": "?"}', "still not json")
    result = await ClassificationAgent(client, "m").execute(EMAIL)
    assert result.unavailable
    assert len(messages.calls) == 3


@pytest.mark.parametrize("action", [DraftAction.REPLY, DraftAction.IGNORE])
def test_review_holds_an_unclassified_email(action: DraftAction) -> None:
    # Without the flag this cited, calm-looking reply would be sent automatically.
    draft = DraftResult(raw="", action=action, response_text="ok", citations=CITED, reasoning="")
    automated = EMAIL.model_copy(update={"sender": "no-reply@shop.example"})
    decision = ReviewAgent().execute(draft, Classification(unavailable=True), automated)
    assert decision.needs_review and not decision.auto_send
    assert "Класификацијата не успеа" in decision.reason


class _GarbageClassifier(FakeAnthropicMessages):
    async def create(self, **kwargs: Any) -> Message:
        message = await super().create(**kwargs)
        if kwargs.get("system") == CLASSIFICATION_PROMPT:
            message.content[0].text = "I think this is a complaint."  # type: ignore[union-attr]
        return message


async def test_orchestrator_sends_an_unclassified_email_to_review() -> None:
    from app.services.ai_agents import EmailOrchestrator

    messages = _GarbageClassifier(Classification(), "АКЦИЈА: ОДГОВОР\nИЗВОРИ: НЕМА\nПОРАКА: Здраво")
    client = cast(AsyncAnthropic, SimpleNamespace(messages=messages))
    result = await EmailOrchestrator(client, "m", FakeKnowledge()).process(EMAIL, "me@example.com", [])
    assert result.classification.unavailable
    assert result.review.needs_review and "Класификацијата не успеа" in result.review.reason
