import asyncio

from nodes import planner, reflector, researcher


class FakeStructuredClient:
    def __init__(self, result):
        self.result = result

    def invoke(self, prompt):
        assert "valid JSON" in prompt
        return self.result


class FakeChatGroq:
    def __init__(self, result, capture):
        self.result = result
        self.capture = capture

    def with_structured_output(self, schema, *, method):
        self.capture["schema"] = schema
        self.capture["method"] = method
        return FakeStructuredClient(self.result)


def test_planner_uses_json_mode(monkeypatch):
    capture = {}
    result = planner.SubQuestions(questions=["Find the policy change"])
    monkeypatch.setattr(planner, "ChatGroq", lambda **kwargs: FakeChatGroq(result, capture))

    state = {
        "original_query": "What changed in the policy?",
        "evidence": [],
        "evaluation_feedback": "",
    }
    output = planner.planner_node(state)

    assert capture["method"] == "json_mode"
    assert output["sub_questions"] == ["Find the policy change"]


def test_reflector_uses_json_mode(monkeypatch):
    capture = {}
    result = reflector.ReflectionResult(score=8.5, feedback="Evidence is sufficient.")
    monkeypatch.setattr(reflector, "ChatGroq", lambda **kwargs: FakeChatGroq(result, capture))

    output = reflector.reflector_node({
        "original_query": "What changed?",
        "evidence": [],
        "research_iterations": 0,
    })

    assert capture["method"] == "json_mode"
    assert output["research_score"] == 8.5


def test_researcher_claim_extraction_uses_json_mode(monkeypatch):
    capture = {}
    result = researcher.EvidenceExtraction(claims=[])
    monkeypatch.setattr(researcher, "ChatGroq", lambda **kwargs: FakeChatGroq(result, capture))
    monkeypatch.setattr(researcher, "DDGS", lambda: type("Search", (), {"text": lambda *args, **kwargs: []})())
    monkeypatch.setattr(researcher.time, "sleep", lambda seconds: None)

    async def no_urls(urls, sub_question, claim_llm):
        return []

    monkeypatch.setattr(researcher, "process_all_urls", no_urls)
    output = researcher.researcher_node({"sub_question": "Find sources"})

    assert capture["method"] == "json_mode"
    assert output["evidence"] == []
