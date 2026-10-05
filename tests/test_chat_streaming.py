import asyncio
import time
from types import SimpleNamespace

import httpx

import app as madra_app


class SlowFakeGraph:
    def stream(self, initial_state, config, stream_mode):
        if initial_state is not None:
            yield {"local_retriever": {"evidence": []}}
            time.sleep(0.25)
            yield {"planner": {"sub_questions": ["Check policy changes", "Find the publication date"]}}
            yield {"researcher": {"evidence": []}}
            yield {"researcher": {"evidence": [{"url": "example.test", "claims": ["claim"]}]}}
            yield {"reflector": {"research_score": 8.0}}
        else:
            yield {"writer": {"draft_report": "Draft"}}
            yield {"critic": {"report_critique": "Clear"}}

    def get_state(self, config):
        return SimpleNamespace(
            next=("writer",),
            values={
                "research_score": 8.0,
                "draft_report": "Draft",
                "report_critique": "Clear",
                "evidence": [],
            },
        )


class FakeChatGroq:
    def __init__(self, **kwargs):
        pass

    def stream(self, prompt):
        yield SimpleNamespace(content="Final streamed report.")


def test_chat_stream_does_not_block_other_fastapi_requests(monkeypatch):
    from langchain_groq import ChatGroq

    monkeypatch.setattr(madra_app, "graph", SlowFakeGraph())
    monkeypatch.setattr("langchain_groq.ChatGroq", FakeChatGroq)

    async def exercise_requests():
        transport = httpx.ASGITransport(app=madra_app.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            chat_task = asyncio.create_task(
                client.post("/chat", json={"query": "Summarize a policy update"})
            )
            await asyncio.sleep(0.05)
            page_response = await client.get("/")
            chat_response = await chat_task
            return page_response, chat_response

    page_response, chat_response = asyncio.run(exercise_requests())

    assert page_response.status_code == 200
    assert chat_response.status_code == 200
    assert '"name": "Planner"' in chat_response.text
    assert chat_response.text.count('"name": "Researchers (2 parallel)"') == 2
    assert chat_response.text.count('"name": "Reflector"') == 2
    assert "Final streamed report." in chat_response.text
