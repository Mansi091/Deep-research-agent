from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import asyncio
import json
import uuid
import os
import time
import traceback
from pathlib import Path
from fastapi import HTTPException, File, UploadFile
from graph import graph
from nodes.local_retriever import DOCUMENTS_DIR, SUPPORTED_SUFFIXES

MAX_DOCUMENT_BYTES = 20 * 1024 * 1024

app = FastAPI(title="Deep Research Agent API")

# Mount the static directory to serve index.html
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
async def get_index():
    return FileResponse("static/index.html")

@app.post("/documents", status_code=201)
async def upload_document(file: UploadFile = File(...)):
    original_name = Path(file.filename or "").name
    suffix = Path(original_name).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise HTTPException(status_code=400, detail="Upload a PDF, TXT, or Markdown file.")

    content = await file.read(MAX_DOCUMENT_BYTES + 1)
    if len(content) > MAX_DOCUMENT_BYTES:
        raise HTTPException(status_code=413, detail="Document must be 20 MB or smaller.")
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded document is empty.")
    if suffix == ".pdf" and not content.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid PDF.")

    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    stored_name = f"{Path(original_name).stem}-{uuid.uuid4().hex[:8]}{suffix}"
    (DOCUMENTS_DIR / stored_name).write_bytes(content)
    return {
        "filename": stored_name,
        "message": "Saved. MADRA will search this document during the next research query.",
    }

class QueryRequest(BaseModel):
    query: str

@app.post("/chat")
async def chat_endpoint(req: QueryRequest):
    query = req.query

    async def event_generator():
        event_queue: asyncio.Queue[dict] = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def emit(event: dict) -> None:
            loop.call_soon_threadsafe(event_queue.put_nowait, event)

        def run_workflow() -> None:
            from langchain_groq import ChatGroq

            initial_state = {
                "original_query": query,
                "sub_questions": [],
                "evidence": [],
                "research_score": 0.0,
                "evaluation_feedback": "",
                "research_iterations": 0,
                "draft_report": "",
                "final_report": "",
            }
            config = {"configurable": {"thread_id": str(uuid.uuid4())}}
            labels = {
                "local_retriever": "Local Document Retriever",
                "planner": "Planner",
                "reflector": "Reflector",
                "writer": "Writer",
                "critic": "Critic",
            }
            researcher_group_name = "Researchers"
            researcher_group_started: float | None = None
            researchers_remaining = 0

            def start_step(name: str) -> float:
                print(f"\n[MADRA] START {name}", flush=True)
                emit({"type": "tool_start", "name": name})
                return time.monotonic()

            def finish_step(node_name: str, node_state: dict, started_at: float) -> None:
                label = labels.get(node_name, node_name.replace("_", " ").title())
                duration = time.monotonic() - started_at
                print(f"[MADRA] DONE {label} ({duration:.1f}s)", flush=True)
                if node_name == "planner":
                    questions = node_state.get("sub_questions", [])
                    print("[MADRA] Planner subquestions:", flush=True)
                    for index, question in enumerate(questions, start=1):
                        print(f"  {index}. {question}", flush=True)
                elif node_name == "local_retriever":
                    evidence = node_state.get("evidence", [])
                    print(f"[MADRA] Local passages retrieved: {len(evidence)}", flush=True)
                elif node_name == "researcher":
                    evidence = node_state.get("evidence", [])
                    print(f"[MADRA] Web sources extracted: {len(evidence)}", flush=True)
                elif node_name == "reflector":
                    print(
                        f"[MADRA] Evidence score: {node_state.get('research_score', 'n/a')}/10",
                        flush=True,
                    )
                emit({
                    "type": "tool_end",
                    "name": label,
                    "status": "success",
                    "duration": round(duration, 1),
                })

            try:
                step_started = start_step("Local Document Retriever")
                for event in graph.stream(initial_state, config=config, stream_mode="updates"):
                    for node_name, node_state in event.items():
                        if node_name == "__interrupt__":
                            continue
                        if node_name == "researcher":
                            source_count = len(node_state.get("evidence", []))
                            researchers_remaining = max(0, researchers_remaining - 1)
                            print(
                                f"[MADRA] Researcher finished; extracted {source_count} source(s). "
                                f"Parallel researchers remaining: {researchers_remaining}",
                                flush=True,
                            )
                            if researchers_remaining == 0 and researcher_group_started is not None:
                                duration = time.monotonic() - researcher_group_started
                                print(
                                    f"[MADRA] DONE {researcher_group_name} ({duration:.1f}s)",
                                    flush=True,
                                )
                                emit({
                                    "type": "tool_end",
                                    "name": researcher_group_name,
                                    "status": "success",
                                    "duration": round(duration, 1),
                                })
                                researcher_group_started = None
                                step_started = start_step("Reflector")
                            continue

                        finish_step(node_name, node_state, step_started)
                        if node_name == "local_retriever":
                            step_started = start_step("Planner")
                        elif node_name == "planner":
                            questions = node_state.get("sub_questions", [])
                            researchers_remaining = len(questions)
                            if researchers_remaining:
                                researcher_group_name = f"Researchers ({researchers_remaining} parallel)"
                                researcher_group_started = time.monotonic()
                                step_started = researcher_group_started
                                print(f"[MADRA] START {researcher_group_name}", flush=True)
                                emit({"type": "tool_start", "name": researcher_group_name})
                            else:
                                print("[MADRA] Planner returned no subquestions.", flush=True)
                        elif node_name == "reflector":
                            next_nodes = graph.get_state(config).next
                            if next_nodes and next_nodes[0] == "planner":
                                step_started = start_step("Planner")

                current_state = graph.get_state(config)
                score = current_state.values.get("research_score", 0)

                step_started = start_step("Writer")
                for event in graph.stream(None, config=config, stream_mode="updates"):
                    for node_name, node_state in event.items():
                        finish_step(node_name, node_state, step_started)
                        if node_name == "writer":
                            step_started = start_step("Critic")

                final_state = graph.get_state(config).values
                draft_report = final_state.get("draft_report", "")
                critique = final_state.get("report_critique", "")
                evidence_list = final_state.get("evidence", [])

                compiled_evidence = ""
                for index, evidence in enumerate(evidence_list, start=1):
                    source_label = evidence.get("url", "source label unavailable")
                    compiled_evidence += f"\nSource [{index}] ({source_label}):\n"
                    for claim in evidence.get("claims", []):
                        compiled_evidence += f"  - {claim}\n"

                step_started = start_step("Final Writer")
                final_model = os.getenv(
                    "MADRA_FINAL_MODEL",
                    os.getenv("MADRA_REASONING_MODEL", "openai/gpt-oss-20b"),
                )
                llm = ChatGroq(model=final_model, temperature=0)
                prompt = f"""
                You are an expert report writer. Write a final, polished report based on the draft, the editor's critique, and the collected evidence. Evidence can come from uploaded local documents or web sources; do not describe retrieved text as independently verified.

                Original Query: {query}

                Previous Draft:
                {draft_report}

                Editor's Critique:
                {critique}

                Collected Evidence:
                {compiled_evidence}

                CRITICAL INSTRUCTIONS:
                1. Fully address all points in the critique.
                2. Every factual claim MUST include an inline citation such as [1], using only the collected evidence.
                3. At the end, include a '## References' section with each used source label exactly as provided. A source may be a web URL or a local filename and page.
                """

                for chunk in llm.stream(prompt):
                    if chunk.content:
                        emit({"type": "report_chunk", "content": chunk.content})

                duration = time.monotonic() - step_started
                print(f"[MADRA] DONE Final Writer ({duration:.1f}s)", flush=True)
                emit({
                    "type": "tool_end",
                    "name": "Final Writer",
                    "status": "success",
                    "duration": round(duration, 1),
                })
                emit({"type": "done", "score": score})
                print("[MADRA] Research request complete.\n", flush=True)
            except Exception as exc:
                print(f"[MADRA] ERROR {type(exc).__name__}: {exc}", flush=True)
                traceback.print_exc()
                emit({"type": "error", "message": str(exc)})

        worker = asyncio.create_task(asyncio.to_thread(run_workflow))
        while True:
            event = await event_queue.get()
            yield f"data: {json.dumps(event)}\n\n"
            if event.get("type") in {"done", "error"}:
                break
        await worker

    # Return the generator as a StreamingResponse
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
