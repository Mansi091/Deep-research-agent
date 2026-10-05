# MADRA: Multi-Agent Deep Research Architecture

**Live demo:** [madra-5qwt.onrender.com](https://madra-5qwt.onrender.com/)

MADRA is a research assistant that combines web research with retrieval from uploaded documents. It turns a broad question into a structured, source-based report using specialized agents to plan research, gather evidence, evaluate gaps, and draft a cited response.

![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-orange?style=for-the-badge)

## The Problem

Answering a complex research question can mean breaking it into smaller questions, finding useful sources for each one, comparing the evidence, and writing a clear report with references. Doing all of that manually is time-consuming, and it is easy to miss gaps or lose track of where a claim came from.

MADRA coordinates those steps as a multi-agent workflow, so research is planned and evaluated before a report is written.

## Workflow

```mermaid
flowchart TD
   User[User question] --> LocalRetriever[Retrieve uploaded document passages]
   Documents[PDF, TXT, or Markdown files] --> LocalRetriever
   LocalRetriever --> Planner[Planner creates focused sub-questions]
   Planner --> Researchers[Researchers search and read sources in parallel]
   Researchers --> Evidence[Extracted claims and source URLs]
   Evidence --> Reflector[Reflector scores evidence and identifies gaps]
   Reflector -->|Score below 8 and fewer than 3 rounds| Planner
   Reflector -->|Score at least 8 or 3 rounds reached| Checkpoint[Checkpoint before writing]
   Checkpoint --> Writer[Writer creates a cited draft]
   Writer --> Critic[Critic reviews clarity, consistency, and citations]
   Critic --> FinalWriter[Final Writer applies critique in the web app]
   FinalWriter --> Report[Final report with references]
```

The terminal workflow pauses at the checkpoint for user approval. The FastAPI web route resumes it automatically. The web route then runs a final writing pass using the Critic's feedback; this final pass is an API step, not a separate LangGraph node.

## Technologies Used

- **Python** for the application and agent logic.
- **LangGraph** for shared research state, node orchestration, looping, and checkpointing.
- **LangChain and Groq** for language-model calls and structured outputs. The planner, reflector, and writer use `openai/gpt-oss-120b`; the researcher uses `openai/gpt-oss-20b`.
- **FastAPI and Uvicorn** for the web app and its Server-Sent Events (SSE) response stream.
- **DuckDuckGo Search (`ddgs`)** to find candidate web sources.
- **Requests and Beautiful Soup** to fetch and extract readable page text.
- **asyncio** to process source pages concurrently.
- **DiskCache** to reuse extracted claims for repeated question-and-source pairs.
- **BM25, PyMuPDF, and text splitters** for local, page-aware retrieval from uploaded documents.
- **Pydantic and python-dotenv** for structured model outputs and environment configuration.

## What Each Node Does

- **Planner:** Breaks the original question into up to three focused sub-questions. On another research round, it uses the evidence and evaluator feedback to target missing information.
- **Local Retriever:** Searches uploaded files with BM25 keyword ranking and adds matching passages with filename/page references to the shared evidence state. This is sparse RAG; it does not use embeddings.
- **Researcher:** Searches for sources for a sub-question, reads candidate pages, and extracts relevant claims. The graph can run this node for multiple sub-questions in parallel.
- **Reflector:** Reviews the collected evidence against the original question, assigns a score, and describes information that is still missing.
- **Writer:** Uses the gathered claims to draft a report with inline citations and a references section.
- **Critic:** Reviews the draft for clarity, factual consistency, gaps, redundancy, and citation use, then returns revision suggestions.

In the web app, a separate **Final Writer** pass uses the draft, evidence, and Critic's suggestions to produce the streamed final report.

Upload PDF, TXT, or Markdown files using the control above the chat. Files are saved locally in `documents/` (ignored by Git), split into chunks, and searched at the start of each research run. Reports can cite local filenames and PDF pages alongside web URLs. Scanned PDFs without embedded text are not OCR-processed.

## How MADRA Helps

- **Makes broad questions manageable:** Focused sub-questions provide a clear structure for research.
- **Finds gaps before drafting:** The Reflector can send the workflow back for another research round, up to three rounds.
- **Keeps claims tied to sources:** The Writer is instructed to cite factual claims and include source URLs in a references section.
- **Improves readability:** The Critic gives the final writing pass specific feedback on organization and quality.
- **Shows progress:** The web interface streams agent activity and report text as the workflow runs.
- **Avoids repeat work:** Cached claim extraction can reduce redundant processing for the same question and URL.

### Faster interactive mode

MADRA defaults to two research rounds, two sub-questions per round, two web results per sub-question, and the `openai/gpt-oss-20b` model for planning, extraction, reflection, drafting, critique, and final writing. This keeps interactive runs shorter while retaining one evidence-gap retry. Increase these values in `.env` when deeper coverage matters:

```env
MADRA_MAX_RESEARCH_ROUNDS=3
MADRA_MAX_SUB_QUESTIONS=3
MADRA_MAX_SEARCH_RESULTS=3
MADRA_REASONING_MODEL=openai/gpt-oss-20b
MADRA_FINAL_MODEL=openai/gpt-oss-120b
```

## Setup & Execution

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Mansi091/MADRA.git
   cd MADRA
   ```

2. **Install dependencies:**
   ```bash
   uv pip install -r requirements.txt
   ```

3. **Set your Environment Variables:**
   ```bash
   export GROQ_API_KEY="your_api_key_here"
   ```

4. **Run the Application:**
   ```bash
   uv run uvicorn app:app --reload
   ```
   Open `http://127.0.0.1:8000` in your web browser.

5. **Run tests:**
   ```bash
   python -m pytest
   ```
