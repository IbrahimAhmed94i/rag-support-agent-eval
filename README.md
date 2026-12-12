[![CI](https://github.com/IbrahimAhmed94i/rag-support-agent-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/IbrahimAhmed94i/rag-support-agent-eval/actions/workflows/ci.yml)

# AcmeCloud Support Agent

A Python 3.10+ customer-support prototype API using retrieval-augmented
generation (RAG), the Gemini API, and ChromaDB.

## 📚 Technical Q&A (For Recruiters & Engineers)

Explore the implementation decisions, trade-offs, evaluation approach, and
production considerations in the [Technical Interview Q&A](docs/interview-qa.md).

## Architecture Overview

The application has two entry points. The Streamlit UI calls the agent directly;
FastAPI separately exposes HTTP endpoints for API clients. Gemini handles tool
selection and response generation, while ChromaDB and the mock order database
provide the corresponding data.

```text
User -> Streamlit UI -> Agent -> Gemini function calling
                          |           |-> get_order_status -> Mock DB
                          |           `-> search_support_docs -> RAG
                          |                                      |-> Gemini embeds query
                          |                                      |-> ChromaDB retrieves chunks
                          |                                      `-> Gemini grounded answer
                          `-----------------------------------------------> UI response

API client -> FastAPI
                |-> /agent -> Agent (same tool routes)
                `-> /chat  -> RAG (direct answer)
```

For support questions, the RAG path embeds the query, retrieves up to three
relevant chunks from ChromaDB, and asks Gemini to answer from that context.
Order questions use the mock order database instead. FastAPI's `/agent` endpoint
uses the agent router; `/chat` calls the RAG chain directly. The Streamlit UI
currently bypasses FastAPI and calls the agent in-process.

## 📊 Evaluation Results

The existing results were produced by a Gemini LLM judge on the original
20-scenario dataset. Six additional challenge scenarios have since been added
and are not reflected in these results.

| Metric | Result |
|---|---:|
| Average Accuracy | 4.80 / 5 |
| Relevance | 4.95 / 5 |
| Faithfulness | 5.00/5 on 20 scenarios, LLM judge |
| Tool Accuracy | 100% (20/20) |

## Project layout

- `data/knowledge_base.md` contains the mock support FAQ and policies.
- `src/ingest.py` chunks the markdown, creates embeddings, and upserts records.
- `src/rag_chain.py` retrieves the three most relevant chunks and generates a
  context-grounded answer with citations.
- `src/agent.py` uses Gemini function calling to route order-status questions
  to a mock order tool and support questions to the RAG chain.
- `data/golden_dataset.json` contains 26 agent-evaluation scenarios, and
  `src/evaluate.py` scores them with a Gemini judge and exports CSV results.
- `src/main.py` exposes `POST /chat` and `POST /agent`.
- `tests/` contains focused unit tests.

## Limitations

- The golden dataset is small and was written by the author.
- The Gemini judge scores outputs from the Gemini-powered agent, so judge and
  agent errors may be correlated. The published scores cover only the original
  20 scenarios; the six added challenge scenarios have not been evaluated.
- No automated application tests cover prompt-injection or out-of-scope
  handling.
- The order database is a mock.
- The prototype has no authentication or rate limiting.

## Setup

1. Create a Python 3.10+ virtual environment and install dependencies:

   ```sh
   python -m venv .venv
   . .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Create a Gemini API key in Google AI Studio and set `GEMINI_API_KEY`.
   `.env.example` lists the variable names. The Streamlit UI loads values from
   `.env` on startup; the API and evaluation CLI expect environment variables
   to be set separately. ChromaDB stores its persistent collection in
   `data/chroma` by default; set `CHROMA_PERSIST_DIRECTORY` to change this path.
   The Gemini API offers a free tier subject to Google's current quotas and terms.

## Ingest and run

From the repository root, ingest the bundled knowledge base and start the API:

```sh
python -m src.ingest
uvicorn src.main:app --reload
```

Send a question:

```sh
curl -X POST http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"question":"What is the refund policy?"}'
```

The response contains the answer and each cited source chunk, including its
source ID, content, and heading metadata. If retrieval returns no chunks, the
agent responds that it lacks enough information and returns an empty source list.
Model citations are checked against retrieved chunk IDs before the API responds.

Use the agent endpoint to route a question to either the mock order-status tool
or the support-documentation RAG chain:

```sh
curl -X POST http://127.0.0.1:8000/agent \
  -H 'Content-Type: application/json' \
  -d '{"question":"Where is order 12345?"}'
```

The agent response includes `answer`, `sources`, and `tool_used`. The mock order
database contains order `12345`, which is shipped with expected delivery on
`2026-12-15`.

## Streamlit chat UI

After installing the requirements and ingesting the support knowledge base
(with `GEMINI_API_KEY` set in the environment for ingestion), start the chat
interface from the repository root:

```sh
streamlit run app_ui.py
```

The UI loads `.env` automatically, keeps the conversation in the Streamlit
session, and displays retrieved sources for support questions or the order
status tool used for order queries.

## 🚀 Live Demo

Try the [AcmeCloud Support Agent](https://rag-support-agent-eval-nkdsx29ks73hi9hkapq8rn.streamlit.app/).

## 📸 Screenshots

### Chat Interface (Empty State)

![Empty State](./screenshots/ui-empty.jpg)

### Agent Responding with Tool Calling (Order Status)

![Tool Calling](./screenshots/ui-response.jpg)

### Light Theme

![Light Theme](./screenshots/ui-light.jpg)

## Agent evaluation

After setting `GEMINI_API_KEY` and ingesting the support knowledge base, run the
26-scenario evaluation from the repository root:

```sh
python -m src.evaluate
```

The harness writes one row per scenario to `evaluation_results.csv` and prints
aggregate metrics. Accuracy measures agreement with the reference answer;
relevance measures how directly the response addresses the question;
faithfulness measures whether it is grounded in retrieved sources or the
expected tool route. Tool correctness is compared directly against each
scenario's `expected_tool`. The Gemini judge returns validated integer scores
from 1 (poor) to 5 (excellent). The evaluator accepts JSON in markdown fences
or surrounded by extra text, and retries up to twice when a judge response is
malformed or invalid; it stops with an explicit error if all attempts fail.
The default CLI spaces Gemini requests to reduce free-tier per-minute quota
failures.

## Chunking and retrieval

The ingestion pipeline preserves markdown heading paths and splits at section,
paragraph, and then sentence boundaries. A chunk is limited to 900 whitespace-
separated words, including its heading path, with up to 120 words of overlap
between chunks in the same section. Long sentences are split at word boundaries
only when needed to satisfy the limit. Each chunk is embedded with
`models/gemini-embedding-001` (768 dimensions). Query embeddings use the
`retrieval_query` task type, and stored document embeddings use
`retrieval_document`. Answers are generated with `gemini-3.5-flash-lite` and
configured to return JSON. ChromaDB uses cosine distance to return at most three
chunks.

## Tests

```sh
python -m unittest discover -s tests -v
```
