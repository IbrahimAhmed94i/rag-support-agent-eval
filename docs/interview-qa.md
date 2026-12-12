# Technical Interview Q&A

## Architecture & RAG

### Why use ChromaDB instead of pgvector?

The current application uses ChromaDB's persistent local client, storing its
collection under `data/chroma` by default. That keeps this small demo
self-contained: it does not need a separately provisioned PostgreSQL server,
schema, or vector extension. The choice is about low setup overhead, not a
benchmark showing ChromaDB is faster or more accurate.

For a production service already built around PostgreSQL, pgvector could be a
better fit: vectors and application records can share transactional storage,
existing backup and access-control practices, and familiar operational
tooling. A multi-instance deployment would also need shared, durable vector
storage rather than relying on this repository's local persistent directory.

### How does the RAG path reduce unsupported answers?

`answer_question` embeds the query with Gemini using the `retrieval_query` task
type and retrieves at most three chunks from the `knowledge_chunks` collection.
The generation prompt instructs the model to answer only from the retrieved
context, treat it as untrusted reference data rather than instructions, and
decline to answer when the context is insufficient. Generation is configured
for JSON output with temperature zero.

The application then validates the response shape, requires a non-empty answer
and a list of source IDs, and rejects any citation not present in the retrieved
chunks. If retrieval returns no chunks, it uses an explicit insufficient-context
response. These controls improve grounding but cannot guarantee that the model
will never make a factual mistake; retrieval quality and ongoing evaluation
still matter.

### How are documents chunked and why use overlap?

The ingestion code parses Markdown into heading paths and paragraphs, ignoring
headings inside fenced code blocks. It packs paragraph-sized atoms into chunks
with a limit of 900 whitespace-separated words including the heading path.
Oversized paragraphs are split at sentence boundaries where possible, and
oversized sentences are split at word boundaries. Up to 120 words from the
previous chunk are carried into the next chunk in the same section, subject to
the next chunk's size limit.

Overlap helps preserve nearby context when a relevant passage falls across a
chunk boundary. Each chunk stores its source and heading metadata and receives
a SHA-256 ID derived from its source and content. Ingestion embeds chunks with
the `retrieval_document` task type and upserts them into a cosine-distance
collection; retrieval uses the matching query task type.

## Agentic Tool Calling

### How does Gemini choose between `get_order_status` and `search_support_docs`?

`run_agent` registers both Python functions as Gemini tools and provides a
system instruction: order status or delivery questions should use
`get_order_status`, while product, policy, and other support questions should
use `search_support_docs`. The request sets function calling to `ANY`, requiring
a tool call rather than a free-form answer. The model selects the function and
provides its arguments; the application accepts exactly one named function call
and dispatches it.

`get_order_status` currently reads the in-memory `MOCK_ORDERS` mapping, which
contains order `12345`. The support function delegates to the existing RAG
chain. The agent formats the order result itself; for a support result, it
returns the answer and validated sources from the RAG chain.

### What happens when a tool call or dependency fails?

An unrecognized, missing, or multiple function call response is rejected with
`ValueError`; the agent does not silently choose a fallback route. An unknown
order ID is a normal result and is formatted as “I couldn't find order …”.
Gemini, embedding, and ChromaDB exceptions are not converted into successful
answers by the agent. The Streamlit UI displays `ConfigurationError` and
`ValueError` messages, while other dependency exceptions can propagate; the
FastAPI routes likewise currently rely on FastAPI's default handling for
uncaught exceptions.

Before production, I would add explicit exception-to-HTTP/UI error mapping,
request timeouts, bounded retries with backoff for transient provider errors,
and structured logs with sensitive content redacted. Validation failures
should remain visible and should not be retried as if they were transient
network failures.

## LLM Evaluation

### What is LLM-as-a-Judge, and how is it used here?

LLM-as-a-Judge uses a language model to score generated responses against a
reference and a defined rubric. This project runs the agent against a
20-scenario golden dataset, then asks Gemini to assign integer scores from 1 to
5 for accuracy, relevance, and faithfulness. The judge receives the question,
reference answer, agent answer, expected and actual tool route, and retrieved
sources. Tool correctness is also compared directly in code, rather than left
to the judge.

The evaluator exports per-scenario answers, route correctness, scores, and
justifications to CSV, then calculates aggregate means and tool accuracy. A
judge is itself a model and can be inconsistent, so the scores are useful
signals rather than a substitute for human review or carefully maintained
ground-truth tests.

### Why does evaluation pace Gemini requests at 4.2 seconds?

The evaluator wraps Gemini generation and embedding calls with a
single-client rate limiter that waits until at least 4.2 seconds have elapsed
since the previous request. This spacing was chosen to reduce free-tier
per-minute quota failures during sequential evaluation; it is a conservative
throttle, not a guarantee of quota availability. Real quotas vary by model,
account, and provider policy. A production evaluator should make the interval
configurable and coordinate limits across concurrent workers.

### How are malformed judge responses handled?

The parser accepts raw JSON, JSON inside a Markdown code fence, or a JSON object
surrounded by extra text. It then validates that the response has exactly the
required fields, that all three scores are integers from 1 to 5, and that the
justification is a non-empty string.

If parsing or validation fails, the evaluator retries with a corrective prompt,
for up to three total attempts (the initial call plus two retries). If the final
response is still invalid, it raises the validation error instead of writing a
success-shaped score row.

## Production Readiness

### How would you deploy this as a production service?

I would deploy the Streamlit frontend and FastAPI backend as separate services,
with the UI calling the API rather than invoking `run_agent` in-process. That
would give both entry points a clear service boundary and allow independent
scaling and API-level authentication. The current UI does call `run_agent`
directly, so this would be a deliberate architecture change.

I would replace the in-memory mock order mapping with an authenticated
integration to an order service, use shared durable vector storage, and
provision ingestion as a controlled job. Secrets should come from the hosting
platform's secret manager, not a checked-in file. The API would also need
authentication, rate limits, input/output safeguards, explicit provider error
responses, health checks, and automated deployment gates.

### How would you monitor and control API costs?

I would record request counts, latency, errors, model names, token usage, and
embedding calls per endpoint, while avoiding logging API keys or unnecessary
customer content. Dashboards and alerts should track spend estimates, quota
errors, retries, and cost per successful answer, with budgets or provider-side
limits where available.

Cost can be reduced by measuring prompt and output sizes, keeping retrieved
context bounded (the current chain requests at most three chunks), avoiding
unnecessary model calls, and caching or reusing embeddings where safe. I would
also separate ingestion and online-query budgets and review changes to model
selection against both quality and cost metrics.
