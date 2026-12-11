# AcmeCloud Support Agent

A Python 3.10+ customer-support API using retrieval-augmented generation
(RAG), the Gemini API, and Supabase pgvector.

## Project layout

- `data/knowledge_base.md` contains the mock support FAQ and policies.
- `src/ingest.py` chunks the markdown, creates embeddings, and upserts records.
- `src/rag_chain.py` retrieves the three most relevant chunks and generates a
  context-grounded answer with citations.
- `src/main.py` exposes `POST /chat`.
- `tests/` contains focused unit tests.

## Setup

1. Create a Python 3.10+ virtual environment and install dependencies:

   ```sh
   python -m venv .venv
   . .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Create a Supabase project and run the following SQL in its SQL editor:

   ```sql
   create extension if not exists vector with schema extensions;

   create table if not exists public.knowledge_chunks (
     chunk_id text primary key,
     content text not null,
     metadata jsonb not null default '{}'::jsonb,
     embedding extensions.vector(768) not null
   );

   create or replace function public.match_knowledge_chunks(
     query_embedding extensions.vector(768),
     match_count int default 3
   )
   returns table (
     chunk_id text,
     content text,
     metadata jsonb,
     similarity double precision
   )
   language sql
   stable
   as $$
     select
       knowledge_chunks.chunk_id,
       knowledge_chunks.content,
       knowledge_chunks.metadata,
       1 - (knowledge_chunks.embedding <=> query_embedding) as similarity
     from public.knowledge_chunks
     order by knowledge_chunks.embedding <=> query_embedding
     limit greatest(match_count, 0);
   $$;
   ```

3. Create a Gemini API key in Google AI Studio. Set `GEMINI_API_KEY`,
   `SUPABASE_URL`, and `SUPABASE_KEY` in the environment.
   `.env.example` lists the variable names. The application does not load `.env`
   files automatically. Keep Supabase service-role credentials on the server
   only; configure table permissions and row-level security for your deployment.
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

## Chunking and retrieval

The ingestion pipeline preserves markdown heading paths and splits at section,
paragraph, and then sentence boundaries. A chunk is limited to 900 whitespace-
separated words, including its heading path, with up to 120 words of overlap
between chunks in the same section. Long sentences are split at word boundaries
only when needed to satisfy the limit. Each chunk is embedded with
`models/text-embedding-004` (768 dimensions). Query embeddings use the
`retrieval_query` task type, and stored document embeddings use
`retrieval_document`. Answers are generated with `gemini-1.5-flash` and
configured to return JSON. Retrieval uses pgvector cosine distance to return at
most three chunks.

## Tests

```sh
python -m unittest discover -s tests -v
```
