PROJECT: ClaimGraph - claim verification against research papers.

STACK
Backend: Python 3.11, FastAPI, Celery, Redis, MongoDB, Qdrant (vectors), GROBID (PDF parsing).
Frontend: React + Vite + TypeScript, Tailwind, shadcn/ui, Framer Motion, TanStack Query, Zustand, @xyflow/react (graph), react-three-fiber (3D), Recharts.
Models: SPECTER2 (embeddings), DeBERTa-v3 NLI (stance), local llama3 via Ollama (text only).

PIPELINE (each step is its own Celery task)
1 Fetch papers from Semantic Scholar, OpenAlex, arXiv, Crossref in parallel; one source failing must not stop the job.
2 Remove duplicates (DOI, then fuzzy title); mark retracted papers; exclude them from evidence.
3 Parse PDFs: GROBID first, pdfplumber fallback, abstract-only last; record parse_method on every chunk.
4 Embed chunks with SPECTER2.
5 Store in Qdrant (payload: source_id, topic_id, chunk_id) and Mongo; upserts must be idempotent.
6 Retrieve: vector search filtered by topic_id, cross-encoder rerank, relevance gate.
7 Stance: label each (claim, chunk) as support, oppose or neutral with a probability.
8 Geometry: fit a PCA plane per class; compute Mahalanobis distance from claim to each plane; shrink covariance for small classes. Geometry is a secondary diagnostic; it does not independently determine the verdict.
9 Calibrate: logistic regression fitted on SciFact; if missing, use sigmoid and flag calibrated=false.
10 Retry: if distances are ambiguous, reformulate the query, fetch 3-5 more papers, refit; maximum 2 retries.
11 Verdict and explanation: explanation may only cite stored evidence ids.

VERDICT RULES (thresholds live in config, chosen on a validation split)
Supported: sufficiently strong relevant support from independent papers, with no strong opposing evidence.
Partially Supported: some sub-statements supported, others neutral or opposed, or support only under conditions.
Contradicted: sufficiently strong relevant opposing evidence from independent papers, with no strong support.
Mixed Evidence: strong supporting and opposing papers remain after retries.
Insufficient Evidence: too few relevant independent papers or insufficiently strong evidence. Never treat missing evidence as evidence against a claim.
Unverifiable: opinion, prediction or too vague; decided before retrieval.

MONGO COLLECTIONS (every user-owned document has user_id and created_at)
users, topics, sources, chunks, claims, evidence, verdicts, jobs.

RULES
All settings come from environment variables via backend/app/config.py. Never hardcode URLs, ports or keys.
Every backend feature has a pytest test; every frontend feature has a Playwright test.
Mocks only in tests, never in real code paths.
Every read filters by the current user's id.
After each task, print the exact commands to verify it.
