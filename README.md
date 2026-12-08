# Document Q&A with Citations

A local retrieval-augmented question answering project using FastAPI, PostgreSQL with
pgvector, and Ollama. Upload text or a text-based PDF, compare three retrieval
methods on the same corpus, and ask questions with page-level citations.

## Demo

![Browser demo of loading a sample PDF, opening a page 2 citation, and getting an insufficient evidence response when searching a different document](demo/workspace-demo.gif)

## Benchmark at a glance

On the same 20-question synthetic benchmark, the default verifier cut median
answer latency by **62%** and correctly declined all eight unsupported questions.
It also declined two answerable questions.

| Metric | Chat baseline | Default verifier |
| --- | ---: | ---: |
| Median answer latency | 5.11 s | **1.94 s** |
| Correctly declined unsupported questions | 6/8 | **8/8** |
| Correct fact and source on answerable questions | **12/12** | 10/12 |

Both strategies used hybrid retrieval and Qwen 3B. See the
[evaluation setup](#reproduce-the-evaluation), [full results](#results), and
per-question records for [chat](demo/results/holdout_chat.json) and
[verification](demo/results/holdout_verified.json).

## Run the demo

Start Docker Desktop and open PowerShell in the project folder. One command
builds the API, checks service readiness, and downloads the required Ollama
models into a persistent volume.

```powershell
docker compose up --build --wait --wait-timeout 1200
```

Open the [Document Q&A workspace](http://127.0.0.1:8000). Select **Load sample PDF**,
then **Ask question**. The example answer cites a blue access permit on page 2.
Select the citation to see the supporting text highlighted in its indexed
passage. You can also choose and index a text-based PDF of your own.
Use **Search in** to limit a question to one document or search all documents
in the workspace. This works with keyword, vector, and hybrid retrieval.
To remove an indexed document, select **Remove** beside it and confirm. This
clears the workspace's current answer and deletes that document's indexed
passages and embeddings. You can index the PDF again later.

The workspace remembers its collection in browser storage. The server retains
extracted passages and embeddings. Collection names scope the local demo and
do not provide authentication.

Open the [FastAPI reference](http://127.0.0.1:8000/docs) to try the API directly. PostgreSQL and Ollama
are internal services in the Compose network. The API is published on localhost.
Qwen is about 1.9 GB. The first request may take longer while Ollama loads the models.

To run the same smoke check used by the GitHub Actions workflow:

```powershell
docker compose exec -T api python demo/pdf_smoke.py
```

If startup fails, inspect the model and API logs with `docker compose logs models api`.
Use `docker compose down` to stop the demo and keep the indexed documents and models.

```powershell
$api = 'http://127.0.0.1:8000'
$document = @{ title = 'Library guide'; text = 'The library holds a requested book for 4 calendar days.' } | ConvertTo-Json
Invoke-RestMethod "$api/documents" -Method Post -ContentType 'application/json' -Body $document
$question = @{ question = 'How long is a requested book held?'; mode = 'hybrid'; k = 4 } | ConvertTo-Json
Invoke-RestMethod "$api/ask" -Method Post -ContentType 'application/json' -Body $question | ConvertTo-Json -Depth 6
```

Upload a text PDF as the raw request body. The title is a query parameter.

```powershell
curl.exe -X POST "http://127.0.0.1:8000/documents/pdf?title=Library%20Guide" -H "Content-Type: application/pdf" --data-binary "@guide.pdf"
```

| Endpoint | Purpose |
| --- | --- |
| `POST /documents` | Ingest text into a named collection. |
| `GET /documents` | List documents and passage counts in a collection. |
| `DELETE /documents/{document_id}` | Remove an indexed document and its passages from the selected collection. |
| `POST /documents/pdf` | Extract and ingest a text-based PDF. |
| `POST /search` | Return ranked passages with document title, page, and character offset. |
| `POST /ask` | Return an exact evidence sentence with a citation or abstain. |
| `GET /passages/{chunk_id}` | Inspect cited text within its collection. |

Both `/search` and `/ask` accept an optional `document_id` from
`GET /documents`. The filter is applied before ranking. A missing document
in the selected collection yields no results, and `/ask` abstains.

## How retrieval and citations work

- Keyword retrieval ranks English text matches with PostgreSQL full-text search.
- Vector retrieval ranks 384-dimensional MiniLM embeddings by cosine similarity using pgvector.
- Hybrid retrieval combines keyword and vector ranks with reciprocal rank fusion.
- In the `ranked` answer strategy, MiniLM embeds the sentences in the
  retrieved passages. The API ranks them by cosine similarity to the question
  and abstains when even the best match scores below 0.40. The API copies the
  selected sentence and attaches the title, page, and chunk ID. The reported
  `evidence_similarity` is a similarity score, not an estimated probability.
- The `chat` baseline uses Qwen to select an evidence sentence ID from the same
  retrieved passages. Both strategies verify the selected quote against its source.
- The default `verified` strategy adds a second step to `ranked`. Qwen must extract a
  nonempty answer span verbatim from the selected sentence. The API rejects an
  invented span and still cites the full sentence. This is an answerability
  check using a model, so it can also approve an irrelevant span.
- The `shortlist` strategy sends up to three distinct sentences above the
  similarity cutoff in a single Qwen request. The model returns a sentence ID
  and a verbatim answer span. The API checks that the span appears in the selected
  sentence before returning its citation. For this strategy,
  `evidence_similarity` is the selected sentence's cosine score on success
  and the best available score when the API abstains.
- The optional `fallback` strategy tries the single-sentence verifier first
  and asks the shortlist only if that verification fails. Both stages share
  the same candidate embeddings and 0.40 cutoff.

Ingestion preserves page numbers, uses overlap between chunks, and deduplicates
repeated uploads within a collection. Collection names restrict search scope in this
local demo. The service uses exact vector comparisons and is intended for small corpora.
PDF uploads are limited to 5 MiB and 40 pages. Scanned pages need OCR beforehand.

## Reproduce the evaluation

Install Python 3.12 and run the scripts against the running service.

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
python demo/evaluate.py --answers --output development.json
python demo/evaluate.py --suite holdout --answers --output holdout.json
python demo/evaluate.py --suite confirmation --answers --output confirmation.json
python demo/evaluate.py --suite coverage --answers --output coverage.json
python demo/pdf_smoke.py
```

The development suite uses 16 fictional documents and 16 questions. The holdout
suite uses 18 different fictional documents and 20 questions. A confirmation
suite adds 14 questions on 10 new documents. The coverage suite adds 15 questions
on 12 different documents to compare the single-sentence and shortlist
strategies. The evaluator reports Recall@1, Recall@5, mean reciprocal rank at
five, and local query timings for each retrieval mode. All answer strategies
receive up to four hybrid
retrieval results per question. The evaluator checks the expected fact and
document title on the same cited claim and counts correct abstentions separately.

The PDF smoke test verifies a page 2 citation, duplicate ingestion,
document filtering in all three retrieval modes, deletion, and re-indexing.
The raw evaluation includes per-question ranks and cited evidence.

To compare strategies, recreate the API container with `DOCQA_ANSWER_STRATEGY`
set to `chat`, `ranked`, `verified`, `shortlist`, or `fallback`. The ranked strategy only requires MiniLM.

```powershell
$env:DOCQA_ANSWER_STRATEGY = 'chat'
docker compose up --wait --wait-timeout 1200 api
python demo/evaluate.py --suite holdout --answers --output holdout_chat.json
Remove-Item Env:DOCQA_ANSWER_STRATEGY
docker compose up --wait --wait-timeout 1200 api
```

To reproduce the fallback comparison on the holdout suite:

```powershell
python demo/evaluate.py --suite holdout --answers --output holdout_verified.json
$env:DOCQA_ANSWER_STRATEGY = 'fallback'
docker compose up --wait --wait-timeout 1200 api
python demo/evaluate.py --suite holdout --answers --output holdout_fallback.json
python demo/compare.py holdout_verified.json holdout_fallback.json
Remove-Item Env:DOCQA_ANSWER_STRATEGY
docker compose up --wait --wait-timeout 1200 api
```

To reproduce threshold selection, set `DOCQA_ANSWER_STRATEGY=ranked` and
`DOCQA_MIN_EVIDENCE_SIMILARITY=-1`, recreate the API container, and rerun the
development evaluation. Pass that report to
`python demo/calibrate.py REPORT.json`. The script tests cutoffs from 0.35 to
0.75 in 0.05 steps and maximizes the mean of the supported-question success
rate and the unsupported-question abstention rate. Ties favor more correct
answers and then the higher cutoff. The holdout was excluded from the sweep.
The [saved calibration report](demo/results/development_calibration.json)
contains all candidate scores.

## Results

| Suite | Answer strategy | Correct fact and source | Correct abstentions | Median answer latency |
| --- | --- | ---: | ---: | ---: |
| Holdout | [Chat](demo/results/holdout_chat.json) | 12/12 | 6/8 | 5.11 s |
| Holdout | [Ranked](demo/results/holdout_ranked.json) | 12/12 | 0/8 | 0.13 s |
| Holdout | [Verified](demo/results/holdout_verified.json) | 10/12 | 8/8 | 1.94 s |
| Confirmation | [Ranked](demo/results/confirmation_ranked.json) | 6/8 | 0/6 | 0.13 s |
| Confirmation | [Verified](demo/results/confirmation_verified.json) | 6/8 | 6/6 | 1.82 s |

The verified strategy returned zero incorrect answers across the two fresh
suites and abstained on four answerable questions. On the holdout, the same
Qwen 3B model served both strategies. The verified strategy evaluated one
sentence at a time and used roughly 62% less median answer time than chat on
this CPU environment. The verification experiment followed inspection of the
ranked holdout failures. The separate confirmation suite checks the verifier
on another set of documents and questions. All runs used local PostgreSQL 17,
pgvector 0.8, and Ollama 0.13.3.

### Shortlist and fallback

The shortlist gave Qwen more opportunities to find a relevant sentence, but
it also abstained on some questions the verifier already answered correctly.
The fallback preserves the primary answer whenever it passes verification.
The default remains `verified` because requests that use the fallback can
require a second chat call.

| Suite | Strategy | Correct fact and source | Correct abstentions | Median answer latency |
| --- | --- | ---: | ---: | ---: |
| Holdout | [Shortlist](demo/results/holdout_shortlist.json) | 6/12 | 8/8 | 2.84 s |
| Holdout | [Fallback](demo/results/holdout_fallback.json) | 11/12 | 8/8 | 8.23 s |
| Confirmation | [Shortlist](demo/results/confirmation_shortlist.json) | 7/8 | 6/6 | 2.46 s |
| Confirmation | [Fallback](demo/results/confirmation_fallback.json) | 7/8 | 6/6 | 7.85 s |
| Coverage | [Verified](demo/results/coverage_verified.json) | 8/9 | 6/6 | 1.65 s |
| Coverage | [Shortlist](demo/results/coverage_shortlist.json) | 6/9 | 6/6 | 2.47 s |
| Coverage | [Fallback](demo/results/coverage_fallback.json) | 8/9 | 6/6 | 5.30 s |

Across the three suites, the fallback increased correct answers from 24/29 to
26/29. Both the verifier and the fallback abstained on all 20 unsupported
questions. The two recovered answers came from the earlier suites.

The holdout and confirmation suites are regression checks for this iteration
because their misses informed the new strategy. The coverage suite adds new
questions and documents. Latencies are measured within each recorded run and
can vary with CPU load and model warmup.

These small English-language fixtures use string-based grading. Cosine
similarity can be high for evidence that discusses the right subject without
answering the question. The service selects evidence from a single sentence.
