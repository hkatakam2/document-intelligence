# Document Intelligence Pipeline (CUAD)

An end-to-end, evaluated document extraction pipeline that turns messy commercial contract PDFs into strictly typed, quote-grounded JSON records—complete with a parser trade-off benchmark, semantic validation guardrails, OpenTelemetry tracing, and a containerized FastAPI service.

Built across 5 vertical slices:
- **Slice 1**: Curated CUAD Subset + End-to-End Baseline (`PDF -> Validated JSON`)
- **Slice 2**: Eval Harness + DuckDB Analytics Store (batch runs, per-field P/R/F1, error breakdown)
- **Slice 3**: Parser Trade-off Study (`docling` local OCR/layout vs. `gemini-pdf` native multimodal PDF)
- **Slice 4**: Validation Hardening (retry loop + field quarantine) + Arize Phoenix Observability
- **Slice 5**: Thin Production Surface (`FastAPI` + `Dockerfile` + AWS ECS Fargate)

---

## The Problem & Real-World Use Case

Legal, procurement, and finance teams routinely review hundreds of commercial agreements (MSAs, SaaS subscriptions, sponsorships, strategic alliances) to answer concrete diligence questions before signing or migrating contracts:
- *When was this agreement signed, when does it take effect, and when does it expire?*
- *Who are the contracting parties, and which state/country's governing law applies?*
- *Does it contain auto-renewal traps, non-compete restrictions, liability caps, or uncapped liability carve-outs?*

Naive "send a PDF to an LLM and ask for JSON" prototypes break down in production for four reasons:
1. **Silent hallucinations & ungrounded claims** — Models invent dates or clauses that look plausible in JSON but never appear in the contract, leaving reviewers with no audit trail.
2. **Schema & logic drift** — Free-form responses omit fields, mix date formats, or return contradictory values (e.g., an `expiration_date` earlier than `effective_date`, or `present: false` paired with a quote).
3. **Unmeasured PDF ingestion trade-offs** — Local OCR/layout parsing vs. native multimodal PDF ingestion have drastically different token costs, latencies, and failure modes across short, medium, and 30+ page contracts.
4. **Zero observability in production** — Without per-stage telemetry and evaluation regression tracking, teams cannot tell whether latency, token spend, or accuracy regressions stem from PDF parsing, LLM extraction, or validation retries.

## How This Application Solves It

| Pain Point | Pipeline Solution | Implementation |
|---|---|---|
| **Unrepresentative benchmarks** | Stratified 20-contract CUAD benchmark balanced across page length & text density (`scanned_or_messy`, `short_digital`, `medium_digital`, `long_digital`) | [`src/doc_intel/dataset.py`](src/doc_intel/dataset.py) |
| **Parser lock-in** | Shared `DocumentParser` interface decoupling PDF ingestion (`DoclingParser` vs. `GeminiPdfParser`) from prompts, schemas, and evals | [`src/doc_intel/parsers/`](src/doc_intel/parsers/) |
| **Hallucinated / untyped output** | Strict Pydantic v2 schema (`ContractExtraction`, `extra="forbid"`) passed directly to Gemini Structured Outputs with mandatory `source_quote` grounding and explicit `null` abstention | [`src/doc_intel/schema.py`](src/doc_intel/schema.py) |
| **Silent semantic errors** | Deterministic post-extraction guardrails check ISO dates, chronological order (`expiration_date >= effective_date`), absent-field consistency, and verbatim/token-containment quote grounding in the source PDF | [`src/doc_intel/validator.py`](src/doc_intel/validator.py) |
| **All-or-nothing failures** | Bounded LLM error-feedback retry loop (`--max-retries`), followed by surgical **field quarantine** that isolates only failing fields (`validation_status="partial"`) while preserving raw offending values | [`src/doc_intel/extractor.py`](src/doc_intel/extractor.py) |
| **Blind cost & accuracy** | Persistent DuckDB analytics store (`runs`, `extractions`, `eval_scores`) with side-by-side parser P/R/F1, latency, and token benchmarking | [`src/doc_intel/store.py`](src/doc_intel/store.py), [`src/doc_intel/evaluator.py`](src/doc_intel/evaluator.py) |
| **Opaque production runs** | OpenTelemetry + OpenInference span hierarchy (`api.extract` -> `parse` -> `extract` -> `validate`) exported to Arize Phoenix + thin FastAPI HTTP service | [`src/doc_intel/tracing.py`](src/doc_intel/tracing.py), [`src/doc_intel/api.py`](src/doc_intel/api.py) |

---

## Architecture

```mermaid
flowchart TD
    PDF["Commercial Contract PDF (CUAD)"] --> Router{"Parser Selection"}
    Router -->|"parser=docling"| Docling["DoclingParser (Local PDF -> Markdown)"]
    Router -->|"parser=gemini-pdf"| GeminiPDF["GeminiPdfParser (Native Multimodal PDF)"]

    Docling --> Extractor["ContractExtractor (Gemini Structured Outputs + Pydantic v2)"]
    GeminiPDF --> Extractor

    Extractor --> Validator["Validator & Guardrails (ISO Dates, Chronology, Quote Grounding)"]
    Validator -->|"Fail & retries left"| Retry["Error-Feedback Retry Prompt"]
    Retry --> Extractor
    Validator -->|"Fail & retries exhausted"| Quarantine["Quarantine Failing Fields (status = partial)"]
    Validator -->|"Pass"| Valid["Validated ExtractionResult (status = valid)"]

    Valid --> Outputs
    Quarantine --> Outputs

    subgraph Outputs["Storage, Observability & Serving"]
        DuckDB["AnalyticsStore in DuckDB (runs, extractions, eval_scores)"]
        Phoenix["OpenTelemetry / OpenInference (Arize Phoenix :6006)"]
        API["FastAPI Service (:8000): GET /health, POST /extract, GET /metrics"]
        DuckDB --> API
    end
```

---

## Application Showcase (Screenshots)

### 1. FastAPI Service & Interactive Swagger UI (`GET /health`, `POST /extract`, `GET /metrics`)

The containerized FastAPI surface exposes live contract extraction and read-only DuckDB evaluation metrics behind strict Pydantic v2 request/response schemas.

![FastAPI Swagger UI Overview](docs/screenshots/01_fastapi_swagger_overview.png)
*Swagger UI at `/docs` showing the three production endpoints: system health (`GET /health`), PDF extraction (`POST /extract`), and DuckDB analytics (`GET /metrics`).*

### 2. Live Contract Extraction with Verbatim Quote Grounding (`POST /extract`)

Uploading a commercial agreement (`DUOSTECHNOLOGIESGROUP,INC_04_21_2009-EX-10.1-STRATEGIC ALLIANCE AGREEMENT.PDF`, 7 pages) with `parser=gemini-pdf` returns HTTP `200`, `validation_status: "valid"` on `attempts: 1`, and verbatim `source_quote` evidence for every extracted date, party, governing law, and clause.

![FastAPI Live Extraction Response](docs/screenshots/02_fastapi_extract_live.png)
*Live `POST /extract` execution in Swagger UI returning structured JSON (`agreement_date: "2009-04-15"`, `effective_date: "2009-04-15"`, `parties`, `governing_law`, and 4 risk clauses) with `source_quote` grounding and token/latency metadata.*

<details>
<summary>Sample Validated Extraction Payload (Tickets.com / MP3.com Sponsorship Agreement)</summary>

```json
{
  "metadata": {
    "filename": "TICKETSCOMINC_06_22_1999-EX-10.22-SPONSORSHIP AGREEMENT.PDF",
    "parser": "docling",
    "model": "gemini-4-hydrogen",
    "page_count": 2,
    "parse_time_s": 4.112,
    "extract_time_s": 11.098,
    "input_tokens": 4099,
    "output_tokens": 491,
    "estimated_cost_usd": 0.0,
    "truncated": false
  },
  "extraction": {
    "agreement_date": {
      "value": "1999-02-17",
      "source_quote": "This Sponsorship Agreement (\"Agreement\") is made an entered into on February 17, 1999 (\"Effective Date\")"
    },
    "effective_date": {
      "value": "1999-02-17",
      "source_quote": "This Sponsorship Agreement (\"Agreement\") is made an entered into on February 17, 1999 (\"Effective Date\")"
    },
    "expiration_date": {
      "value": "one (1) year subsequent to the Effective Date",
      "source_quote": "This Agreement shall commence on the Effective Date and shall remain in full force and effect until one (1) year subsequent to the Effective Date"
    },
    "parties": {
      "values": ["Tickets.com, Inc.", "MP3.com, Inc."],
      "source_quote": "by and between Tickets.com, Inc., a Delaware corporation, located at 4061 Glencoe Ave., Marina del Rey, CA 90292 (\"Tickets\") and MP3.com, Inc., having an address at P.O. Box 910091, San Diego, CA 92191-0091 (\"MP3.com\")."
    },
    "governing_law": {
      "value": "California",
      "source_quote": "This Agreement shall be governed by and construed in accordance with the laws of the State of California without reference to conflict of law principles thereof."
    },
    "renewal_term": {
      "present": true,
      "summary": "Tickets has the right, during a 30-day period starting 30 days prior to the first anniversary of the Agreement, to renew for another year with Sponsor Fees not exceeding a redacted percentage increase over existing Sponsor Fees.",
      "source_quote": "Furthermore, for a thirty (30) day period, beginning thirty (30) days prior to the first anniversary of this Agreement, Tickets shall have the right to renew the Agreement for another year with Sponsor Fees that do not exceed a [***] percent increase over the existing Sponsor Fees."
    },
    "non_compete": { "present": false, "summary": null, "source_quote": null },
    "cap_on_liability": { "present": false, "summary": null, "source_quote": null },
    "uncapped_liability": { "present": false, "summary": null, "source_quote": null }
  }
}
```

</details>

### 3. Live DuckDB Evaluation & Comparison Metrics API (`GET /metrics`)

`GET /metrics` opens `data/analytics.duckdb` in `read_only=True` mode and serves run histories, overall P/R/F1 scores, per-field/per-bucket metrics, and side-by-side `docling` vs. `gemini-pdf` comparison metrics.

![FastAPI Live Metrics Response](docs/screenshots/03_fastapi_metrics_live.png)
*Live `GET /metrics` response in Swagger UI surfacing all 5 DuckDB batch runs, precision/recall/F1 aggregates, and parser comparison summaries.*

### 4. End-to-End OpenTelemetry Observability in Arize Phoenix (`:6006`)

Every CLI batch run or HTTP `/extract` request emits OpenInference-annotated OpenTelemetry spans (`api.extract` -> `parse` -> `extract` -> `validate`) to Arize Phoenix so latency, token counts, retries, and validation outcomes are inspectable per contract.

![Arize Phoenix Traces List](docs/screenshots/04_phoenix_traces.png)
*Arize Phoenix `doc-intel` project trace list showing the live `POST /extract` request (13.5s total, 17,146 tokens) expanded into `api.extract`, `parse` (tool), `extract` (llm), and `validate` (guardrail).*

![Arize Phoenix Trace Waterfall and Attributes](docs/screenshots/05_phoenix_trace_waterfall.png)
*Span waterfall and OpenInference inspector for the `extract` LLM span (`extract.latency_s: 13.477`, `extract.attempt: 1`, `doc.parser: gemini-pdf`, `llm.token_count.prompt: 16158`, `llm.token_count.completion: 988`, and structured JSON output).*

### 5. Rich CLI Evaluation & 20-Document Parser Trade-off Benchmark

The CLI (`doc-intel runs`, `doc-intel report`, `doc-intel compare`) reads DuckDB evaluation tables directly and renders precision/recall/F1, latency, and token trade-offs across document complexity buckets.

![Rich CLI Evaluation and Parser Benchmark](docs/screenshots/06_cli_eval_benchmark.png)
*Rich CLI output from `doc-intel runs` and `doc-intel compare` across the 20-contract curated CUAD benchmark (`docling` vs. `gemini-pdf`).*

---

## Curated Dataset & Target Schema

Running every iteration over all 510 CUAD contracts is slow and expensive. Instead, `doc-intel prepare-data` profiles every PDF (`pypdf` page count and average extracted characters per page) and deterministically selects **20 contracts** balanced across 4 buckets and diverse contract types:

1. `scanned_or_messy` (`< 200` chars/page) — tests OCR / layout resilience
2. `short_digital` (`>= 200` chars/page, `<= 8` pages) — fast baseline sanity checks
3. `medium_digital` (`>= 200` chars/page, `9–25` pages) — typical commercial agreements
4. `long_digital` (`>= 200` chars/page, `>= 26` pages) — long contracts that stress context limits

Artifacts are saved to `data/curated/manifest.json` and `data/curated/ground_truth.jsonl`.

### 9 Target CUAD Fields (3 Field Types)

| Field Type | Schema Field | CUAD Column | Output Shape |
|---|---|---|---|
| Dates / Scalars | `agreement_date` | `Agreement Date` | `value` (ISO `YYYY-MM-DD` when stated) + `source_quote` |
| Dates / Scalars | `effective_date` | `Effective Date` | `value` + `source_quote` |
| Dates / Scalars | `expiration_date` | `Expiration Date` | `value` + `source_quote` |
| Entities | `parties` | `Parties` | `values: list[str]` + `source_quote` |
| Entities | `governing_law` | `Governing Law` | `value` + `source_quote` |
| Clauses | `renewal_term` | `Renewal Term` | `present: bool` + `summary` + `source_quote` |
| Clauses | `non_compete` | `Non-Compete` | `present: bool` + `summary` + `source_quote` |
| Clauses | `cap_on_liability` | `Cap on Liability` | `present: bool` + `summary` + `source_quote` |
| Clauses | `uncapped_liability` | `Uncapped Liability` | `present: bool` + `summary` + `source_quote` |

## Parser Trade-off Study (`docling` vs. `gemini-pdf`)

Full 20-document curated CUAD comparison from [`outputs/parser_comparison.md`](outputs/parser_comparison.md) (`model=gemini-4-hydrogen`, runs `20261210T225820Z-a9b1b9` vs. `20261210T230452Z-27dad0`):

| Metric | `docling` (`20261210T225820Z-a9b1b9`) | `gemini-pdf` (`20261210T230452Z-27dad0`) | Δ (`B - A`) |
|---|---:|---:|---:|
| Valid / Total Docs | 20/20 | 18/20 | - |
| Micro Precision | 0.875 | 0.868 | -0.007 |
| Micro Recall | 0.772 | 0.676 | -0.096 |
| Micro F1 | 0.820 | 0.760 | -0.060 |
| Avg Span F1 | 0.797 | 0.791 | -0.006 |
| Avg Parse Latency (s) | 6.920 | 0.005 | -6.915s |
| Avg Extract Latency (s) | 12.289 | 12.534 | +0.245s |
| Avg Total Latency / Doc (s) | 19.210 | 12.539 | -6.671s |
| Total Input Tokens | 304,424 | 645,891 | +341,467 |
| Total Output Tokens | 13,686 | 13,538 | -148 |

### Comparison by Document Bucket & Field Type

| Bucket | Docs (A/B) | F1 (`docling`) | F1 (`gemini-pdf`) | Δ F1 | Avg s (`docling`) | Avg s (`gemini-pdf`) |
|---|---:|---:|---:|---:|---:|---:|
| `short_digital` | 5/5 | 0.815 | 0.815 | 0.000 | 10.66 | 9.20 |
| `medium_digital` | 9/9 | 0.807 | 0.653 | -0.155 | 15.86 | 13.33 |
| `long_digital` | 6/6 | 0.839 | 0.839 | 0.000 | 31.35 | 14.40 |

| Field Type | P (`docling` / `gemini-pdf`) | R (`docling` / `gemini-pdf`) | F1 (`docling` / `gemini-pdf`) | Δ F1 |
|---|---:|---:|---:|---:|
| `date` | 0.698 / 0.676 | 0.652 / 0.543 | 0.674 / 0.602 | -0.072 |
| `entity` | 1.000 / 1.000 | 1.000 / 0.886 | 1.000 / 0.939 | -0.061 |
| `clause` | 0.952 / 0.947 | 0.727 / 0.654 | 0.825 / 0.774 | -0.051 |

**Key takeaway:** On the full 20-document benchmark, `docling` achieves higher reliability (`20/20` vs. `18/20` valid docs), higher Micro F1 (`0.820` vs. `0.760`), and uses **53% fewer input tokens** (`304,424` vs. `645,891`), while `gemini-pdf` cuts average end-to-end latency by **35%** (`12.54s` vs. `19.21s`, and `14.40s` vs. `31.35s` on `long_digital` contracts) with zero local OCR/layout overhead. Reproduce or extend the benchmark with:

```bash
uv run doc-intel run-batch --parser docling --notes "full-20-docling"
uv run doc-intel run-batch --parser gemini-pdf --notes "full-20-gemini-pdf"
uv run doc-intel compare --markdown-out outputs/parser_comparison.md
```

## Slice 4: Guardrails & Arize Phoenix Observability

`src/doc_intel/validator.py` and `src/doc_intel/extractor.py` catch silent failures beyond JSON schema syntax:
- **Date format & order checks**: Normalizes dates to ISO `YYYY-MM-DD`, flags invalid calendar dates (`date_format_invalid`), and rejects `expiration_date < effective_date` (`date_order_invalid`).
- **Quote grounding & contradiction checks**: Requires a `source_quote` for every present extraction (`missing_source_quote`), flags non-null quotes on absent fields (`contradictory_absent_field`), and verifies that `source_quote` actually appears in the parsed document via normalized substring / token containment (`ungrounded_source_quote`).
- **Bounded retry & quarantine**: Feeds validation errors back to Gemini up to `--max-retries` times; if errors persist, `quarantine_invalid_fields` resets only the failing fields to safe absent defaults (`null` / `[]` / `present=false`), preserves the raw offending payload in `validation_errors[].quarantined_value`, and marks the document `validation_status="partial"`.

To trace pipeline spans (`document_pipeline` / `api.extract` -> `parse` -> `extract` -> `validate`) into local Arize Phoenix:

```bash
docker compose up -d
uv run doc-intel extract data/curated/pdfs/<contract>.pdf --trace
# Open Phoenix UI at http://localhost:6006
```

## Quickstart (CLI)

```bash
# 1. Install dependencies (Python 3.11 + uv)
uv sync

# 2. Configure API key
cp .env.example .env
# Set GEMINI_API_KEY (and optional GEMINI_MODEL) in .env

# 3. Download CUAD and build the 20-doc curated subset
uv run doc-intel prepare-data

# 4. Run single-document extraction
uv run doc-intel extract data/curated/pdfs/<contract>.pdf --parser docling
uv run doc-intel extract data/curated/pdfs/<contract>.pdf --parser gemini-pdf

# 5. Run batch extraction + DuckDB evaluation
uv run doc-intel run-batch --parser gemini-pdf --limit 3 --notes "smoke-test"
uv run doc-intel runs
uv run doc-intel report --markdown-out outputs/eval_report.md

# 6. Run unit tests
uv run pytest -v
```

## Slice 5: FastAPI Service, Docker & AWS ECS Fargate

### Run Locally with FastAPI

```bash
uv run doc-intel serve --host 0.0.0.0 --port 8000
# Interactive Swagger UI: http://localhost:8000/docs
```

Endpoints:
- `GET /health` — liveness check, supported parsers, default model, and DuckDB availability.
- `POST /extract?parser=docling|gemini-pdf&model=...&max_retries=1` — accepts a multipart PDF upload and returns a validated `ExtractionResult` JSON payload.
- `GET /metrics?run_id=...` — queries DuckDB in `read_only` mode and returns run summaries, per-field/type/bucket metrics, and side-by-side parser comparison data.

```bash
# Example curl test
curl -s http://localhost:8000/health | jq
curl -s -F "file=@data/curated/pdfs/<contract>.pdf" \
  "http://localhost:8000/extract?parser=gemini-pdf" | jq
curl -s http://localhost:8000/metrics | jq '.overall'
```

### Containerize with Docker

```bash
docker build -t doc-intel:local .
docker run --rm -p 8080:8080 -e GEMINI_API_KEY="$GEMINI_API_KEY" doc-intel:local
```

> **Note:** The container defaults `DEFAULT_PARSER=gemini-pdf` and `PORT=8080` so container cold starts stay fast and memory stays lightweight. Passing `?parser=docling` works in-container as well when higher memory limits are configured.

### Deploy to AWS ECS Fargate (ECR + SSM Parameter Store)

1. **Create ECR repo, IAM execution role, SSM secret, log group, and security group** (one-time setup):
   ```bash
   aws ecr create-repository --repository-name doc-intel-api --region us-east-1
   aws iam create-role --role-name ecsTaskExecutionRole \
     --assume-role-policy-document '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ecs-tasks.amazonaws.com"},"Action":"sts:AssumeRole"}]}'
   aws iam attach-role-policy --role-name ecsTaskExecutionRole \
     --policy-arn arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy
   aws ssm put-parameter --region us-east-1 --name /doc-intel/GEMINI_API_KEY \
     --type SecureString --value "<YOUR_GEMINI_API_KEY>" --overwrite
   aws logs create-log-group --region us-east-1 --log-group-name /ecs/doc-intel-api
   ```

2. **Build (`linux/amd64`) and push image to ECR**:
   ```bash
   aws ecr get-login-password --region us-east-1 \
     | docker login --username AWS --password-stdin <AWS_ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com
   docker build --platform linux/amd64 -t <AWS_ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/doc-intel-api:latest .
   docker push <AWS_ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/doc-intel-api:latest
   ```

3. **Register ECS Fargate task definition (`doc-intel-api`) & create the service**:
   ```bash
   aws ecs create-cluster --cluster-name doc-intel-cluster --region us-east-1
   aws ecs register-task-definition --region us-east-1 --cli-input-json file://task-def.json
   aws ecs create-service --region us-east-1 --cluster doc-intel-cluster \
     --service-name doc-intel-api --task-definition doc-intel-api \
     --desired-count 1 --launch-type FARGATE \
     --network-configuration 'awsvpcConfiguration={subnets=[<SUBNET_1>,<SUBNET_2>],securityGroups=[<SG_ID>],assignPublicIp=ENABLED}'
   ```

4. **Pause billing when not demoing** (scale down to 0 tasks):
   ```bash
   aws ecs update-service --region us-east-1 --cluster doc-intel-cluster \
     --service doc-intel-api --desired-count 0
   ```

## What I'd Change at 100x Scale

1. **Async job queue instead of synchronous `POST /extract`**: Move extraction to Amazon SQS + ECS/Fargate workers so large 50+ page PDFs return `202 Accepted` with a job ID instead of holding HTTP connections open.
2. **Object storage for PDFs and artifacts**: Upload raw PDFs and JSON outputs to Amazon S3 via presigned URLs instead of container-local temp files and local `outputs/`.
3. **Client-server analytics DB instead of local DuckDB**: DuckDB enforces single-writer file locks; at multi-replica scale, write run telemetry to Amazon RDS (Postgres) for OLTP operational state and S3 + Athena / Iceberg for analytical evals.
4. **Smart PDF complexity router**: Run a cheap `pypdf` char-density pre-check (`< 200` chars/page or complex multi-column tables) to route clean digital PDFs through low-token text extraction and messy/scanned PDFs through multimodal Gemini PDF.
5. **Secrets, auth, rate limits, and CI regression gates**: Store `GEMINI_API_KEY` in AWS Secrets Manager, add API Gateway / IAM auth and per-tenant token budgets, and run a GitHub Action that fails PRs if prompt/schema edits drop micro-F1 or abstention accuracy on the golden CUAD set.
