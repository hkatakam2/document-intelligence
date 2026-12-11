"""DuckDB analytics store for batch runs, extracted records, and evaluation metrics."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
from pydantic import BaseModel, ConfigDict

from doc_intel.schema import ExtractionResult


class FieldEvalScore(BaseModel):
    """Evaluation score for a single (run_id, filename, field_name) slot."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    filename: str
    bucket: str | None = None
    field_name: str
    field_type: str
    gt_present: bool
    pred_present: bool
    gt_value: str | None = None
    pred_value: str | None = None
    exact_match: bool
    span_overlap_f1: float | None = None
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0
    error_type: str


class AnalyticsStore:
    """DuckDB-backed store for extraction runs, payloads, and precision/recall scores."""

    def __init__(
        self,
        db_path: Path | str = Path("data/analytics.duckdb"),
        read_only: bool = False,
    ) -> None:
        self.db_path = str(db_path)
        self.read_only = read_only
        if read_only and self.db_path != ":memory:":
            self.conn = duckdb.connect(self.db_path, read_only=True)
            return
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = duckdb.connect(self.db_path)
        self._init_schema()

    def __enter__(self) -> AnalyticsStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying DuckDB connection."""
        if self.conn is not None:
            self.conn.close()

    def _init_schema(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id VARCHAR PRIMARY KEY,
                parser VARCHAR NOT NULL,
                model VARCHAR NOT NULL,
                dataset_path VARCHAR NOT NULL,
                doc_count INTEGER NOT NULL,
                valid_count INTEGER NOT NULL DEFAULT 0,
                partial_count INTEGER NOT NULL DEFAULT 0,
                failed_count INTEGER NOT NULL DEFAULT 0,
                total_retries INTEGER NOT NULL DEFAULT 0,
                total_parse_time_s DOUBLE NOT NULL DEFAULT 0.0,
                total_extract_time_s DOUBLE NOT NULL DEFAULT 0.0,
                total_input_tokens BIGINT NOT NULL DEFAULT 0,
                total_output_tokens BIGINT NOT NULL DEFAULT 0,
                total_cost_usd DOUBLE NOT NULL DEFAULT 0.0,
                started_at VARCHAR NOT NULL,
                finished_at VARCHAR,
                notes VARCHAR
            );
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS extractions (
                run_id VARCHAR NOT NULL,
                filename VARCHAR NOT NULL,
                bucket VARCHAR,
                contract_type VARCHAR,
                parser VARCHAR NOT NULL,
                model VARCHAR NOT NULL,
                validation_status VARCHAR NOT NULL,
                error_message VARCHAR,
                attempts INTEGER NOT NULL DEFAULT 1,
                validation_errors_json VARCHAR,
                page_count INTEGER,
                parse_time_s DOUBLE,
                extract_time_s DOUBLE,
                input_tokens INTEGER,
                output_tokens INTEGER,
                estimated_cost_usd DOUBLE,
                truncated BOOLEAN,
                extracted_json VARCHAR,
                extracted_at VARCHAR NOT NULL,
                PRIMARY KEY (run_id, filename)
            );
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS eval_scores (
                run_id VARCHAR NOT NULL,
                filename VARCHAR NOT NULL,
                bucket VARCHAR,
                field_name VARCHAR NOT NULL,
                field_type VARCHAR NOT NULL,
                gt_present BOOLEAN NOT NULL,
                pred_present BOOLEAN NOT NULL,
                gt_value VARCHAR,
                pred_value VARCHAR,
                exact_match BOOLEAN NOT NULL,
                span_overlap_f1 DOUBLE,
                tp INTEGER NOT NULL,
                fp INTEGER NOT NULL,
                fn INTEGER NOT NULL,
                tn INTEGER NOT NULL,
                error_type VARCHAR NOT NULL,
                PRIMARY KEY (run_id, filename, field_name)
            );
            """
        )
        # Idempotent migrations for pre-Slice-4 DuckDB files.
        self.conn.execute(
            "ALTER TABLE runs ADD COLUMN IF NOT EXISTS partial_count INTEGER DEFAULT 0;"
        )
        self.conn.execute(
            "ALTER TABLE runs ADD COLUMN IF NOT EXISTS total_retries INTEGER DEFAULT 0;"
        )
        self.conn.execute(
            "ALTER TABLE extractions ADD COLUMN IF NOT EXISTS attempts INTEGER DEFAULT 1;"
        )
        self.conn.execute(
            "ALTER TABLE extractions ADD COLUMN IF NOT EXISTS validation_errors_json VARCHAR;"
        )

    def create_run(
        self,
        parser: str,
        model: str,
        dataset_path: str,
        doc_count: int,
        notes: str | None = None,
        run_id: str | None = None,
    ) -> str:
        """Create and persist a new batch run record, returning its run_id."""
        now = datetime.now(timezone.utc)
        assigned_id = run_id or f"{now.strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"
        self.conn.execute(
            """
            INSERT OR REPLACE INTO runs (
                run_id, parser, model, dataset_path, doc_count,
                valid_count, partial_count, failed_count, total_retries,
                total_parse_time_s, total_extract_time_s,
                total_input_tokens, total_output_tokens, total_cost_usd,
                started_at, finished_at, notes
            )
            VALUES (?, ?, ?, ?, ?, 0, 0, 0, 0, 0.0, 0.0, 0, 0, 0.0, ?, NULL, ?)
            """,
            [assigned_id, parser, model, dataset_path, doc_count, now.isoformat(), notes],
        )
        return assigned_id

    def save_extraction(
        self,
        run_id: str,
        filename: str,
        bucket: str | None,
        contract_type: str | None,
        parser: str,
        model: str,
        result: ExtractionResult | None,
        error_message: str | None = None,
    ) -> None:
        """Persist one document extraction (valid, partial, or failed) to DuckDB."""
        if result is not None and error_message is None:
            meta = result.metadata
            status = result.validation_status
            validation_errors_json = (
                json.dumps([e.model_dump() for e in result.validation_errors])
                if result.validation_errors
                else None
            )
            self.conn.execute(
                """
                INSERT OR REPLACE INTO extractions (
                    run_id, filename, bucket, contract_type, parser, model,
                    validation_status, error_message, attempts, validation_errors_json,
                    page_count, parse_time_s, extract_time_s, input_tokens,
                    output_tokens, estimated_cost_usd, truncated, extracted_json, extracted_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    run_id,
                    filename,
                    bucket,
                    contract_type,
                    parser,
                    model,
                    status,
                    meta.attempts,
                    validation_errors_json,
                    meta.page_count,
                    meta.parse_time_s,
                    meta.extract_time_s,
                    meta.input_tokens,
                    meta.output_tokens,
                    meta.estimated_cost_usd,
                    meta.truncated,
                    result.extraction.model_dump_json(),
                    meta.extracted_at,
                ],
            )
        else:
            now = datetime.now(timezone.utc).isoformat()
            self.conn.execute(
                """
                INSERT OR REPLACE INTO extractions (
                    run_id, filename, bucket, contract_type, parser, model,
                    validation_status, error_message, attempts, validation_errors_json,
                    page_count, parse_time_s, extract_time_s, input_tokens,
                    output_tokens, estimated_cost_usd, truncated, extracted_json, extracted_at
                )
                VALUES (?, ?, ?, ?, ?, ?, 'failed', ?, 1, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, ?)
                """,
                [run_id, filename, bucket, contract_type, parser, model, error_message, now],
            )

    def finalize_run(self, run_id: str) -> None:
        """Aggregate document counts, retries, latencies, tokens, and cost into the runs row."""
        finished_at = datetime.now(timezone.utc).isoformat()
        row = self.conn.execute(
            """
            SELECT
                SUM(CASE WHEN validation_status = 'valid' THEN 1 ELSE 0 END) AS valid_count,
                SUM(CASE WHEN validation_status = 'partial' THEN 1 ELSE 0 END) AS partial_count,
                SUM(CASE WHEN validation_status = 'failed' THEN 1 ELSE 0 END) AS failed_count,
                COALESCE(SUM(CASE WHEN COALESCE(attempts, 1) > 1 THEN attempts - 1 ELSE 0 END), 0) AS total_retries,
                COALESCE(SUM(parse_time_s), 0.0) AS total_parse_time_s,
                COALESCE(SUM(extract_time_s), 0.0) AS total_extract_time_s,
                COALESCE(SUM(input_tokens), 0) AS total_input_tokens,
                COALESCE(SUM(output_tokens), 0) AS total_output_tokens,
                COALESCE(SUM(estimated_cost_usd), 0.0) AS total_cost_usd
            FROM extractions
            WHERE run_id = ?
            """,
            [run_id],
        ).fetchone()

        valid_count = int(row[0] or 0) if row else 0
        partial_count = int(row[1] or 0) if row else 0
        failed_count = int(row[2] or 0) if row else 0
        total_retries = int(row[3] or 0) if row else 0
        total_parse = float(row[4] or 0.0) if row else 0.0
        total_extract = float(row[5] or 0.0) if row else 0.0
        total_in = int(row[6] or 0) if row else 0
        total_out = int(row[7] or 0) if row else 0
        total_cost = round(float(row[8] or 0.0), 6) if row else 0.0

        self.conn.execute(
            """
            UPDATE runs
            SET valid_count = ?,
                partial_count = ?,
                failed_count = ?,
                total_retries = ?,
                total_parse_time_s = ?,
                total_extract_time_s = ?,
                total_input_tokens = ?,
                total_output_tokens = ?,
                total_cost_usd = ?,
                finished_at = ?
            WHERE run_id = ?
            """,
            [
                valid_count,
                partial_count,
                failed_count,
                total_retries,
                round(total_parse, 3),
                round(total_extract, 3),
                total_in,
                total_out,
                total_cost,
                finished_at,
                run_id,
            ],
        )

    def save_eval_scores(self, scores: list[FieldEvalScore]) -> None:
        """Replace and persist evaluation scores for the run(s) present in scores."""
        if not scores:
            return
        run_ids = sorted({s.run_id for s in scores})
        for rid in run_ids:
            self.conn.execute("DELETE FROM eval_scores WHERE run_id = ?", [rid])

        self.conn.executemany(
            """
            INSERT INTO eval_scores (
                run_id, filename, bucket, field_name, field_type,
                gt_present, pred_present, gt_value, pred_value,
                exact_match, span_overlap_f1, tp, fp, fn, tn, error_type
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    s.run_id,
                    s.filename,
                    s.bucket,
                    s.field_name,
                    s.field_type,
                    s.gt_present,
                    s.pred_present,
                    s.gt_value,
                    s.pred_value,
                    s.exact_match,
                    s.span_overlap_f1,
                    s.tp,
                    s.fp,
                    s.fn,
                    s.tn,
                    s.error_type,
                )
                for s in scores
            ],
        )

    def _query_dicts(self, sql: str, params: list[Any] | None = None) -> list[dict[str, Any]]:
        cursor = self.conn.execute(sql, params or [])
        columns = [desc[0] for desc in cursor.description]
        rows = cursor.fetchall()
        return [dict(zip(columns, row)) for row in rows]

    def get_latest_run_id(self) -> str | None:
        """Return the most recently started run_id, or None if no runs exist."""
        row = self.conn.execute(
            "SELECT run_id FROM runs ORDER BY started_at DESC LIMIT 1"
        ).fetchone()
        return str(row[0]) if row else None

    def get_latest_run_id_by_parser(self, parser: str) -> str | None:
        """Return the most recently started run_id for a given parser, or None."""
        row = self.conn.execute(
            "SELECT run_id FROM runs WHERE parser = ? ORDER BY started_at DESC LIMIT 1",
            [parser],
        ).fetchone()
        return str(row[0]) if row else None

    def get_run_overall_metrics(self, run_id: str) -> dict[str, Any]:
        """Return micro-averaged accuracy and per-document latency/token/cost metrics."""
        score_rows = self._query_dicts(
            """
            SELECT
                COALESCE(SUM(tp), 0) AS tp,
                COALESCE(SUM(fp), 0) AS fp,
                COALESCE(SUM(fn), 0) AS fn,
                COALESCE(SUM(tn), 0) AS tn,
                CASE
                    WHEN COALESCE(SUM(tp), 0) + COALESCE(SUM(fp), 0) = 0 THEN NULL
                    ELSE ROUND(CAST(SUM(tp) AS DOUBLE) / (SUM(tp) + SUM(fp)), 4)
                END AS precision,
                CASE
                    WHEN COALESCE(SUM(tp), 0) + COALESCE(SUM(fn), 0) = 0 THEN NULL
                    ELSE ROUND(CAST(SUM(tp) AS DOUBLE) / (SUM(tp) + SUM(fn)), 4)
                END AS recall,
                CASE
                    WHEN 2 * COALESCE(SUM(tp), 0) + COALESCE(SUM(fp), 0) + COALESCE(SUM(fn), 0) = 0 THEN NULL
                    ELSE ROUND(CAST(2 * SUM(tp) AS DOUBLE) / (2 * SUM(tp) + SUM(fp) + SUM(fn)), 4)
                END AS f1,
                ROUND(AVG(span_overlap_f1), 4) AS avg_span_f1
            FROM eval_scores
            WHERE run_id = ?
            """,
            [run_id],
        )
        ext_rows = self._query_dicts(
            """
            SELECT
                ROUND(AVG(parse_time_s), 3) AS avg_parse_time_s,
                ROUND(AVG(extract_time_s), 3) AS avg_extract_time_s,
                ROUND(AVG(COALESCE(parse_time_s, 0.0) + COALESCE(extract_time_s, 0.0)), 3) AS avg_total_time_s,
                ROUND(AVG(input_tokens), 1) AS avg_input_tokens,
                ROUND(AVG(output_tokens), 1) AS avg_output_tokens,
                ROUND(COALESCE(SUM(estimated_cost_usd), 0.0), 6) AS total_cost_usd
            FROM extractions
            WHERE run_id = ? AND validation_status IN ('valid', 'partial')
            """,
            [run_id],
        )
        merged: dict[str, Any] = {}
        if score_rows:
            merged.update(score_rows[0])
        if ext_rows:
            merged.update(ext_rows[0])
        return merged

    def list_runs(self) -> list[dict[str, Any]]:
        """List all runs ordered newest first."""
        return self._query_dicts("SELECT * FROM runs ORDER BY started_at DESC")

    def get_run_summary(self, run_id: str) -> dict[str, Any] | None:
        """Return the runs row for a given run_id, or None if missing."""
        rows = self._query_dicts("SELECT * FROM runs WHERE run_id = ?", [run_id])
        return rows[0] if rows else None

    def get_extractions_for_run(self, run_id: str) -> list[dict[str, Any]]:
        """Return all extraction rows for a given run_id ordered by filename."""
        return self._query_dicts(
            "SELECT * FROM extractions WHERE run_id = ? ORDER BY filename",
            [run_id],
        )

    def get_field_metrics(self, run_id: str) -> list[dict[str, Any]]:
        """Return per-field precision, recall, F1, abstention accuracy, and span F1."""
        return self._query_dicts(
            """
            SELECT
                field_name,
                field_type,
                SUM(CASE WHEN gt_present THEN 1 ELSE 0 END) AS support,
                SUM(tp) AS tp,
                SUM(fp) AS fp,
                SUM(fn) AS fn,
                SUM(tn) AS tn,
                CASE
                    WHEN SUM(tp) + SUM(fp) = 0 THEN NULL
                    ELSE ROUND(CAST(SUM(tp) AS DOUBLE) / (SUM(tp) + SUM(fp)), 4)
                END AS precision,
                CASE
                    WHEN SUM(tp) + SUM(fn) = 0 THEN NULL
                    ELSE ROUND(CAST(SUM(tp) AS DOUBLE) / (SUM(tp) + SUM(fn)), 4)
                END AS recall,
                CASE
                    WHEN 2 * SUM(tp) + SUM(fp) + SUM(fn) = 0 THEN NULL
                    ELSE ROUND(CAST(2 * SUM(tp) AS DOUBLE) / (2 * SUM(tp) + SUM(fp) + SUM(fn)), 4)
                END AS f1,
                ROUND(
                    CAST(SUM(tn) AS DOUBLE) / NULLIF(
                        SUM(tn) + SUM(CASE WHEN NOT gt_present AND pred_present THEN 1 ELSE 0 END),
                        0
                    ),
                    4
                ) AS abstention_acc,
                ROUND(AVG(span_overlap_f1), 4) AS avg_span_f1
            FROM eval_scores
            WHERE run_id = ?
            GROUP BY field_name, field_type
            ORDER BY
                CASE field_type
                    WHEN 'date' THEN 1
                    WHEN 'entity' THEN 2
                    WHEN 'clause' THEN 3
                    ELSE 4
                END,
                field_name
            """,
            [run_id],
        )

    def get_field_type_metrics(self, run_id: str) -> list[dict[str, Any]]:
        """Return micro-averaged precision, recall, F1, and span F1 grouped by field_type."""
        return self._query_dicts(
            """
            SELECT
                field_type,
                SUM(CASE WHEN gt_present THEN 1 ELSE 0 END) AS support,
                SUM(tp) AS tp,
                SUM(fp) AS fp,
                SUM(fn) AS fn,
                SUM(tn) AS tn,
                CASE
                    WHEN SUM(tp) + SUM(fp) = 0 THEN NULL
                    ELSE ROUND(CAST(SUM(tp) AS DOUBLE) / (SUM(tp) + SUM(fp)), 4)
                END AS precision,
                CASE
                    WHEN SUM(tp) + SUM(fn) = 0 THEN NULL
                    ELSE ROUND(CAST(SUM(tp) AS DOUBLE) / (SUM(tp) + SUM(fn)), 4)
                END AS recall,
                CASE
                    WHEN 2 * SUM(tp) + SUM(fp) + SUM(fn) = 0 THEN NULL
                    ELSE ROUND(CAST(2 * SUM(tp) AS DOUBLE) / (2 * SUM(tp) + SUM(fp) + SUM(fn)), 4)
                END AS f1,
                ROUND(AVG(span_overlap_f1), 4) AS avg_span_f1
            FROM eval_scores
            WHERE run_id = ?
            GROUP BY field_type
            ORDER BY
                CASE field_type
                    WHEN 'date' THEN 1
                    WHEN 'entity' THEN 2
                    WHEN 'clause' THEN 3
                    ELSE 4
                END
            """,
            [run_id],
        )

    def get_bucket_metrics(self, run_id: str) -> list[dict[str, Any]]:
        """Return accuracy, latency, and cost metrics grouped by document bucket."""
        return self._query_dicts(
            """
            WITH ext_agg AS (
                SELECT
                    COALESCE(bucket, 'unknown') AS bucket,
                    COUNT(*) AS doc_count,
                    ROUND(AVG(parse_time_s), 3) AS avg_parse_time_s,
                    ROUND(AVG(extract_time_s), 3) AS avg_extract_time_s,
                    ROUND(COALESCE(SUM(estimated_cost_usd), 0.0), 6) AS total_cost_usd
                FROM extractions
                WHERE run_id = ?
                GROUP BY COALESCE(bucket, 'unknown')
            ),
            score_agg AS (
                SELECT
                    COALESCE(bucket, 'unknown') AS bucket,
                    CASE
                        WHEN SUM(tp) + SUM(fp) = 0 THEN NULL
                        ELSE ROUND(CAST(SUM(tp) AS DOUBLE) / (SUM(tp) + SUM(fp)), 4)
                    END AS precision,
                    CASE
                        WHEN SUM(tp) + SUM(fn) = 0 THEN NULL
                        ELSE ROUND(CAST(SUM(tp) AS DOUBLE) / (SUM(tp) + SUM(fn)), 4)
                    END AS recall,
                    CASE
                        WHEN 2 * SUM(tp) + SUM(fp) + SUM(fn) = 0 THEN NULL
                        ELSE ROUND(CAST(2 * SUM(tp) AS DOUBLE) / (2 * SUM(tp) + SUM(fp) + SUM(fn)), 4)
                    END AS f1
                FROM eval_scores
                WHERE run_id = ?
                GROUP BY COALESCE(bucket, 'unknown')
            )
            SELECT
                e.bucket,
                e.doc_count,
                s.precision,
                s.recall,
                s.f1,
                e.avg_parse_time_s,
                e.avg_extract_time_s,
                e.total_cost_usd
            FROM ext_agg e
            LEFT JOIN score_agg s ON e.bucket = s.bucket
            ORDER BY e.bucket
            """,
            [run_id, run_id],
        )

    def get_error_breakdown(self, run_id: str, limit: int = 15) -> list[dict[str, Any]]:
        """Return mismatched or missed field rows for error analysis."""
        return self._query_dicts(
            """
            SELECT
                filename,
                bucket,
                field_name,
                field_type,
                error_type,
                gt_value,
                pred_value,
                ROUND(span_overlap_f1, 4) AS span_overlap_f1
            FROM eval_scores
            WHERE run_id = ? AND error_type NOT IN ('tp', 'tn')
            ORDER BY
                CASE error_type
                    WHEN 'extraction_failed' THEN 1
                    WHEN 'value_mismatch' THEN 2
                    WHEN 'false_positive' THEN 3
                    WHEN 'false_negative' THEN 4
                    ELSE 5
                END,
                field_name,
                filename
            LIMIT ?
            """,
            [run_id, limit],
        )

    def get_validation_summary(self, run_id: str) -> list[dict[str, Any]]:
        """Return documents with validation failures, partial quarantines, or retries."""
        return self._query_dicts(
            """
            SELECT
                filename,
                validation_status,
                COALESCE(attempts, 1) AS attempts,
                validation_errors_json,
                error_message
            FROM extractions
            WHERE run_id = ?
              AND (validation_status != 'valid' OR COALESCE(attempts, 1) > 1)
            ORDER BY
                CASE validation_status
                    WHEN 'failed' THEN 1
                    WHEN 'partial' THEN 2
                    ELSE 3
                END,
                filename
            """,
            [run_id],
        )
