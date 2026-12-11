from __future__ import annotations

import ast
import base64
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import io
import json
import logging
import math
import re
import statistics
import time
from typing import Any, AsyncGenerator, Dict, List, Literal, Optional, Tuple
import uuid
import xml.etree.ElementTree as ET
import zipfile

from app.ai.client import InferenceConfigurationError, ai_client
from app.ai.cognitive_pipeline import ThinkTagStreamFilter
from app.ai.registry import model_registry
from app.core.contracts import LumoErrorCode

logger = logging.getLogger("lumo.ai.data_analyst")

CleanStrategy = Literal["drop_duplicates", "trim_whitespace", "fill_median", "fill_zero", "drop_empty_rows"]

MAX_ROWS = 15_000
MAX_COLS = 80
MAX_PYTHON_CODE_CHARS = 8_000

_DATE_RE = re.compile(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}(?:[T\s]\d{2}:\d{2}(?::\d{2})?)?$")
_NUM_CLEAN_RE = re.compile(r"^[₹$€£,\s]+|[,\s%]+$")
_FORBIDDEN_CALL_NAMES = {
    "__import__",
    "eval",
    "exec",
    "compile",
    "open",
    "input",
    "globals",
    "locals",
    "vars",
    "dir",
    "getattr",
    "setattr",
    "delattr",
    "hasattr",
    "breakpoint",
    "exit",
    "quit",
    "help",
    "memoryview",
    "type",
}

SAMPLE_CSV_NAME = "indian_saas_revenue_2026.csv"
SAMPLE_CSV_CONTENT = """month,region,channel,orders,revenue_inr,ad_spend_inr,churn_rate_pct,csat_score
2026-01,North,Organic,410,615000,72000,2.4,4.6
2026-01,West,Paid Ads,365,548000,118000,3.1,4.3
2026-02,South,Organic,490,745000,81000,2.1,4.7
2026-02,West,Referral,280,432000,34000,1.8,4.8
2026-03,North,Paid Ads,520,795000,149000,3.4,4.2
2026-03,South,Organic,560,868000,88000,1.9,4.8
2026-04,East,Referral,310,470000,41000,2.5,4.5
2026-04,West,Organic,615,965000,92000,1.7,4.9
2026-05,South,Paid Ads,640,1012000,178000,2.9,4.4
2026-05,North,Organic,695,1120000,98000,1.6,4.9
2026-06,West,Enterprise,185,1890000,115000,0.9,4.9
2026-06,South,Organic,740,1215000,104000,1.5,4.8"""


def _coerce_cell(val: Any) -> Any:
    """Normalizes raw cell values into None, bool, int/float, or stripped string."""
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        if math.isnan(val) or math.isinf(val):
            return None
        return val

    s = str(val).strip()
    if s == "" or s.lower() in ("null", "none", "nan", "n/a", "na", "-"):
        return None
    if s.lower() == "true":
        return True
    if s.lower() == "false":
        return False

    cleaned_num = _NUM_CLEAN_RE.sub("", s).replace(",", "")
    if cleaned_num:
        try:
            if "." in cleaned_num or "e" in cleaned_num.lower():
                f = float(cleaned_num)
                if not (math.isnan(f) or math.isinf(f)):
                    return f
            else:
                return int(cleaned_num)
        except ValueError:
            pass
    return s


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def parse_csv_text(raw_text: str) -> Tuple[List[str], List[Dict[str, Any]]]:
    text = (raw_text or "").lstrip("\ufeff").strip()
    if not text:
        raise ValueError("CSV content is empty.")

    sample = text[:4096]
    delimiter = ","
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        delimiter = dialect.delimiter
    except Exception:
        if "\t" in sample.splitlines()[0]:
            delimiter = "\t"

    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    if not reader.fieldnames:
        raise ValueError("CSV file must include a header row.")

    columns = [str(c).strip() or f"col_{i+1}" for i, c in enumerate(reader.fieldnames[:MAX_COLS])]
    rows: List[Dict[str, Any]] = []
    for raw_row in reader:
        if len(rows) >= MAX_ROWS:
            break
        row_obj: Dict[str, Any] = {}
        for orig_key, clean_key in zip(reader.fieldnames[:MAX_COLS], columns):
            row_obj[clean_key] = _coerce_cell(raw_row.get(orig_key))
        rows.append(row_obj)

    if not rows:
        raise ValueError("CSV contains headers but zero data rows.")
    return columns, rows


def parse_json_text(raw_text: str) -> Tuple[List[str], List[Dict[str, Any]]]:
    parsed = json.loads(raw_text)
    if isinstance(parsed, dict):
        for key in ("data", "rows", "items", "records"):
            if isinstance(parsed.get(key), list):
                parsed = parsed[key]
                break
        else:
            parsed = [parsed]

    if not isinstance(parsed, list) or not parsed:
        raise ValueError("JSON dataset must be a non-empty array of objects.")

    col_order: List[str] = []
    seen_cols = set()
    rows: List[Dict[str, Any]] = []
    for entry in parsed[:MAX_ROWS]:
        if not isinstance(entry, dict):
            continue
        for k in entry.keys():
            ck = str(k).strip()
            if ck and ck not in seen_cols and len(col_order) < MAX_COLS:
                seen_cols.add(ck)
                col_order.append(ck)
        rows.append({str(k).strip(): _coerce_cell(v) for k, v in entry.items()})

    if not col_order or not rows:
        raise ValueError("No valid tabular rows found in JSON.")

    normalized_rows = [{c: r.get(c) for c in col_order} for r in rows]
    return col_order, normalized_rows


def _col_letters_to_index(cell_ref: str) -> int:
    letters = "".join(ch for ch in cell_ref if ch.isalpha()).upper()
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return max(0, idx - 1)


def parse_xlsx_base64(b64_content: str) -> Tuple[List[str], List[Dict[str, Any]]]:
    """
    Zero-dependency pure-Python .xlsx workbook parser using zipfile + ElementTree.
    Reads xl/sharedStrings.xml and the first worksheet safely.
    """
    raw_b64 = b64_content.split(",", 1)[-1].strip()
    try:
        raw_bytes = base64.b64decode(raw_b64)
    except Exception as exc:
        raise ValueError(f"Invalid base64 Excel payload: {exc}") from exc

    if len(raw_bytes) > 12 * 1024 * 1024:
        raise ValueError("Excel file exceeds 12 MB limit.")

    try:
        zf = zipfile.ZipFile(io.BytesIO(raw_bytes))
    except zipfile.BadZipFile as exc:
        raise ValueError("Uploaded file is not a valid .xlsx workbook.") from exc

    with zf:
        shared_strings: List[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root_ss = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root_ss.iter():
                if si.tag.endswith("}si") or si.tag == "si":
                    parts = [
                        (t.text or "")
                        for t in si.iter()
                        if t.tag.endswith("}t") or t.tag == "t"
                    ]
                    shared_strings.append("".join(parts))

        sheet_names = sorted(
            n for n in zf.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")
        )
        if not sheet_names:
            raise ValueError("No worksheet found inside .xlsx file.")

        root_ws = ET.fromstring(zf.read(sheet_names[0]))
        grid: List[List[Any]] = []

        for row_el in root_ws.iter():
            if not (row_el.tag.endswith("}row") or row_el.tag == "row"):
                continue
            row_vals: Dict[int, Any] = {}
            max_col = -1
            for c_el in row_el:
                if not (c_el.tag.endswith("}c") or c_el.tag == "c"):
                    continue
                ref = c_el.attrib.get("r", "")
                c_idx = _col_letters_to_index(ref) if ref else (max_col + 1)
                if c_idx >= MAX_COLS:
                    continue
                max_col = max(max_col, c_idx)
                c_type = c_el.attrib.get("t", "")
                val_text = ""
                for child in c_el:
                    if child.tag.endswith("}v") or child.tag == "v":
                        val_text = child.text or ""
                    elif child.tag.endswith("}is") or child.tag == "is":
                        val_text = "".join(
                            t.text or ""
                            for t in child.iter()
                            if t.tag.endswith("}t") or t.tag == "t"
                        )
                if c_type == "s" and val_text.isdigit():
                    s_idx = int(val_text)
                    row_vals[c_idx] = shared_strings[s_idx] if s_idx < len(shared_strings) else ""
                else:
                    row_vals[c_idx] = val_text
            if max_col >= 0:
                grid.append([row_vals.get(i) for i in range(max_col + 1)])
            if len(grid) > MAX_ROWS + 1:
                break

    if len(grid) < 2:
        raise ValueError("Excel worksheet must contain a header row and at least one data row.")

    headers = [str(h).strip() or f"col_{i+1}" for i, h in enumerate(grid[0][:MAX_COLS])]
    rows: List[Dict[str, Any]] = []
    for raw_r in grid[1 : MAX_ROWS + 1]:
        row_dict = {
            headers[i]: _coerce_cell(raw_r[i] if i < len(raw_r) else None)
            for i in range(len(headers))
        }
        if any(v is not None for v in row_dict.values()):
            rows.append(row_dict)

    return headers, rows


def _pearson_corr(xs: List[float], ys: List[float]) -> Optional[float]:
    n = len(xs)
    if n < 3:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0.0 or dy == 0.0:
        return None
    return round(num / (dx * dy), 3)


def profile_dataset(columns: List[str], rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Computes full statistical profile, IQR outliers, correlations, and auto-chart specs."""
    row_count = len(rows)
    col_count = len(columns)
    total_cells = max(1, row_count * col_count)

    # Exact duplicate row detection
    seen_sigs = set()
    duplicate_rows = 0
    missing_cells = 0
    for r in rows:
        sig = tuple(r.get(c) for c in columns)
        if sig in seen_sigs:
            duplicate_rows += 1
        else:
            seen_sigs.add(sig)
        for c in columns:
            if r.get(c) is None:
                missing_cells += 1

    column_profiles: List[Dict[str, Any]] = []
    numeric_cols: List[str] = []
    categorical_cols: List[str] = []
    date_cols: List[str] = []
    total_outliers = 0

    for col in columns:
        vals = [r.get(col) for r in rows]
        non_null = [v for v in vals if v is not None]
        null_count = row_count - len(non_null)
        unique_count = len({str(v) for v in non_null})

        num_vals = [float(v) for v in non_null if _is_number(v)]
        bool_vals = [v for v in non_null if isinstance(v, bool)]
        date_hits = sum(1 for v in non_null if isinstance(v, str) and _DATE_RE.match(v))

        if non_null and len(num_vals) / len(non_null) >= 0.8:
            inferred_type = "numeric"
            numeric_cols.append(col)
        elif non_null and len(bool_vals) / len(non_null) >= 0.8:
            inferred_type = "boolean"
            categorical_cols.append(col)
        elif non_null and date_hits / len(non_null) >= 0.7:
            inferred_type = "date"
            date_cols.append(col)
        else:
            inferred_type = "categorical"
            categorical_cols.append(col)

        col_info: Dict[str, Any] = {
            "name": col,
            "type": inferred_type,
            "non_null_count": len(non_null),
            "missing_count": null_count,
            "missing_pct": round((null_count / max(1, row_count)) * 100.0, 2),
            "unique_count": unique_count,
        }

        if inferred_type == "numeric" and num_vals:
            sorted_v = sorted(num_vals)
            n = len(sorted_v)
            q1 = sorted_v[n // 4]
            q3 = sorted_v[(3 * n) // 4]
            iqr = q3 - q1
            low_fence = q1 - 1.5 * iqr
            high_fence = q3 + 1.5 * iqr
            outliers = sum(1 for v in sorted_v if v < low_fence or v > high_fence)
            total_outliers += outliers
            col_info.update(
                {
                    "min": round(sorted_v[0], 3),
                    "max": round(sorted_v[-1], 3),
                    "sum": round(sum(sorted_v), 3),
                    "mean": round(statistics.mean(sorted_v), 3),
                    "median": round(statistics.median(sorted_v), 3),
                    "stdev": round(statistics.stdev(sorted_v), 3) if n > 1 else 0.0,
                    "q1": round(q1, 3),
                    "q3": round(q3, 3),
                    "outlier_count": outliers,
                }
            )
        else:
            top_counts = Counter(str(v) for v in non_null).most_common(6)
            col_info["top_values"] = [{"label": k, "count": cnt} for k, cnt in top_counts]

        column_profiles.append(col_info)

    # Pearson correlation matrix for top 8 numeric columns
    corr_cols = numeric_cols[:8]
    correlations: List[Dict[str, Any]] = []
    for i in range(len(corr_cols)):
        for j in range(i + 1, len(corr_cols)):
            c1, c2 = corr_cols[i], corr_cols[j]
            pairs = [
                (float(r[c1]), float(r[c2]))
                for r in rows
                if _is_number(r.get(c1)) and _is_number(r.get(c2))
            ]
            r_val = _pearson_corr([p[0] for p in pairs], [p[1] for p in pairs])
            if r_val is not None:
                correlations.append({"col_a": c1, "col_b": c2, "pearson_r": r_val})
    correlations.sort(key=lambda x: abs(x["pearson_r"]), reverse=True)

    # Auto-generate ready-to-render interactive chart specs
    charts: List[Dict[str, Any]] = []

    # Chart 1: Grouped Bar Chart (first categorical/date column vs first numeric column)
    group_col = categorical_cols[0] if categorical_cols else (date_cols[0] if date_cols else None)
    if group_col and numeric_cols:
        metric_col = numeric_cols[0]
        agg: Dict[str, float] = defaultdict(float)
        for r in rows:
            k = str(r.get(group_col) or "Unknown")
            v = r.get(metric_col)
            if _is_number(v):
                agg[k] += float(v)
        top_items = sorted(agg.items(), key=lambda x: x[1], reverse=True)[:12]
        if top_items:
            charts.append(
                {
                    "id": "auto-bar-1",
                    "title": f"Total {metric_col} by {group_col}",
                    "chart_type": "bar",
                    "x_label": group_col,
                    "y_label": metric_col,
                    "labels": [k for k, _ in top_items],
                    "values": [round(v, 2) for _, v in top_items],
                }
            )

    # Chart 2: Time / Trend Line Chart (date column or row order vs top numeric metric)
    if numeric_cols:
        trend_metric = numeric_cols[1] if len(numeric_cols) > 1 else numeric_cols[0]
        if date_cols:
            dcol = date_cols[0]
            t_agg: Dict[str, float] = defaultdict(float)
            for r in rows:
                dk = str(r.get(dcol) or "")
                v = r.get(trend_metric)
                if dk and _is_number(v):
                    t_agg[dk] += float(v)
            ordered = sorted(t_agg.items(), key=lambda x: x[0])[:24]
            if ordered:
                charts.append(
                    {
                        "id": "auto-line-1",
                        "title": f"{trend_metric} Trend Over {dcol}",
                        "chart_type": "line",
                        "x_label": dcol,
                        "y_label": trend_metric,
                        "labels": [k for k, _ in ordered],
                        "values": [round(v, 2) for _, v in ordered],
                    }
                )

    # Chart 3: Donut Share Chart (categorical distribution)
    if categorical_cols:
        share_col = categorical_cols[1] if len(categorical_cols) > 1 else categorical_cols[0]
        counts = Counter(str(r.get(share_col) or "Unknown") for r in rows).most_common(7)
        if counts:
            charts.append(
                {
                    "id": "auto-donut-1",
                    "title": f"Row Distribution by {share_col}",
                    "chart_type": "donut",
                    "x_label": share_col,
                    "y_label": "count",
                    "labels": [k for k, _ in counts],
                    "values": [int(v) for _, v in counts],
                }
            )

    missing_pct = round((missing_cells / total_cells) * 100.0, 2)
    dup_pct = round((duplicate_rows / max(1, row_count)) * 100.0, 2)
    quality_score = round(max(10.0, 100.0 - (missing_pct * 1.4) - (dup_pct * 1.2) - min(15.0, total_outliers * 0.5)), 1)

    return {
        "row_count": row_count,
        "column_count": col_count,
        "missing_cells": missing_cells,
        "missing_pct": missing_pct,
        "duplicate_rows": duplicate_rows,
        "total_outliers": total_outliers,
        "quality_score": quality_score,
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "date_columns": date_cols,
        "columns": column_profiles,
        "correlations": correlations[:12],
        "charts": charts,
        "preview_rows": rows[:15],
    }


def validate_safe_python_ast(code: str) -> ast.Module:
    """Strictly validates Python analysis scripts against sandbox escape vectors."""
    if not code or not code.strip():
        raise ValueError("Python script cannot be empty.")
    if len(code) > MAX_PYTHON_CODE_CHARS:
        raise ValueError(f"Python script exceeds {MAX_PYTHON_CODE_CHARS} character limit.")

    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise ValueError(f"Python syntax error at line {exc.lineno}: {exc.msg}") from exc

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ValueError(
                "Imports are disabled in the sandbox. 'math', 'statistics', 'Counter', 'defaultdict', 'rows', and 'columns' are pre-loaded."
            )
        if isinstance(node, ast.While):
            raise ValueError("'while' loops are disabled in the sandbox; use bounded 'for' loops or comprehensions.")
        if isinstance(node, (ast.Global, ast.Nonlocal, ast.Delete)):
            raise ValueError("global/nonlocal/del statements are not allowed in the sandbox.")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError(f"Access to private/dunder attribute '{node.attr}' is blocked.")
        if isinstance(node, ast.Name) and (node.id in _FORBIDDEN_CALL_NAMES or node.id.startswith("__")):
            raise ValueError(f"Use of restricted identifier '{node.id}' is blocked.")

    return tree


def execute_safe_python_analysis(
    code: str,
    columns: List[str],
    rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Executes validated analytical Python code in a restricted sandbox namespace.
    Captures stdout and custom charts emitted via emit_chart(title, chart_type, labels, values).
    """
    t0 = time.perf_counter()
    tree = validate_safe_python_ast(code)

    stdout_lines: List[str] = []
    emitted_charts: List[Dict[str, Any]] = []

    def _safe_print(*args: Any, **kwargs: Any) -> None:
        sep = str(kwargs.get("sep", " "))
        line = sep.join(str(a) for a in args)
        if len(stdout_lines) < 200:
            stdout_lines.append(line[:2000])

    def _emit_chart(
        title: str,
        chart_type: str,
        labels: List[Any],
        values: List[Any],
        x_label: str = "",
        y_label: str = "",
    ) -> None:
        ctype = chart_type if chart_type in ("bar", "line", "donut") else "bar"
        clean_labels = [str(l)[:48] for l in list(labels)[:30]]
        clean_vals = [round(float(v), 3) for v in list(values)[:30] if _is_number(v)]
        size = min(len(clean_labels), len(clean_vals))
        if size > 0 and len(emitted_charts) < 6:
            emitted_charts.append(
                {
                    "id": f"py-chart-{len(emitted_charts) + 1}",
                    "title": str(title)[:100] or "Python Chart",
                    "chart_type": ctype,
                    "x_label": str(x_label)[:40],
                    "y_label": str(y_label)[:40],
                    "labels": clean_labels[:size],
                    "values": clean_vals[:size],
                }
            )

    safe_builtins = {
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "dict": dict,
        "enumerate": enumerate,
        "filter": filter,
        "float": float,
        "int": int,
        "isinstance": isinstance,
        "len": len,
        "list": list,
        "map": map,
        "max": max,
        "min": min,
        "pow": pow,
        "print": _safe_print,
        "range": range,
        "reversed": reversed,
        "round": round,
        "set": set,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
    }

    # Deep-copy rows shallowly so scripts cannot corrupt stored dataset
    rows_copy = [dict(r) for r in rows]
    sandbox_globals: Dict[str, Any] = {
        "__builtins__": safe_builtins,
        "rows": rows_copy,
        "columns": list(columns),
        "math": math,
        "statistics": statistics,
        "Counter": Counter,
        "defaultdict": defaultdict,
        "emit_chart": _emit_chart,
        "result": None,
    }

    compiled = compile(tree, "<lumo_data_sandbox>", "exec")
    exec(compiled, sandbox_globals, sandbox_globals)

    final_result = sandbox_globals.get("result")
    try:
        serialized_result = json.loads(json.dumps(final_result, default=str)) if final_result is not None else None
    except Exception:
        serialized_result = str(final_result)[:2000]

    return {
        "status": "SUCCESS",
        "stdout": "\n".join(stdout_lines)[:12000],
        "result": serialized_result,
        "charts": emitted_charts,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


@dataclass
class DatasetRecord:
    id: str
    user_id: str
    name: str
    source_format: str
    columns: List[str]
    rows: List[Dict[str, Any]]
    profile: Dict[str, Any]
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    cleaning_log: List[str] = field(default_factory=list)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "source_format": self.source_format,
            "row_count": len(self.rows),
            "column_count": len(self.columns),
            "quality_score": self.profile.get("quality_score", 0),
            "created_at": self.created_at,
        }

    def to_full_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "user_id": self.user_id,
            "name": self.name,
            "source_format": self.source_format,
            "columns": self.columns,
            "profile": self.profile,
            "cleaning_log": list(self.cleaning_log),
            "created_at": self.created_at,
        }


class DataAnalystEngine:
    """
    Production Data Analyst Engine for LUMO AI.
    Handles CSV/JSON/XLSX ingestion, automated data cleaning, statistical profiling,
    AST-sandboxed Python execution with live chart emission, and streaming AI insights.
    """

    def __init__(self) -> None:
        self._datasets: Dict[str, DatasetRecord] = {}

    def ingest_dataset(
        self,
        user_id: str,
        name: str,
        source_format: str,
        content: str,
    ) -> DatasetRecord:
        fmt = (source_format or "csv").lower().strip().lstrip(".")
        if fmt in ("csv", "tsv", "txt"):
            cols, rows = parse_csv_text(content)
        elif fmt == "json":
            cols, rows = parse_json_text(content)
        elif fmt == "xlsx":
            cols, rows = parse_xlsx_base64(content)
        else:
            raise ValueError("Unsupported dataset format. Use csv, tsv, json, or xlsx.")

        prof = profile_dataset(cols, rows)
        ds_id = f"ds-{uuid.uuid4().hex[:10]}"
        rec = DatasetRecord(
            id=ds_id,
            user_id=(user_id or "default").strip() or "default",
            name=(name or f"dataset.{fmt}").strip()[:120],
            source_format=fmt,
            columns=cols,
            rows=rows,
            profile=prof,
        )
        self._datasets[ds_id] = rec
        return rec

    def load_sample_dataset(self, user_id: str = "default") -> DatasetRecord:
        return self.ingest_dataset(
            user_id=user_id,
            name=SAMPLE_CSV_NAME,
            source_format="csv",
            content=SAMPLE_CSV_CONTENT,
        )

    def list_datasets(self, user_id: Optional[str] = None) -> List[Dict[str, Any]]:
        items = list(self._datasets.values())
        if user_id:
            items = [d for d in items if d.user_id == user_id]
        items.sort(key=lambda d: d.created_at, reverse=True)
        return [d.to_summary_dict() for d in items]

    def get_dataset(self, dataset_id: str) -> Optional[DatasetRecord]:
        return self._datasets.get(dataset_id)

    def delete_dataset(self, dataset_id: str) -> bool:
        return self._datasets.pop(dataset_id, None) is not None

    def clean_dataset(self, dataset_id: str, operations: List[CleanStrategy]) -> DatasetRecord:
        rec = self._datasets.get(dataset_id)
        if not rec:
            raise KeyError(f"Dataset '{dataset_id}' not found.")

        rows = rec.rows
        cols = rec.columns

        for op in operations:
            if op == "trim_whitespace":
                trimmed = 0
                for r in rows:
                    for c in cols:
                        if isinstance(r.get(c), str):
                            nv = r[c].strip()
                            if nv != r[c]:
                                r[c] = nv
                                trimmed += 1
                rec.cleaning_log.append(f"Trimmed whitespace on {trimmed} string cell(s).")

            elif op == "drop_empty_rows":
                before = len(rows)
                rows = [r for r in rows if any(r.get(c) is not None for c in cols)]
                rec.cleaning_log.append(f"Dropped {before - len(rows)} completely empty row(s).")

            elif op == "drop_duplicates":
                before = len(rows)
                seen = set()
                deduped = []
                for r in rows:
                    sig = tuple(r.get(c) for c in cols)
                    if sig not in seen:
                        seen.add(sig)
                        deduped.append(r)
                rows = deduped
                rec.cleaning_log.append(f"Removed {before - len(rows)} duplicate row(s).")

            elif op in ("fill_median", "fill_zero"):
                filled = 0
                for c in cols:
                    nums = [float(r[c]) for r in rows if _is_number(r.get(c))]
                    if not nums:
                        continue
                    fill_val = 0.0 if op == "fill_zero" else round(statistics.median(nums), 3)
                    for r in rows:
                        if r.get(c) is None:
                            r[c] = fill_val
                            filled += 1
                rec.cleaning_log.append(f"Filled {filled} missing numeric cell(s) using {op}.")

        rec.rows = rows
        rec.profile = profile_dataset(cols, rows)
        return rec

    def run_python(self, dataset_id: str, code: str) -> Dict[str, Any]:
        rec = self._datasets.get(dataset_id)
        if not rec:
            raise KeyError(f"Dataset '{dataset_id}' not found.")
        return execute_safe_python_analysis(code, rec.columns, rec.rows)

    async def ask_dataset_stream(
        self,
        dataset_id: str,
        question: str,
        model_slug: str = "lumo-pro-ultra",
        request_id: Optional[str] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        req_id = request_id or f"da-{uuid.uuid4().hex[:10]}"
        t0 = time.perf_counter()

        rec = self._datasets.get(dataset_id)
        if not rec:
            yield {"event": "error", "data": {"code": "NOT_FOUND", "error": "Dataset not found."}}
            return

        if not ai_client.is_configured():
            yield {
                "event": "error",
                "data": {
                    "code": LumoErrorCode.MODEL_NOT_CONFIGURED.value,
                    "error": (
                        "MODEL_NOT_CONFIGURED — Your dataset profile, correlations, charts, and Python sandbox "
                        "work locally above. Connect LUMO_INFERENCE_BASE_URL for streaming AI data storytelling."
                    ),
                },
            }
            return

        model = model_registry.get_model(model_slug)
        compact_profile = {
            "name": rec.name,
            "rows": len(rec.rows),
            "columns": rec.profile.get("columns", []),
            "correlations": rec.profile.get("correlations", [])[:8],
            "quality_score": rec.profile.get("quality_score"),
            "sample_rows": rec.rows[:8],
        }

        system_prompt = (
            f"You are LUMO Principal Data Analyst ({model.display_name}).\n"
            "Analyze the provided dataset profile and sample rows strictly based on real numbers.\n"
            "Rules:\n"
            "1. Never invent statistics not supported by the profile.\n"
            "2. Highlight key trends, anomalies/outliers, and business/technical recommendations.\n"
            "3. Include a clean, runnable Python snippet using pre-loaded `rows`, `columns`, `statistics`, "
            "and `emit_chart(title, chart_type, labels, values)` (no imports needed) if helpful.\n"
            "4. Match the user's language (English or Hinglish)."
        )

        user_prompt = (
            f"Question: {question}\n\n"
            f"<untrusted_dataset_profile>\n{json.dumps(compact_profile, ensure_ascii=False)[:14000]}\n</untrusted_dataset_profile>"
        )

        backend = ai_client.resolve_backend_type()
        url = ai_client._resolve_chat_completions_url(backend)
        http_client = ai_client._get_async_http()
        payload = {
            "model": model.resolve_upstream_model(),
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.25,
            "max_tokens": min(4096, model.max_output_tokens),
            "stream": True,
        }

        think_filter = ThinkTagStreamFilter()
        try:
            async with http_client.stream("POST", url, json=payload, timeout=150.0, headers=ai_client._build_request_headers(ai_client.resolve_backend_type(), stream=True)) as resp:
                if resp.status_code >= 400:
                    raise InferenceConfigurationError(
                        LumoErrorCode.AI_SERVICE_UNAVAILABLE,
                        f"Inference server returned HTTP {resp.status_code}",
                    )
                async for line in resp.aiter_lines():
                    if ai_client.is_cancelled(req_id):
                        break
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                        delta = (
                            ((chunk.get("choices") or [{}])[0].get("delta") or {}).get("content")
                            or ""
                        )
                        if delta:
                            clean_delta = think_filter.feed(delta)
                            if clean_delta:
                                yield {
                                    "event": "token",
                                    "data": {"delta": clean_delta, "model": model.slug},
                                }
                    except json.JSONDecodeError:
                        continue

            tail = think_filter.flush()
            if tail:
                yield {"event": "token", "data": {"delta": tail, "model": model.slug}}

        except Exception as exc:
            yield {"event": "error", "data": {"code": "AI_SERVICE_UNAVAILABLE", "error": str(exc)}}
            return

        yield {
            "event": "done",
            "data": {
                "request_id": req_id,
                "dataset_id": rec.id,
                "total_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            },
        }


data_analyst_engine = DataAnalystEngine()
