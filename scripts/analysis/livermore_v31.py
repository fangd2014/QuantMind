#!/usr/bin/env python3
"""Deterministic Livermore v3.1 daily stock-selection helpers.

The module intentionally contains no network or LLM calls.  It consumes the
point-in-time market/financial frames supplied by the daily report and emits
structured decision cards.  Missing mandatory audit inputs are represented as
``unavailable`` and can never be promoted to a buy recommendation.
"""

from __future__ import annotations

import math
import os
import re
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import yaml


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPOSITORY_ROOT / "config" / "strategy_v31.yaml"
MA_PERIODS = (5, 10, 20, 30, 60, 200)


def load_strategy_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate the configurable v3.1 baseline."""
    configured = path or os.getenv("LIVERMORE_V31_CONFIG") or DEFAULT_CONFIG_PATH
    config_path = Path(configured)
    if not config_path.is_file():
        raise FileNotFoundError(f"Livermore v3.1 config does not exist: {config_path}")
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError("Livermore v3.1 config must be a YAML mapping")

    selection = payload.get("selection") or {}
    weights = selection.get("pool_weights") or {}
    required_weights = {
        "pool1_hot_leader",
        "pool2_shrunk_bottom_first_board",
        "pool3_trend_anchor",
    }
    if set(weights) != required_weights:
        raise ValueError(
            f"selection.pool_weights must define exactly {sorted(required_weights)}"
        )
    total_weight = sum(float(value) for value in weights.values())
    if not math.isclose(total_weight, 1.0, abs_tol=1e-9):
        raise ValueError("selection.pool_weights must sum to 1.0")

    max_picks = int(selection.get("max_final_picks", 0))
    if not 1 <= max_picks <= 5:
        raise ValueError("selection.max_final_picks must be in [1, 5]")
    min_20cm = int(selection.get("min_20cm_picks", 0))
    if not 0 <= min_20cm <= max_picks:
        raise ValueError("selection.min_20cm_picks must be in [0, max_final_picks]")
    if int(selection.get("volume_profile_days", 0)) < 20:
        raise ValueError("selection.volume_profile_days must be at least 20")

    execution = payload.get("execution") or {}
    golden_range = execution.get("golden_open_pct_range") or []
    if len(golden_range) != 2 or float(golden_range[0]) >= float(golden_range[1]):
        raise ValueError("execution.golden_open_pct_range must be [low, high]")
    return payload


def is_20cm_symbol(symbol: str) -> bool:
    value = str(symbol or "").upper()
    return value.startswith("SZ300") or value.startswith("SH688")


def xueqiu_url(symbol: str) -> str:
    return f"https://xueqiu.com/S/{str(symbol).upper()}"


def normalize_symbol(symbol: Any) -> str | None:
    raw = str(symbol or "").strip().upper()
    match = re.search(r"(\d{6})", raw)
    if not match:
        return None
    code = match.group(1)
    if raw.startswith("SH") or raw.endswith(".SH") or code.startswith(("6", "9")):
        return f"SH{code}"
    if raw.startswith("BJ") or raw.endswith(".BJ") or code.startswith(("4", "8")):
        return f"BJ{code}"
    return f"SZ{code}"


def benchmark_code_for_symbol(symbol: str, config: dict[str, Any]) -> str:
    """Return the exchange/board benchmark used by the abnormal-return rules."""
    value = str(symbol).upper()
    benchmarks = config["benchmarks"]
    if value.startswith("SH688"):
        return str(benchmarks["star"])
    if value.startswith("SZ300"):
        return str(benchmarks["chinext"])
    if value.startswith("SH"):
        return str(benchmarks["sh_main"])
    return str(benchmarks["sz_main"])


def resolve_quantdb_root(configured: str | Path | None = None) -> Path | None:
    """Resolve the mounted local QuantDB directory without network access."""
    candidates = [
        Path(configured) if configured else None,
        Path(os.getenv("QM_QUANTDB_DATA_DIR", ""))
        if os.getenv("QM_QUANTDB_DATA_DIR")
        else None,
        Path("/data/quantdb"),
        Path("/app/db/quantdb"),
        Path("/app/db"),
        REPOSITORY_ROOT / "data" / "quantdb",
    ]
    for candidate in candidates:
        if candidate and candidate.is_dir():
            return candidate
    return None


def _quantdb_parquet_files(directory: Path, limit: int | None = None) -> list[Path]:
    files = sorted(directory.rglob("*.parquet")) if directory.is_dir() else []
    return files[-limit:] if limit else files


def _read_quantdb_columns(
    files: list[Path], wanted_columns: list[str]
) -> tuple[pd.DataFrame, list[str]]:
    if not files:
        return pd.DataFrame(), []
    try:
        import duckdb
    except ImportError:
        return pd.DataFrame(), []
    connection = duckdb.connect(database=":memory:")
    try:
        file_names = [str(path) for path in files]
        schema_rows = connection.execute(
            "DESCRIBE SELECT * FROM read_parquet(?, union_by_name=true)",
            [file_names],
        ).fetchall()
        available = [str(row[0]) for row in schema_rows]
        # QuantDB files are produced by more than one adapter.  Some preserve
        # vendor casing (for example ``Symbol``), so resolve requested fields
        # case-insensitively while retaining their real Parquet names.
        by_casefold = {column.casefold(): column for column in available}
        selected = list(
            dict.fromkeys(
                actual
                for column in wanted_columns
                if (actual := by_casefold.get(column.casefold())) is not None
            )
        )
        if not selected:
            return pd.DataFrame(), available
        identifiers = ", ".join(f'"{column}"' for column in selected)
        frame = connection.execute(
            f"SELECT {identifiers} FROM read_parquet(?, union_by_name=true)",
            [file_names],
        ).fetch_df()
        return frame, available
    except Exception as exc:
        # Keep the public return type compact while still making production
        # failures diagnosable through the status payloads built by callers.
        return pd.DataFrame(), [f"__read_error__:{type(exc).__name__}: {exc}"]
    finally:
        connection.close()


def _find_column(frame: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    """Return the real frame column for the first case-insensitive alias."""
    by_casefold = {str(column).casefold(): str(column) for column in frame.columns}
    return next(
        (
            actual
            for candidate in candidates
            if (actual := by_casefold.get(candidate.casefold())) is not None
        ),
        None,
    )


def _parse_quantdb_datetime(values: pd.Series) -> pd.Series:
    """Parse vendor dates without treating YYYYMMDD integers as Unix nanos."""
    result = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns]")
    if pd.api.types.is_datetime64_any_dtype(values):
        return pd.to_datetime(values, errors="coerce").dt.tz_localize(None)

    text = values.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    for pattern, date_format in ((r"\d{8}", "%Y%m%d"), (r"\d{14}", "%Y%m%d%H%M%S")):
        mask = text.str.fullmatch(pattern, na=False)
        if mask.any():
            result.loc[mask] = pd.to_datetime(
                text.loc[mask], format=date_format, errors="coerce"
            )

    remaining = result.isna() & text.notna() & (text != "")
    if remaining.any():
        result.loc[remaining] = pd.to_datetime(text.loc[remaining], errors="coerce")
    return result


def load_quantdb_index_history(
    config: dict[str, Any], data_root: str | Path | None = None
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the local SH000688 history from QuantDB index_daily partitions."""
    root = resolve_quantdb_root(data_root)
    status: dict[str, Any] = {
        "source": "quantdb/index_daily",
        "status": "unavailable",
        "reason": "QuantDB数据目录不存在",
        "file_count": 0,
    }
    if root is None:
        return pd.DataFrame(), status
    directory = root / "1_kline_data" / "index_daily"
    files = _quantdb_parquet_files(directory, limit=80)
    status["file_count"] = len(files)
    if not files:
        status["reason"] = f"{directory} 中没有Parquet文件"
        return pd.DataFrame(), status
    wanted = [
        "symbol",
        "ts_code",
        "wind_code",
        "index_code",
        "code",
        "trade_date",
        "date",
        "time",
        "dt",
        "close",
        "pct_change",
        "pct_chg",
    ]
    frame, available = _read_quantdb_columns(files, wanted)
    status["available_columns"] = available
    symbol_column = _find_column(
        frame, ("symbol", "ts_code", "wind_code", "index_code", "code")
    )
    date_column = _find_column(
        frame, ("trade_date", "date", "time", "dt")
    )
    read_error = next(
        (
            item.removeprefix("__read_error__:")
            for item in available
            if item.startswith("__read_error__:")
        ),
        None,
    )
    if read_error:
        status["reason"] = f"读取index_daily失败：{read_error}"
        return pd.DataFrame(), status
    if frame.empty or not symbol_column or not date_column or "close" not in frame:
        status["reason"] = "index_daily缺少代码、日期或收盘价字段"
        return pd.DataFrame(), status
    frame["symbol"] = frame[symbol_column].map(normalize_symbol)
    index_code = str(config["market_gate"]["tech_index_code"])
    frame = frame[frame["symbol"] == index_code].copy()
    if frame.empty:
        status["reason"] = f"index_daily未找到{index_code}"
        return pd.DataFrame(), status
    result = pd.DataFrame(
        {
            "trade_date": _parse_quantdb_datetime(frame[date_column]),
            "close": pd.to_numeric(frame["close"], errors="coerce"),
        }
    )
    result = result.dropna(subset=["trade_date", "close"]).sort_values("trade_date")
    result["pct_change"] = result["close"].pct_change(fill_method=None)
    status.update(
        {
            "status": "ok",
            "reason": None,
            "row_count": len(result),
            "latest_date": str(result["trade_date"].max().date()),
            "return_basis": "close.pct_change",
        }
    )
    return result, status


def load_quantdb_benchmark_history(
    config: dict[str, Any], data_root: str | Path | None = None
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load all exchange benchmark histories required by the abnormal rules."""
    root = resolve_quantdb_root(data_root)
    required_codes = {str(value) for value in config["benchmarks"].values()}
    status: dict[str, Any] = {
        "source": "quantdb/index_daily",
        "status": "unavailable",
        "reason": "QuantDB数据目录不存在",
        "required_codes": sorted(required_codes),
        "file_count": 0,
    }
    if root is None:
        return pd.DataFrame(), status
    directory = root / "1_kline_data" / "index_daily"
    files = _quantdb_parquet_files(directory, limit=80)
    status["file_count"] = len(files)
    if not files:
        status["reason"] = f"{directory} 中没有Parquet文件"
        return pd.DataFrame(), status
    wanted = [
        "symbol",
        "ts_code",
        "wind_code",
        "index_code",
        "code",
        "trade_date",
        "date",
        "time",
        "dt",
        "close",
        "pct_change",
        "pct_chg",
    ]
    frame, available = _read_quantdb_columns(files, wanted)
    status["available_columns"] = available
    read_error = next(
        (
            item.removeprefix("__read_error__:")
            for item in available
            if item.startswith("__read_error__:")
        ),
        None,
    )
    if read_error:
        status["reason"] = f"读取index_daily失败：{read_error}"
        return pd.DataFrame(), status
    symbol_column = _find_column(
        frame, ("symbol", "ts_code", "wind_code", "index_code", "code")
    )
    date_column = _find_column(
        frame, ("trade_date", "date", "time", "dt")
    )
    if frame.empty or not symbol_column or not date_column or "close" not in frame:
        status["reason"] = "index_daily缺少代码、日期或收盘价字段"
        return pd.DataFrame(), status
    result = pd.DataFrame(
        {
            "benchmark_code": frame[symbol_column].map(normalize_symbol),
            "trade_date": _parse_quantdb_datetime(frame[date_column]),
            "close": pd.to_numeric(frame["close"], errors="coerce"),
        }
    )
    result = result[
        result["benchmark_code"].isin(required_codes)
        & result["trade_date"].notna()
        & result["close"].notna()
    ].copy()
    if result.empty:
        status["reason"] = "index_daily未找到异动规则所需基准指数"
        return result, status
    result = result.sort_values(["benchmark_code", "trade_date"])
    result["pct_change"] = result.groupby("benchmark_code")["close"].pct_change(
        fill_method=None
    )
    found_codes = set(result["benchmark_code"].dropna().astype(str))
    missing_codes = sorted(required_codes - found_codes)
    status.update(
        {
            "status": "ok" if not missing_codes else "partial",
            "reason": (
                None
                if not missing_codes
                else f"缺少基准指数：{','.join(missing_codes)}"
            ),
            "found_codes": sorted(found_codes),
            "missing_codes": missing_codes,
            "row_count": len(result),
            "latest_date": str(result["trade_date"].max().date()),
            "return_basis": "close.pct_change",
        }
    )
    return result, status


def load_baostock_index_bundle(
    config: dict[str, Any], as_of_date: Any
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load tech-gate and abnormal-return indices through Baostock."""
    required_codes = {
        str(config["market_gate"]["tech_index_code"]),
        *(str(value) for value in config["benchmarks"].values()),
    }
    status: dict[str, Any] = {
        "source": "baostock/query_history_k_data_plus",
        "status": "unavailable",
        "required_codes": sorted(required_codes),
        "errors": {},
    }
    try:
        import baostock as bs
    except ImportError as exc:
        status["reason"] = f"baostock未安装：{exc}"
        return pd.DataFrame(), status

    end = pd.Timestamp(as_of_date).normalize()
    start = end - pd.Timedelta(days=150)
    login = bs.login()
    if login.error_code != "0":
        status["reason"] = f"baostock登录失败：{login.error_code} {login.error_msg}"
        return pd.DataFrame(), status
    frames: list[pd.DataFrame] = []
    try:
        for internal_code in sorted(required_codes):
            if not re.fullmatch(r"(?:SH|SZ)\d{6}", internal_code):
                status["errors"][internal_code] = "非法指数代码"
                continue
            baostock_code = f"{internal_code[:2].lower()}.{internal_code[2:]}"
            result = bs.query_history_k_data_plus(
                baostock_code,
                "date,close",
                start_date=start.strftime("%Y-%m-%d"),
                end_date=end.strftime("%Y-%m-%d"),
                frequency="d",
                adjustflag="3",
            )
            if result.error_code != "0":
                status["errors"][internal_code] = (
                    f"{result.error_code} {result.error_msg}"
                )
                continue
            rows: list[list[str]] = []
            while result.next():
                rows.append(result.get_row_data())
            if not rows:
                status["errors"][internal_code] = "未返回数据"
                continue
            frame = pd.DataFrame(rows, columns=result.fields)
            frame["benchmark_code"] = internal_code
            frame["trade_date"] = pd.to_datetime(frame["date"], errors="coerce")
            frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
            frames.append(
                frame[["benchmark_code", "trade_date", "close"]].dropna(
                    subset=["trade_date", "close"]
                )
            )
    finally:
        bs.logout()

    bundle = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=["benchmark_code", "trade_date", "close"])
    )
    if not bundle.empty:
        bundle = bundle.sort_values(["benchmark_code", "trade_date"])
        bundle["pct_change"] = bundle.groupby("benchmark_code")["close"].pct_change(
            fill_method=None
        )
    found_codes = (
        set(bundle["benchmark_code"].astype(str)) if not bundle.empty else set()
    )
    missing_codes = sorted(required_codes - found_codes)
    status.update(
        {
            "status": "ok"
            if not missing_codes
            else ("partial" if found_codes else "unavailable"),
            "reason": None
            if not missing_codes
            else f"缺少指数：{','.join(missing_codes)}",
            "found_codes": sorted(found_codes),
            "missing_codes": missing_codes,
            "row_count": len(bundle),
            "return_basis": "close.pct_change",
        }
    )
    return bundle, status


def load_quantdb_financial_snapshots(
    config: dict[str, Any],
    *,
    as_of_date: Any,
    data_root: str | Path | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Load latest PIT income snapshots from local QuantDB V1 files."""
    root = resolve_quantdb_root(data_root)
    status: dict[str, Any] = {
        "source": "quantdb/income",
        "status": "unavailable",
        "reason": "QuantDB数据目录不存在",
        "file_count": 0,
    }
    if root is None:
        return {}, status
    relative = str(config["audit"].get("financial_data_dir") or "").strip("/")
    directory = root / relative
    files = _quantdb_parquet_files(directory)
    status["file_count"] = len(files)
    if not files:
        status["reason"] = f"{directory} 中没有Parquet文件"
        return {}, status
    wanted = [
        "symbol",
        "ts_code",
        "wind_code",
        "code",
        "announce_ts",
        "ann_date",
        "announce_date",
        "actual_ann_dt",
        "m_anntime",
        "publish_date",
        "report_period",
        "end_date",
        "report_date",
        "m_timetag",
        "q_net_profit",
        "net_profit",
        "net_profit_incl_min_int_inc",
        "net_profit_excl_min_int_inc",
        "deduct_np",
        "net_profit_deducted",
        "deducted_net_profit",
        "net_profit_after_ded_nr_lp",
        "net_profit_yoy",
        "net_profit_yoy_pct",
    ]
    frame, available = _read_quantdb_columns(files, wanted)
    status["available_columns"] = available
    symbol_column = _find_column(frame, ("symbol", "ts_code", "wind_code", "code"))
    announce_column = None
    announce_values = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns]")
    for candidate in (
        "announce_ts",
        "actual_ann_dt",
        "ann_date",
        "announce_date",
        "m_anntime",
        "publish_date",
    ):
        actual = _find_column(frame, (candidate,))
        if actual is None:
            continue
        parsed = _parse_quantdb_datetime(frame[actual])
        if parsed.notna().any():
            announce_column = actual
            announce_values = parsed
            break
    read_error = next(
        (
            item.removeprefix("__read_error__:")
            for item in available
            if item.startswith("__read_error__:")
        ),
        None,
    )
    if read_error:
        status["reason"] = f"读取income失败：{read_error}"
        return {}, status
    if frame.empty or not symbol_column or not announce_column:
        status["reason"] = "income数据缺少股票代码或公告时间字段"
        return {}, status
    frame["_symbol"] = frame[symbol_column].map(normalize_symbol)
    frame["_announce_ts"] = announce_values
    cutoff = (
        pd.Timestamp(as_of_date) + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
    )
    frame = frame[
        frame["_symbol"].notna()
        & frame["_announce_ts"].notna()
        & (frame["_announce_ts"] <= cutoff)
    ].copy()
    if frame.empty:
        status["reason"] = (
            f"income中没有{pd.Timestamp(as_of_date).date()}前可见的财务记录"
        )
        return {}, status
    report_column = _find_column(
        frame, ("report_period", "end_date", "report_date", "m_timetag")
    )
    frame["_report_date"] = (
        _parse_quantdb_datetime(frame[report_column])
        if report_column
        else pd.NaT
    )
    explicit_q_profit_column = _find_column(
        frame, ("q_net_profit", "net_profit_excl_min_int_inc")
    )
    cumulative_profit_column = _find_column(
        frame, ("net_profit_incl_min_int_inc", "net_profit")
    )
    deduct_column = _find_column(
        frame,
        (
            "deduct_np",
            "net_profit_deducted",
            "deducted_net_profit",
            "net_profit_after_ded_nr_lp",
        ),
    )
    yoy_column = _find_column(
        frame, ("net_profit_yoy", "net_profit_yoy_pct")
    )

    def quarter_profit(history: pd.DataFrame, row: pd.Series) -> float | None:
        if explicit_q_profit_column:
            explicit = _finite(row.get(explicit_q_profit_column))
            if explicit is not None:
                return explicit
        if not cumulative_profit_column:
            return None
        report_date = row.get("_report_date")
        cumulative_profit = _finite(row.get(cumulative_profit_column))
        if pd.isna(report_date) or cumulative_profit is None:
            return None
        report_date = pd.Timestamp(report_date)
        quarter = int(report_date.month // 3)
        if quarter == 1:
            return cumulative_profit
        if quarter not in (2, 3, 4):
            return None
        previous_quarter_end = pd.Timestamp(
            year=report_date.year,
            month=(quarter - 1) * 3,
            day=1,
        ) + pd.offsets.MonthEnd(0)
        previous = history[
            history["_report_date"].dt.normalize()
            == previous_quarter_end.normalize()
        ].tail(1)
        if previous.empty:
            return None
        previous_profit = _finite(previous.iloc[-1].get(cumulative_profit_column))
        return (
            cumulative_profit - previous_profit
            if previous_profit is not None
            else None
        )
    snapshots: dict[str, dict[str, Any]] = {}
    for symbol, history in frame.groupby("_symbol"):
        if history["_report_date"].notna().any():
            history = history.sort_values(["_report_date", "_announce_ts"])
        else:
            history = history.sort_values("_announce_ts")
        row = history.iloc[-1]
        q_profit = quarter_profit(history, row)
        profit_yoy = _finite(row.get(yoy_column)) if yoy_column else None
        report_date = row.get("_report_date")
        if profit_yoy is None and q_profit is not None and pd.notna(report_date):
            prior_date = pd.Timestamp(report_date) - pd.DateOffset(years=1)
            prior = history[
                history["_report_date"].dt.normalize() == prior_date.normalize()
            ].tail(1)
            if not prior.empty:
                prior_profit = quarter_profit(history, prior.iloc[-1])
                if prior_profit not in (None, 0.0):
                    profit_yoy = (q_profit - prior_profit) / abs(prior_profit) * 100.0
        snapshots[symbol] = {
            "announce_ts": row["_announce_ts"].isoformat(),
            "report_date": (
                str(pd.Timestamp(row["_report_date"]).date())
                if pd.notna(row.get("_report_date"))
                else None
            ),
            "q_net_profit": q_profit,
            "deduct_np": _finite(row.get(deduct_column)) if deduct_column else None,
            "net_profit_yoy": profit_yoy,
        }
    status.update(
        {
            "status": "ok",
            "reason": None,
            "snapshot_count": len(snapshots),
            "announce_column": announce_column,
            "report_column": report_column,
            "explicit_q_profit_column": explicit_q_profit_column,
            "cumulative_profit_column": cumulative_profit_column,
            "deduct_column": deduct_column,
            "yoy_column": yoy_column,
            "latest_announce_date": str(frame["_announce_ts"].max().date()),
            "latest_report_date": (
                str(frame["_report_date"].max().date())
                if frame["_report_date"].notna().any()
                else None
            ),
        }
    )
    return snapshots, status


_EASTMONEY_LAST_REQUEST_AT = 0.0


def _parse_eastmoney_financial_rows(
    rows: list[dict[str, Any]], symbol: str, as_of_date: Any
) -> dict[str, Any] | None:
    """Convert Eastmoney F10 cumulative metrics into a PIT quarterly snapshot."""
    if not rows:
        return None
    frame = pd.DataFrame(rows)
    required = {"REPORT_DATE", "NOTICE_DATE", "PARENTNETPROFIT", "KCFJCXSYJLR"}
    if not required.issubset(frame.columns):
        return None
    frame["_report_date"] = pd.to_datetime(frame["REPORT_DATE"], errors="coerce")
    frame["_announce_ts"] = pd.to_datetime(frame["NOTICE_DATE"], errors="coerce")
    cutoff = pd.Timestamp(as_of_date).normalize() + pd.Timedelta(days=1)
    frame = frame[
        frame["_report_date"].notna()
        & frame["_announce_ts"].notna()
        & (frame["_announce_ts"] < cutoff)
    ].copy()
    if frame.empty:
        return None
    frame = frame.sort_values(["_report_date", "_announce_ts"])
    frame = frame.drop_duplicates("_report_date", keep="last")
    row = frame.iloc[-1]

    def single_quarter(column: str, current: pd.Series) -> float | None:
        value = _finite(current.get(column))
        report_date = pd.Timestamp(current["_report_date"])
        if value is None:
            return None
        quarter = report_date.month // 3
        if quarter == 1:
            return value
        previous_end = pd.Timestamp(
            report_date.year, (quarter - 1) * 3, 1
        ) + pd.offsets.MonthEnd(0)
        previous = frame[frame["_report_date"].dt.normalize() == previous_end].tail(1)
        previous_value = _finite(previous.iloc[-1].get(column)) if not previous.empty else None
        return value - previous_value if previous_value is not None else None

    q_profit = single_quarter("PARENTNETPROFIT", row)
    deduct_np = single_quarter("KCFJCXSYJLR", row)
    profit_yoy = _finite(row.get("DJD_DPNP_YOY"))
    return {
        "symbol": symbol,
        "source": "eastmoney_f10",
        "announce_ts": pd.Timestamp(row["_announce_ts"]).isoformat(),
        "report_date": str(pd.Timestamp(row["_report_date"]).date()),
        "q_net_profit": q_profit,
        "deduct_np": deduct_np,
        "net_profit_yoy": profit_yoy,
    }


def load_eastmoney_financial_snapshot(
    symbol: str,
    as_of_date: Any,
    *,
    cache_dir: str | Path | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Fetch one PIT financial snapshot from Eastmoney with daily disk caching."""
    normalized = normalize_symbol(symbol)
    status: dict[str, Any] = {"source": "eastmoney_f10", "status": "unavailable"}
    if not normalized:
        status["reason"] = f"非法股票代码：{symbol}"
        return None, status
    report_day = str(pd.Timestamp(as_of_date).date())
    cache_path = Path(cache_dir) / f"{normalized}.json" if cache_dir else None
    if cache_path and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("as_of_date") == report_day and cached.get("snapshot"):
                status.update({"status": "ok", "cached": True})
                return cached["snapshot"], status
        except (OSError, ValueError, json.JSONDecodeError):
            pass

    suffix = normalized[2:]
    secucode = f"{suffix}.{normalized[:2]}"
    params = urllib.parse.urlencode(
        {
            "reportName": "RPT_F10_FINANCE_MAINFINADATA",
            "columns": "ALL",
            "filter": f'(SECUCODE="{secucode}")',
            "pageNumber": "1",
            "pageSize": "12",
            "sortTypes": "-1",
            "sortColumns": "REPORT_DATE",
            "source": "HSF10",
            "client": "PC",
        }
    )
    url = f"https://datacenter.eastmoney.com/securities/api/data/v1/get?{params}"
    global _EASTMONEY_LAST_REQUEST_AT
    delay = 1.1 - (time.monotonic() - _EASTMONEY_LAST_REQUEST_AT)
    if delay > 0:
        time.sleep(delay)
    try:
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0", "Referer": "https://data.eastmoney.com/"},
        )
        with urllib.request.urlopen(request, timeout=20) as response:
            payload = json.loads(response.read().decode("utf-8"))
        _EASTMONEY_LAST_REQUEST_AT = time.monotonic()
        rows = ((payload.get("result") or {}).get("data") or [])
        snapshot = _parse_eastmoney_financial_rows(rows, normalized, as_of_date)
        if not snapshot:
            status["reason"] = "东方财富未返回荐股日前可用的完整财务记录"
            return None, status
        status.update(
            {
                "status": "ok",
                "cached": False,
                "report_date": snapshot["report_date"],
                "announce_ts": snapshot["announce_ts"],
            }
        )
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            temp_path = cache_path.with_suffix(".tmp")
            temp_path.write_text(
                json.dumps(
                    {"as_of_date": report_day, "snapshot": snapshot},
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            temp_path.replace(cache_path)
        return snapshot, status
    except Exception as exc:
        _EASTMONEY_LAST_REQUEST_AT = time.monotonic()
        status["reason"] = f"东方财富请求失败：{type(exc).__name__}: {exc}"
        return None, status


def _finite(value: Any, default: float | None = None) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def prepare_livermore_features(
    history: pd.DataFrame,
    config: dict[str, Any],
    benchmark_history: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Add six MAs, benchmark-relative abnormal returns and volume metrics."""
    required = {
        "trade_date",
        "symbol",
        "open",
        "high",
        "low",
        "close",
        "amount",
        "pct_return",
    }
    missing = required - set(history.columns)
    if missing:
        raise ValueError(f"Livermore history is missing columns: {sorted(missing)}")

    frame = history.copy().sort_values(["symbol", "trade_date"])
    grouped = frame.groupby("symbol", group_keys=False)
    for period in MA_PERIODS:
        frame[f"ma{period}_v31"] = grouped["close"].transform(
            lambda values, window=period: values.rolling(
                window, min_periods=window
            ).mean()
        )
    frame["amount_ma20_v31"] = grouped["amount"].transform(
        lambda values: values.rolling(20, min_periods=20).mean()
    )
    frame["ret3_v31"] = grouped["close"].pct_change(3, fill_method=None)
    frame["ret10_v31"] = grouped["close"].pct_change(10, fill_method=None)
    frame["ma20_slope5_v31"] = frame["ma20_v31"] / grouped["ma20_v31"].shift(5) - 1
    frame["prior_pct1_v31"] = grouped["pct_return"].shift(1)
    frame["prior_pct2_v31"] = grouped["pct_return"].shift(2)
    frame["prior_amount1_v31"] = grouped["amount"].shift(1)

    if "market_weight" in frame:
        valid_weight = pd.to_numeric(frame["market_weight"], errors="coerce").where(
            lambda values: values > 0
        )
    else:
        valid_weight = pd.Series(np.nan, index=frame.index)
    frame["_v31_weight"] = valid_weight.fillna(1.0)

    frame["benchmark_code_v31"] = frame["symbol"].map(
        lambda symbol: benchmark_code_for_symbol(str(symbol), config)
    )
    frame["benchmark_daily_v31"] = np.nan
    frame["benchmark_ret3_v31"] = np.nan
    frame["benchmark_ret10_v31"] = np.nan
    if benchmark_history is not None and not benchmark_history.empty:
        benchmark = benchmark_history.copy()
        benchmark["trade_date"] = pd.to_datetime(
            benchmark["trade_date"], errors="coerce"
        )
        if "benchmark_code" not in benchmark:
            raise ValueError("benchmark_history is missing benchmark_code")
        benchmark["benchmark_code"] = benchmark["benchmark_code"].map(normalize_symbol)
        benchmark["close"] = pd.to_numeric(benchmark.get("close"), errors="coerce")
        benchmark = benchmark.dropna(
            subset=["trade_date", "benchmark_code", "close"]
        ).sort_values(["benchmark_code", "trade_date"])
        benchmark["pct_change"] = benchmark.groupby("benchmark_code")[
            "close"
        ].pct_change(fill_method=None)
        for window in (3, 10):
            benchmark[f"benchmark_ret{window}_v31"] = benchmark.groupby(
                "benchmark_code", group_keys=False
            )["pct_change"].transform(
                lambda values, period=window: (
                    (1 + values).rolling(period, min_periods=period).apply(np.prod) - 1
                )
            )
        benchmark = benchmark.rename(
            columns={
                "benchmark_code": "benchmark_code_v31",
                "pct_change": "benchmark_daily_loaded_v31",
            }
        )
        columns = [
            "trade_date",
            "benchmark_code_v31",
            "benchmark_daily_loaded_v31",
            "benchmark_ret3_v31",
            "benchmark_ret10_v31",
        ]
        frame = frame.drop(
            columns=[
                "benchmark_daily_v31",
                "benchmark_ret3_v31",
                "benchmark_ret10_v31",
            ]
        ).merge(
            benchmark[columns],
            on=["trade_date", "benchmark_code_v31"],
            how="left",
        )
        frame = frame.rename(
            columns={"benchmark_daily_loaded_v31": "benchmark_daily_v31"}
        )
    frame["abnormal3_v31"] = frame["ret3_v31"] - frame["benchmark_ret3_v31"]
    frame["abnormal10_v31"] = frame["ret10_v31"] - frame["benchmark_ret10_v31"]

    selection = config["selection"]
    minimum_days = int(selection["minimum_history_days"])
    frame = frame.sort_values(["symbol", "trade_date"]).reset_index(drop=True)
    grouped = frame.groupby("symbol", group_keys=False)
    frame["history_days_v31"] = grouped.cumcount() + 1
    frame["history_ready_v31"] = frame["history_days_v31"] >= minimum_days
    return frame.drop(columns=["_v31_weight"])


def compute_volume_profile_overhang(
    history: pd.DataFrame,
    current_close: float,
    *,
    lookback: int,
    bin_pct: float,
) -> dict[str, float | int | None]:
    """Find the nearest significant price/amount cluster above current price."""
    recent = history.tail(lookback).copy()
    price = (
        pd.to_numeric(recent["high"], errors="coerce")
        + pd.to_numeric(recent["low"], errors="coerce")
        + pd.to_numeric(recent["close"], errors="coerce")
    ) / 3.0
    amount = pd.to_numeric(recent["amount"], errors="coerce")
    valid = price.notna() & amount.notna() & (price > 0) & (amount > 0)
    price = price[valid]
    amount = amount[valid]
    if len(price) < lookback:
        return {
            "overhang_upside_pct": None,
            "resistance_low": None,
            "resistance_high": None,
            "profile_observations": int(len(price)),
        }

    step = math.log1p(float(bin_pct) / 100.0)
    bucket = np.floor(np.log(price) / step).astype(int)
    profile = (
        pd.DataFrame({"bucket": bucket, "amount": amount})
        .groupby("bucket", as_index=False)["amount"]
        .sum()
    )
    profile["low"] = np.exp(profile["bucket"] * step)
    profile["high"] = np.exp((profile["bucket"] + 1) * step)
    above = profile[profile["low"] > current_close].copy()
    if above.empty:
        return {
            "overhang_upside_pct": 999.0,
            "resistance_low": None,
            "resistance_high": None,
            "profile_observations": int(len(price)),
        }
    significant_cut = float(profile["amount"].quantile(0.75))
    significant = above[above["amount"] >= significant_cut]
    target = (
        (significant if not significant.empty else above).sort_values("low").iloc[0]
    )
    upside = (float(target["low"]) / float(current_close) - 1.0) * 100.0
    return {
        "overhang_upside_pct": float(upside),
        "resistance_low": float(target["low"]),
        "resistance_high": float(target["high"]),
        "profile_observations": int(len(price)),
    }


def evaluate_tech_gate(
    index_history: pd.DataFrame | None,
    config: dict[str, Any],
    as_of_date: Any | None = None,
) -> dict[str, Any]:
    gate_config = config["market_gate"]
    required_period = int(gate_config["ma_period"])
    index_code = str(gate_config["tech_index_code"])
    if index_history is None or index_history.empty:
        return {
            "index_code": index_code,
            "status": "unavailable",
            "allow_tech_entry": False,
            "reason": "科创50行情不可用，科技类右侧开仓冻结",
            "close": None,
            "ma": None,
            "pct_change": None,
        }
    frame = index_history.copy()
    frame["trade_date"] = pd.to_datetime(frame["trade_date"], errors="coerce")
    if as_of_date is not None:
        cutoff = pd.Timestamp(as_of_date).normalize()
        frame = frame[frame["trade_date"] <= cutoff].copy()
    frame = frame.sort_values("trade_date")
    frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
    frame["pct_change"] = frame["close"].pct_change(fill_method=None)
    frame["ma"] = (
        frame["close"].rolling(required_period, min_periods=required_period).mean()
    )
    latest = frame.dropna(subset=["close", "ma", "pct_change"]).tail(1)
    if latest.empty:
        return {
            "index_code": index_code,
            "status": "unavailable",
            "allow_tech_entry": False,
            "reason": f"科创50不足{required_period}个有效交易日，科技类右侧开仓冻结",
            "close": None,
            "ma": None,
            "pct_change": None,
        }
    row = latest.iloc[0]
    if as_of_date is not None and pd.Timestamp(row["trade_date"]).normalize() != cutoff:
        return {
            "index_code": index_code,
            "status": "unavailable",
            "allow_tech_entry": False,
            "reason": (
                f"科创50最新日期{pd.Timestamp(row['trade_date']).date()}与"
                f"荐股日期{cutoff.date()}不一致，科技类右侧开仓冻结"
            ),
            "close": float(row["close"]),
            "ma": float(row["ma"]),
            "pct_change": float(row["pct_change"]),
            "trade_date": str(pd.Timestamp(row["trade_date"]).date()),
        }
    max_drop = float(gate_config["max_single_day_drop_pct"]) / 100.0
    below_ma = float(row["close"]) < float(row["ma"])
    sharp_drop = float(row["pct_change"]) < max_drop
    blocked = below_ma or sharp_drop
    reasons = []
    if below_ma:
        reasons.append(f"收盘低于MA{required_period}")
    if sharp_drop:
        reasons.append(f"单日跌幅{float(row['pct_change']):.2%}低于{max_drop:.2%}门槛")
    return {
        "index_code": index_code,
        "status": "defensive" if blocked else "open",
        "allow_tech_entry": not blocked,
        "reason": "；".join(reasons) if reasons else "科创50总开关允许科技类右侧开仓",
        "close": float(row["close"]),
        "ma": float(row["ma"]),
        "pct_change": float(row["pct_change"]),
        "trade_date": str(pd.Timestamp(row["trade_date"]).date()),
    }


def _is_tech_industry(industry_name: str, config: dict[str, Any]) -> bool:
    keywords = config["market_gate"].get("tech_industry_keywords") or []
    return any(str(keyword) in str(industry_name) for keyword in keywords)


def _financial_audit(
    snapshot: dict[str, Any] | None,
    config: dict[str, Any],
    as_of_date: Any,
) -> tuple[str, list[str], list[str]]:
    audit = config["audit"]
    if not snapshot:
        return "unavailable", [], ["缺少Point-in-Time财务快照"]
    veto: list[str] = []
    warnings: list[str] = []
    cutoff = pd.Timestamp(as_of_date).normalize()
    announce_ts = pd.to_datetime(snapshot.get("announce_ts"), errors="coerce")
    report_date = pd.to_datetime(snapshot.get("report_date"), errors="coerce")
    if pd.isna(announce_ts):
        warnings.append("财务快照缺少有效公告时间")
    elif pd.Timestamp(announce_ts).normalize() > cutoff:
        warnings.append("财务快照公告时间晚于荐股日，存在未来数据")
    if pd.isna(report_date):
        warnings.append("财务快照缺少有效报告期")
    elif audit.get("require_latest_financial_report", True):
        if cutoff.month >= 11:
            expected_report = pd.Timestamp(cutoff.year, 9, 30)
        elif cutoff.month >= 9:
            expected_report = pd.Timestamp(cutoff.year, 6, 30)
        elif cutoff.month >= 5:
            expected_report = pd.Timestamp(cutoff.year, 3, 31)
        else:
            expected_report = pd.Timestamp(cutoff.year - 1, 9, 30)
        if pd.Timestamp(report_date).normalize() < expected_report:
            warnings.append(
                f"财务报告期{pd.Timestamp(report_date).date()}早于应有"
                f"{expected_report.date()}，信息未更新"
            )
    q_profit = _finite(snapshot.get("q_net_profit"))
    deduct_np = _finite(snapshot.get("deduct_np"))
    profit_yoy = _finite(snapshot.get("net_profit_yoy"))
    if audit.get("forbid_q_single_loss") and q_profit is not None and q_profit < 0:
        veto.append("最新已披露单季归母净利润为负")
    if audit.get("forbid_deduct_np_loss") and deduct_np is not None and deduct_np < 0:
        veto.append("最新已披露扣非净利润为负")
    decline_cut = float(audit["max_net_profit_yoy_decline_pct"])
    if profit_yoy is not None and profit_yoy <= decline_cut:
        veto.append(f"归母净利润同比{profit_yoy:.1f}%低于{decline_cut:.1f}%")
    if q_profit is None:
        warnings.append("财务快照缺少单季净利润字段")
    if deduct_np is None:
        warnings.append("财务快照缺少扣非净利润字段")
    if profit_yoy is None:
        warnings.append("财务快照缺少归母净利润同比字段")
    status = "veto" if veto else ("unavailable" if warnings else "pass")
    return status, veto, warnings


def _pool_scores(
    row: pd.Series,
    history: pd.DataFrame,
    industry_score: float,
    z5: float,
    config: dict[str, Any],
) -> dict[str, float]:
    amount_ratio = float(row["amount"] / row["amount_ma5_calc"])
    price_range = float(row["high"] - row["low"])
    close_pos = (
        float((row["close"] - row["low"]) / price_range) if price_range > 0 else 0.5
    )
    ret20 = float(row["ret20_calc"])
    scores: dict[str, float] = {}
    if (
        z5 > 1.0
        and amount_ratio >= 1.05
        and close_pos >= 0.70
        and row["close"] > row["ma5_v31"]
    ):
        scores["pool1_hot_leader"] = min(
            100.0,
            0.45 * industry_score
            + 18.0 * min(z5 / 3.0, 1.0)
            + 18.0 * min(amount_ratio / 2.5, 1.0)
            + 19.0 * close_pos,
        )

    limit_threshold = 0.195 if is_20cm_symbol(str(row["symbol"])) else 0.095
    prior = history.tail(6).iloc[:-1]
    prior_amount = pd.to_numeric(prior["amount"], errors="coerce")
    prior_quiet = (
        not prior_amount.empty
        and _finite(row.get("amount_ma20_v31"), 0.0) > 0
        and float(prior_amount.mean()) <= float(row["amount_ma20_v31"]) * 0.9
    )
    prior_day_limit = _finite(row.get("prior_pct1_v31"), 0.0) >= limit_threshold
    if (
        float(row["pct_return"]) >= limit_threshold
        and amount_ratio >= 1.4
        and close_pos >= 0.85
        and prior_quiet
        and not prior_day_limit
    ):
        scores["pool2_shrunk_bottom_first_board"] = min(
            100.0,
            0.35 * industry_score
            + 30.0 * min(amount_ratio / 3.0, 1.0)
            + 20.0 * close_pos
            + 15.0,
        )

    trend_ready = all(pd.notna(row.get(f"ma{period}_v31")) for period in (20, 60))
    if (
        trend_ready
        and row["close"] > row["ma20_v31"] > row["ma60_v31"]
        and _finite(row.get("ma20_slope5_v31"), -1.0) > 0
        and 0.03 <= ret20 <= 0.40
        and amount_ratio >= 0.75
    ):
        alignment = sum(
            1
            for period in MA_PERIODS
            if pd.notna(row.get(f"ma{period}_v31"))
            and row["close"] > row[f"ma{period}_v31"]
        ) / len(MA_PERIODS)
        scores["pool3_trend_anchor"] = min(
            100.0,
            0.40 * industry_score
            + 30.0 * alignment
            + 20.0 * min(max(ret20, 0.0) / 0.30, 1.0)
            + 10.0 * min(amount_ratio / 1.5, 1.0),
        )
    return scores


def _audit_candidate(
    row: pd.Series,
    history: pd.DataFrame,
    industry_name: str,
    tech_gate: dict[str, Any],
    financial_snapshot: dict[str, Any] | None,
    config: dict[str, Any],
) -> dict[str, Any]:
    audit = config["audit"]
    selection = config["selection"]
    symbol = str(row["symbol"])
    is_20cm = is_20cm_symbol(symbol)
    veto: list[str] = []
    unavailable: list[str] = []
    warnings: list[str] = []

    stock_name = str(row.get("stock_name") or symbol)
    is_st_value = _finite(row.get("is_st"), 0.0) or 0.0
    if is_st_value != 0 or "ST" in stock_name.upper():
        veto.append("ST或退市风险标的")
    if (_finite(row.get("volume"), 0.0) or 0.0) <= 0:
        veto.append("停牌或成交量为零")
    if (_finite(row.get("limit_up_today"), 0.0) or 0.0) != 0:
        warnings.append("当日已涨停，次日仅按开盘区间与VWAP回踩条件执行")
    if (_finite(row.get("limit_down_today"), 0.0) or 0.0) != 0:
        veto.append("当日跌停")

    if not bool(row.get("history_ready_v31", False)):
        unavailable.append(
            f"有效历史不足{int(selection['minimum_history_days'])}个交易日"
        )
    missing_mas = [
        f"MA{period}"
        for period in MA_PERIODS
        if _finite(row.get(f"ma{period}_v31")) is None
    ]
    if missing_mas:
        unavailable.append(f"六均线数据不完整：{','.join(missing_mas)}")

    previous = history.iloc[-2] if len(history) >= 2 else None
    previous_close = _finite(previous.get("close")) if previous is not None else None
    amount_ma20 = _finite(row.get("amount_ma20_v31"))
    amount_ratio20 = (
        float(row["amount"]) / amount_ma20
        if amount_ma20 is not None and amount_ma20 > 0
        else None
    )
    amplitude = (
        (float(row["high"]) - float(row["low"])) / previous_close
        if previous_close and previous_close > 0
        else None
    )
    upper_shadow = float(row["high"]) - max(float(row["open"]), float(row["close"]))
    day_range = max(float(row["high"]) - float(row["low"]), 0.0)
    upper_shadow_ratio = upper_shadow / day_range if day_range > 0 else 0.0
    huge_bearish = (
        amount_ratio20 is not None
        and amount_ratio20 >= float(audit["huge_bearish_volume_ratio"])
        and amplitude is not None
        and amplitude * 100 >= float(audit["huge_bearish_amplitude_pct"])
        and (float(row["close"]) < float(row["open"]) or upper_shadow_ratio >= 0.45)
    )
    if huge_bearish:
        veto.append("擎天巨量阴线或长上影出逃")

    limit_threshold = 0.195 if is_20cm else 0.095
    day3_divergence = (
        _finite(row.get("prior_pct1_v31"), 0.0) >= limit_threshold
        and _finite(row.get("prior_pct2_v31"), 0.0) >= limit_threshold
        and amount_ratio20 is not None
        and amount_ratio20 >= float(audit["day3_divergence_volume_ratio"])
        and float(row["pct_return"]) < limit_threshold
    )
    if day3_divergence:
        veto.append("2连板后第3天爆量分歧")
    stagnation = (
        amount_ratio20 is not None
        and amount_ratio20 >= float(audit["stagnation_volume_ratio"])
        and float(row["pct_return"]) * 100 < float(audit["stagnation_max_gain_pct"])
    )
    if stagnation:
        veto.append("放量滞涨")

    profile = compute_volume_profile_overhang(
        history,
        float(row["close"]),
        lookback=int(selection["volume_profile_days"]),
        bin_pct=float(selection["volume_profile_bin_pct"]),
    )
    overhang = _finite(profile["overhang_upside_pct"])
    if overhang is None:
        unavailable.append("250日套牢压制带数据不足")
    elif overhang < float(selection["min_overhang_upside_pct"]):
        veto.append(
            f"上方套牢墙仅余{overhang:.1f}%空间，低于"
            f"{float(selection['min_overhang_upside_pct']):.1f}%"
        )

    abnormal3 = _finite(row.get("abnormal3_v31"))
    abnormal10 = _finite(row.get("abnormal10_v31"))
    simulated_abnormal: dict[int, float | None] = {}
    next_limit_return = 0.20 if is_20cm else 0.10
    for window in (3, 10):
        recent = history.tail(window - 1)
        stock_returns = pd.to_numeric(recent["pct_return"], errors="coerce")
        benchmark_returns = pd.to_numeric(
            recent["benchmark_daily_v31"], errors="coerce"
        )
        if (
            len(recent) != window - 1
            or stock_returns.isna().any()
            or benchmark_returns.isna().any()
        ):
            simulated_abnormal[window] = None
            continue
        stock_compound = float((1 + stock_returns).prod() * (1 + next_limit_return) - 1)
        benchmark_compound = float((1 + benchmark_returns).prod() - 1)
        simulated_abnormal[window] = stock_compound - benchmark_compound
    threshold3 = float(
        audit["abnormal_3d_20cm_pct"] if is_20cm else audit["abnormal_3d_main_pct"]
    )
    if abnormal3 is None or abnormal10 is None:
        unavailable.append("对应交易所基准的3日/10日复利异动数据不足")
    else:
        if abnormal3 * 100 >= threshold3:
            veto.append(f"3日相对指数偏离{abnormal3:.1%}触及{threshold3:.0f}%异动线")
        if abnormal10 * 100 >= float(audit["severe_abnormal_10d_pct"]):
            veto.append(f"10日相对指数偏离{abnormal10:.1%}触及严重异动线")
    if audit.get("simulate_next_limit_up"):
        future3 = simulated_abnormal[3]
        future10 = simulated_abnormal[10]
        if future3 is None or future10 is None:
            unavailable.append("明日涨停情景异动测算数据不足")
        else:
            if future3 * 100 >= threshold3:
                veto.append(f"若明日涨停，3日相对指数偏离将达{future3:.1%}，触及异动线")
            if future10 * 100 >= float(audit["severe_abnormal_10d_pct"]):
                veto.append(
                    f"若明日涨停，10日相对指数偏离将达{future10:.1%}，触及严重异动线"
                )

    financial_status, financial_veto, financial_warnings = _financial_audit(
        financial_snapshot, config, row["trade_date"]
    )
    veto.extend(financial_veto)
    if financial_status == "unavailable":
        unavailable.extend(financial_warnings)
    else:
        warnings.extend(financial_warnings)

    tech_stock = _is_tech_industry(industry_name, config)
    if tech_stock and not tech_gate.get("allow_tech_entry", False):
        unavailable.append(f"科技总开关冻结：{tech_gate.get('reason', '未知原因')}")
    if (
        config["market_gate"].get("require_gate_data_for_buy")
        and tech_gate.get("status") == "unavailable"
    ):
        unavailable.append("科创50门禁数据不可用")
    if (
        config["audit"].get("require_financial_data_for_buy")
        and financial_status == "unavailable"
    ):
        unavailable.append("财务审核不可用")

    if veto:
        status = "veto"
    elif unavailable:
        status = "unavailable"
    else:
        status = "pass"
    return {
        "audit_status": status,
        "veto_reasons": list(dict.fromkeys(veto)),
        "unavailable_reasons": list(dict.fromkeys(unavailable)),
        "audit_warnings": list(dict.fromkeys(warnings)),
        "financial_status": financial_status,
        "tech_stock": tech_stock,
        "amount_ratio20": amount_ratio20,
        "amplitude_pct": amplitude * 100 if amplitude is not None else None,
        "huge_bearish": huge_bearish,
        "day3_divergence": day3_divergence,
        "volume_price_stagnation": stagnation,
        "simulated_next_limit_abnormal_3d_pct": (
            simulated_abnormal[3] * 100 if simulated_abnormal[3] is not None else None
        ),
        "simulated_next_limit_abnormal_10d_pct": (
            simulated_abnormal[10] * 100 if simulated_abnormal[10] is not None else None
        ),
        **profile,
    }


def _decision_card(
    row: pd.Series,
    industry: pd.Series,
    pool_scores: dict[str, float],
    audit_result: dict[str, Any],
    tech_gate: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    weights = config["selection"]["pool_weights"]
    weighted_scores = {
        pool: float(score) * float(weights[pool]) for pool, score in pool_scores.items()
    }
    primary_pool = max(weighted_scores, key=weighted_scores.get)
    total_weight = sum(float(weights[pool]) for pool in pool_scores)
    stock_score = sum(weighted_scores.values()) / max(total_weight, 1e-12)
    execution = config["execution"]
    close = float(row["close"])
    amount_ratio = float(row["amount"] / row["amount_ma5_calc"])
    day_range = float(row["high"] - row["low"])
    close_pos = float((row["close"] - row["low"]) / day_range) if day_range > 0 else 0.5
    unavailable = audit_result["unavailable_reasons"]
    veto = audit_result["veto_reasons"]
    unmet = veto + unavailable
    golden_low, golden_high = execution["golden_open_pct_range"]
    pools = sorted(pool_scores, key=lambda name: weighted_scores[name], reverse=True)
    return {
        "symbol": str(row["symbol"]),
        "stock_name": str(row.get("stock_name") or row["symbol"]),
        "industry_code": str(industry["code"]),
        "industry_name": str(industry["name"]),
        "industry_score": float(industry["score"]),
        "quadrant": str(industry["quadrant"]),
        "pool": primary_pool,
        "qualified_pools": pools,
        "pool_scores": {key: round(value, 4) for key, value in pool_scores.items()},
        "stock_score": float(stock_score),
        "is_20cm": is_20cm_symbol(str(row["symbol"])),
        "close": close,
        "previous_low": float(row["low"]),
        "ret5": float(row["ret5_calc"]),
        "ret20": float(row["ret20_calc"]),
        "pct_change": float(row["pct_return"]),
        "amount_ratio": amount_ratio,
        "turnover_rate": float(row.get("turnover_rate") or 0.0),
        "close_pos": close_pos,
        "moving_averages": {
            f"ma{period}": _finite(row.get(f"ma{period}_v31")) for period in MA_PERIODS
        },
        "overhang_upside_pct": audit_result["overhang_upside_pct"],
        "resistance_low": audit_result["resistance_low"],
        "resistance_high": audit_result["resistance_high"],
        "abnormal_3d_pct": (
            _finite(row.get("abnormal3_v31")) * 100
            if _finite(row.get("abnormal3_v31")) is not None
            else None
        ),
        "abnormal_10d_pct": (
            _finite(row.get("abnormal10_v31")) * 100
            if _finite(row.get("abnormal10_v31")) is not None
            else None
        ),
        "tech_gate": dict(tech_gate),
        **audit_result,
        "reference_close": close,
        "golden_open_price_low": close * (1 + float(golden_low) / 100.0),
        "golden_open_price_high": close * (1 + float(golden_high) / 100.0),
        "veto_high_open_price": close
        * (1 + float(execution["veto_high_open_pct"]) / 100.0),
        "right_side_add_price": close
        * (1 + float(execution["right_side_add_pct"]) / 100.0),
        "hard_stop_price": close * (1 + float(execution["hard_stop_pct"]) / 100.0),
        "swing_floor_stop_price": close
        * (1 + float(execution["swing_floor_stop_pct"]) / 100.0),
        "first_take_profit_price": close
        * (1 + float(execution["first_take_profit_pct"]) / 100.0),
        "trigger": (
            f"次日开盘涨幅位于[{float(golden_low):.0f}%,"
            f"+{float(golden_high):.0f}%]；09:30-09:35禁追，首板仅在"
            "09:35-10:30缩量回踩VWAP后考虑，或放量站稳右侧价"
        ),
        "invalidation": (
            f"高开达到+{float(execution['veto_high_open_pct']):.0f}%、"
            "一字板、跌破硬止损或出现新增公告风险时取消"
        ),
        "unmet_conditions": "；".join(unmet),
        "xueqiu_url": xueqiu_url(str(row["symbol"])),
    }


def build_livermore_recommendations(
    history: pd.DataFrame,
    boards: pd.DataFrame,
    memberships: dict[str, set[str]],
    *,
    config: dict[str, Any],
    tech_index_history: pd.DataFrame | None = None,
    benchmark_history: pd.DataFrame | None = None,
    financial_snapshots: dict[str, dict[str, Any]] | None = None,
    financial_snapshot_loader: Callable[[str, Any], dict[str, Any] | None] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build unique Top-5 buy cards plus an audited observation list."""
    featured = prepare_livermore_features(history, config, benchmark_history)
    latest_date = featured["trade_date"].max()
    latest = featured[featured["trade_date"] == latest_date].set_index(
        "symbol", drop=False
    )
    financials = financial_snapshots or {}
    tech_gate = evaluate_tech_gate(tech_index_history, config, latest_date)
    eligible = boards[
        boards["quadrant"].isin(["领先区", "改善区"]) & (boards["breadth_delta5"] > 0)
    ].copy()
    if "eligible" in eligible:
        eligible = eligible[eligible["eligible"]]
    eligible = eligible.sort_values("score", ascending=False)
    all_contexts: list[dict[str, Any]] = []
    seen_industry_symbol: set[tuple[str, str]] = set()
    histories = {
        str(symbol): values for symbol, values in featured.groupby("symbol", sort=False)
    }

    for _, industry in eligible.iterrows():
        industry_code = str(industry["code"])
        mapped = sorted(set(memberships.get(industry_code, set())) & set(latest.index))
        if not mapped:
            continue
        latest_industry = latest.loc[mapped].copy()
        if isinstance(latest_industry, pd.Series):
            latest_industry = latest_industry.to_frame().T
        ret5 = pd.to_numeric(latest_industry["ret5_calc"], errors="coerce")
        std = ret5.std(ddof=0)
        z5 = (
            (ret5 - ret5.mean()) / std
            if pd.notna(std) and float(std) > 0
            else pd.Series(0.0, index=ret5.index)
        )
        for symbol, row in latest_industry.iterrows():
            key = (industry_code, str(symbol))
            if key in seen_industry_symbol:
                continue
            seen_industry_symbol.add(key)
            required = [
                "open",
                "high",
                "low",
                "close",
                "amount",
                "amount_ma5_calc",
                "ret5_calc",
                "ret20_calc",
                "pct_return",
            ]
            if row[required].isna().any() or float(row["amount_ma5_calc"]) <= 0:
                continue
            stock_history = histories[str(symbol)]
            pool_scores = _pool_scores(
                row,
                stock_history,
                float(industry["score"]),
                float(z5.loc[symbol]),
                config,
            )
            if not pool_scores:
                continue
            audit_result = _audit_candidate(
                row,
                stock_history,
                str(industry["name"]),
                tech_gate,
                financials.get(str(symbol)),
                config,
            )
            card = _decision_card(
                row, industry, pool_scores, audit_result, tech_gate, config
            )
            all_contexts.append(
                {
                    "card": card,
                    "row": row,
                    "industry": industry,
                    "pool_scores": pool_scores,
                    "history": stock_history,
                }
            )

    # A stock may belong to multiple overlapping concepts/industries.  Keep the
    # strongest card so that the final recommendation list is unique.
    deduplicated: dict[str, dict[str, Any]] = {}
    for context in all_contexts:
        card = context["card"]
        existing = deduplicated.get(card["symbol"])
        if existing is None or card["stock_score"] > existing["card"]["stock_score"]:
            deduplicated[card["symbol"]] = context
    ranked_contexts = sorted(
        deduplicated.values(),
        key=lambda item: item["card"]["stock_score"],
        reverse=True,
    )
    fallback_attempted = 0
    fallback_loaded = 0
    fallback_limit = int(config["audit"].get("financial_fallback_max_candidates", 30))
    if financial_snapshot_loader:
        for context in ranked_contexts[:fallback_limit]:
            symbol = str(context["card"]["symbol"])
            if financials.get(symbol):
                continue
            fallback_attempted += 1
            snapshot = financial_snapshot_loader(symbol, latest_date)
            if not snapshot:
                continue
            fallback_loaded += 1
            financials[symbol] = snapshot
            audit_result = _audit_candidate(
                context["row"],
                context["history"],
                str(context["industry"]["name"]),
                tech_gate,
                snapshot,
                config,
            )
            context["card"] = _decision_card(
                context["row"],
                context["industry"],
                context["pool_scores"],
                audit_result,
                tech_gate,
                config,
            )
    ranked = [context["card"] for context in ranked_contexts]
    passed = [item for item in ranked if item["audit_status"] == "pass"]
    watch = [item for item in ranked if item["audit_status"] != "pass"]

    selection = config["selection"]
    max_final = int(selection["max_final_picks"])
    max_per_industry = int(selection["max_per_industry"])
    min_20cm = int(selection["min_20cm_picks"])

    selected: list[dict[str, Any]] = []
    industry_counts: dict[str, int] = {}

    def add_if_allowed(item: dict[str, Any]) -> bool:
        if any(existing["symbol"] == item["symbol"] for existing in selected):
            return False
        industry_code = item["industry_code"]
        if industry_counts.get(industry_code, 0) >= max_per_industry:
            return False
        selected.append(item)
        industry_counts[industry_code] = industry_counts.get(industry_code, 0) + 1
        return True

    for item in [candidate for candidate in passed if candidate["is_20cm"]][:min_20cm]:
        add_if_allowed(item)
    for item in passed:
        if len(selected) >= max_final:
            break
        add_if_allowed(item)

    selected_20cm = sum(1 for item in selected if item["is_20cm"])
    constraints: list[str] = []
    if selected_20cm < min_20cm:
        constraints.append(
            f"合格20cm标的仅{selected_20cm}只，低于要求{min_20cm}只；"
            "未绕过一票否决强行补足"
        )
    if not selected:
        constraints.append("全部候选被一票否决或关键审核数据不可用")

    selected_symbols = {item["symbol"] for item in selected}
    watch_candidates = [
        item for item in watch if item["symbol"] not in selected_symbols
    ]
    watch_candidates.extend(
        item for item in passed if item["symbol"] not in selected_symbols
    )
    watch_candidates = sorted(
        watch_candidates, key=lambda item: item["stock_score"], reverse=True
    )[: int(selection["max_watch_picks"])]
    metadata = {
        "strategy": "利弗莫尔 v3.1",
        "version": str(config["version"]),
        "latest_date": str(pd.Timestamp(latest_date).date()),
        "tech_gate": tech_gate,
        "technical_candidate_count": len(ranked),
        "passed_count": len(passed),
        "selected_count": len(selected),
        "selected_20cm_count": selected_20cm,
        "constraint_unmet": constraints,
        "financial_snapshot_count": len(financials),
        "financial_fallback_attempted": fallback_attempted,
        "financial_fallback_loaded": fallback_loaded,
        "deterministic_only": True,
    }
    return selected, watch_candidates, metadata
