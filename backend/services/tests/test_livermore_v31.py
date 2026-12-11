from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from scripts.analysis.livermore_v31 import (
    DEFAULT_CONFIG_PATH,
    build_livermore_recommendations,
    compute_volume_profile_overhang,
    evaluate_tech_gate,
    load_quantdb_financial_snapshots,
    load_quantdb_index_history,
    load_strategy_config,
    _parse_eastmoney_financial_rows,
)


def _history(symbols: list[str], periods: int = 270) -> pd.DataFrame:
    rows = []
    dates = pd.bdate_range("2025-01-02", periods=periods)
    for symbol_index, symbol in enumerate(symbols):
        for index, trade_date in enumerate(dates):
            close = 10.0 + symbol_index + index * 0.02
            amount = 1_000_000.0 + (index % 5) * 20_000.0
            rows.append(
                {
                    "trade_date": trade_date,
                    "symbol": symbol,
                    "stock_name": f"样本{symbol[-3:]}",
                    "is_st": 0,
                    "open": close - 0.04,
                    "high": close + 0.12,
                    "low": close - 0.12,
                    "close": close,
                    "volume": 100_000.0,
                    "amount": amount,
                    "pct_return": 0.02 / close,
                    "turnover_rate": 5.0,
                    "float_mv": 10_000_000_000.0,
                    "total_mv": 12_000_000_000.0,
                    "market_weight": 10_000_000_000.0,
                    "ma5_calc": close - 0.04,
                    "ma20_calc": close - 0.18,
                    "amount_ma5_calc": 1_040_000.0,
                    "ret5_calc": 0.01,
                    "ret20_calc": 0.035,
                    "limit_up_today": 0,
                    "limit_down_today": 0,
                }
            )
    return pd.DataFrame(rows)


def _boards() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "code": "801890.SI",
                "name": "机械设备",
                "score": 88.0,
                "quadrant": "领先区",
                "breadth_delta5": 0.08,
                "eligible": True,
            }
        ]
    )


def _tech_index(open_gate: bool = True) -> pd.DataFrame:
    dates = pd.bdate_range("2025-12-01", periods=35)
    closes = [1000.0 + index * 5 for index in range(len(dates))]
    if not open_gate:
        closes[-1] = closes[-2] * 0.96
    return pd.DataFrame(
        {
            "trade_date": dates,
            "close": closes,
            "pct_change": pd.Series(closes).pct_change().fillna(0.0),
        }
    )


def _financials(symbols: list[str]) -> dict[str, dict[str, float]]:
    return {
        symbol: {
            "announce_ts": "2025-10-30T00:00:00",
            "report_date": "2025-09-30",
            "q_net_profit": 100.0,
            "deduct_np": 80.0,
            "net_profit_yoy": 15.0,
        }
        for symbol in symbols
    }


def _benchmarks(history: pd.DataFrame) -> pd.DataFrame:
    dates = sorted(pd.to_datetime(history["trade_date"].unique()))
    rows = []
    for code in ("SH000002", "SZ399107", "SZ399102", "SH000680"):
        for index, trade_date in enumerate(dates):
            rows.append(
                {
                    "benchmark_code": code,
                    "trade_date": trade_date,
                    "close": 1000.0 + index,
                    "pct_change": 0.001,
                }
            )
    return pd.DataFrame(rows)


def test_strategy_config_is_valid_and_bounded() -> None:
    config = load_strategy_config(DEFAULT_CONFIG_PATH)

    assert config["version"] == "3.1.0"
    assert config["market_gate"]["tech_index_code"] == "SH000688"
    assert config["selection"]["max_final_picks"] == 5
    assert sum(config["selection"]["pool_weights"].values()) == pytest.approx(1.0)


def test_strategy_config_rejects_invalid_pool_weights(tmp_path: Path) -> None:
    target = tmp_path / "invalid.yaml"
    target.write_text(
        DEFAULT_CONFIG_PATH.read_text(encoding="utf-8").replace(
            "pool1_hot_leader: 0.45", "pool1_hot_leader: 0.55"
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="sum to 1.0"):
        load_strategy_config(target)


def test_tech_gate_freezes_entry_below_ma10() -> None:
    config = load_strategy_config()

    open_result = evaluate_tech_gate(_tech_index(open_gate=True), config)
    blocked_result = evaluate_tech_gate(_tech_index(open_gate=False), config)

    assert open_result["status"] == "open"
    assert open_result["allow_tech_entry"] is True
    assert blocked_result["status"] == "defensive"
    assert blocked_result["allow_tech_entry"] is False


def test_tech_gate_rejects_stale_or_future_only_data() -> None:
    config = load_strategy_config()
    history = _tech_index(open_gate=True)
    recommendation_date = history["trade_date"].max() + pd.Timedelta(days=1)

    result = evaluate_tech_gate(history, config, recommendation_date)

    assert result["status"] == "unavailable"
    assert result["allow_tech_entry"] is False
    assert "不一致" in result["reason"]


def test_tech_gate_always_derives_decimal_return_from_close() -> None:
    config = load_strategy_config()
    history = _tech_index(open_gate=True)
    history["pct_change"] = 0.5

    result = evaluate_tech_gate(history, config)

    expected = history["close"].pct_change().iloc[-1]
    assert result["pct_change"] == pytest.approx(expected)
    assert abs(result["pct_change"]) < 0.01


def test_financial_loader_prefers_latest_report_period_over_late_old_revision(
    tmp_path: Path,
) -> None:
    config = load_strategy_config()
    directory = tmp_path / "3_financial_data" / "income"
    directory.mkdir(parents=True)
    (directory / "part.parquet").touch()
    frame = pd.DataFrame(
        [
            {
                "symbol": "SH600001",
                "announce_ts": "2026-08-30",
                "report_period": "2026-06-30",
                "q_net_profit": -20.0,
                "deduct_np": -10.0,
                "net_profit_yoy": -40.0,
            },
            {
                "symbol": "SH600001",
                "announce_ts": "2026-09-10",
                "report_period": "2026-03-31",
                "q_net_profit": 12.0,
                "deduct_np": 8.0,
                "net_profit_yoy": 15.0,
            },
        ]
    )
    available = list(frame.columns)

    with patch(
        "scripts.analysis.livermore_v31._read_quantdb_columns",
        return_value=(frame, available),
    ):
        snapshots, status = load_quantdb_financial_snapshots(
            config,
            as_of_date="2026-09-30",
            data_root=tmp_path,
        )

    assert status["status"] == "ok"
    assert snapshots["SH600001"]["report_date"] == "2026-06-30"
    assert snapshots["SH600001"]["q_net_profit"] == -20.0


def test_quantdb_index_uses_timestamp_before_numeric_partition_date(
    tmp_path: Path,
) -> None:
    config = load_strategy_config()
    directory = tmp_path / "1_kline_data" / "index_daily"
    directory.mkdir(parents=True)
    (directory / "part.parquet").touch()
    frame = pd.DataFrame(
        {
            "symbol": ["000688.SH", "000688.SH"],
            "time": pd.to_datetime(["2026-12-10", "2026-12-11"]),
            "dt": [20261210, 20261211],
            "close": [1000.0, 1010.0],
        }
    )

    with patch(
        "scripts.analysis.livermore_v31._read_quantdb_columns",
        return_value=(frame, list(frame.columns)),
    ):
        history, status = load_quantdb_index_history(config, data_root=tmp_path)

    assert status["status"] == "ok"
    assert status["latest_date"] == "2026-12-11"
    assert history["trade_date"].min().year == 2026


def test_financial_loader_accepts_quantdb_vendor_schema(tmp_path: Path) -> None:
    config = load_strategy_config()
    directory = tmp_path / "3_financial_data" / "income"
    directory.mkdir(parents=True)
    (directory / "000001.SZ.parquet").touch()
    frame = pd.DataFrame(
        [
            {
                "Symbol": "000001.SZ",
                "m_timetag": "20250630",
                "m_anntime": "20250815",
                "actual_ann_dt": None,
                "net_profit_incl_min_int_inc": 10.0,
                "net_profit_excl_min_int_inc": 4.0,
                "deducted_net_profit": 3.0,
            },
            {
                "Symbol": "000001.SZ",
                "m_timetag": "20260630",
                "m_anntime": "20260815",
                "actual_ann_dt": None,
                "net_profit_incl_min_int_inc": 12.0,
                "net_profit_excl_min_int_inc": 6.0,
                "deducted_net_profit": 5.0,
            },
        ]
    )

    with patch(
        "scripts.analysis.livermore_v31._read_quantdb_columns",
        return_value=(frame, list(frame.columns)),
    ):
        snapshots, status = load_quantdb_financial_snapshots(
            config,
            as_of_date="2026-12-11",
            data_root=tmp_path,
        )

    assert status["status"] == "ok"
    assert status["announce_column"] == "m_anntime"
    assert status["report_column"] == "m_timetag"
    assert snapshots["SZ000001"]["report_date"] == "2026-06-30"
    assert snapshots["SZ000001"]["q_net_profit"] == 6.0
    assert snapshots["SZ000001"]["deduct_np"] == 5.0
    assert snapshots["SZ000001"]["net_profit_yoy"] == pytest.approx(50.0)


def test_eastmoney_financial_rows_are_point_in_time_and_single_quarter() -> None:
    rows = [
        {
            "REPORT_DATE": "2026-06-30",
            "NOTICE_DATE": "2026-08-20",
            "PARENTNETPROFIT": 100.0,
            "KCFJCXSYJLR": 80.0,
            "DJD_DPNP_YOY": 10.0,
        },
        {
            "REPORT_DATE": "2026-09-30",
            "NOTICE_DATE": "2026-10-29",
            "PARENTNETPROFIT": 160.0,
            "KCFJCXSYJLR": 125.0,
            "DJD_DPNP_YOY": 35.0,
        },
        {
            "REPORT_DATE": "2026-12-31",
            "NOTICE_DATE": "2027-03-20",
            "PARENTNETPROFIT": 220.0,
            "KCFJCXSYJLR": 170.0,
            "DJD_DPNP_YOY": 40.0,
        },
    ]

    snapshot = _parse_eastmoney_financial_rows(rows, "SZ000812", "2026-12-11")

    assert snapshot is not None
    assert snapshot["report_date"] == "2026-09-30"
    assert snapshot["q_net_profit"] == pytest.approx(60.0)
    assert snapshot["deduct_np"] == pytest.approx(45.0)
    assert snapshot["net_profit_yoy"] == pytest.approx(35.0)


def test_volume_profile_reports_nearby_overhang() -> None:
    history = pd.DataFrame(
        {
            "high": [9.9] * 80 + [10.7] * 80,
            "low": [9.7] * 80 + [10.5] * 80,
            "close": [9.8] * 80 + [10.6] * 80,
            "amount": [1_000_000.0] * 80 + [2_000_000.0] * 80,
        }
    )

    result = compute_volume_profile_overhang(history, 10.0, lookback=160, bin_pct=2.0)

    assert result["overhang_upside_pct"] is not None
    assert 4.0 < result["overhang_upside_pct"] < 8.0


def test_selection_is_unique_bounded_and_prioritizes_20cm() -> None:
    config = load_strategy_config()
    symbols = ["SH600001", "SZ300001", "SH600002", "SH600003", "SH600004", "SH600005"]
    history = _history(symbols)
    memberships = {"801890.SI": set(symbols)}

    buy, watch, metadata = build_livermore_recommendations(
        history,
        _boards(),
        memberships,
        config=config,
        tech_index_history=_tech_index(),
        benchmark_history=_benchmarks(history),
        financial_snapshots=_financials(symbols),
    )

    assert len(buy) <= 5
    assert len({item["symbol"] for item in buy}) == len(buy)
    assert sum(item["is_20cm"] for item in buy) >= 1
    assert metadata["constraint_unmet"] == []
    assert all(item["audit_status"] == "pass" for item in buy)
    assert all(item["xueqiu_url"].endswith(item["symbol"]) for item in buy)
    assert all(item["right_side_add_price"] > item["close"] for item in buy)
    assert all(item["hard_stop_price"] < item["close"] for item in buy)
    assert len(watch) <= config["selection"]["max_watch_picks"]


def test_missing_financial_data_downgrades_to_watch() -> None:
    config = load_strategy_config()
    symbols = ["SZ300001"]
    history = _history(symbols)

    buy, watch, metadata = build_livermore_recommendations(
        history,
        _boards(),
        {"801890.SI": set(symbols)},
        config=config,
        tech_index_history=_tech_index(),
        benchmark_history=_benchmarks(history),
        financial_snapshots={},
    )

    assert buy == []
    assert watch
    assert watch[0]["audit_status"] == "unavailable"
    assert "财务审核不可用" in watch[0]["unavailable_reasons"]
    assert metadata["constraint_unmet"]


def test_financial_loss_is_vetoed_and_not_forced_for_20cm() -> None:
    config = load_strategy_config()
    symbols = ["SZ300001"]
    history = _history(symbols)
    financials = _financials(symbols)
    financials["SZ300001"]["deduct_np"] = -1.0

    buy, watch, metadata = build_livermore_recommendations(
        history,
        _boards(),
        {"801890.SI": set(symbols)},
        config=config,
        tech_index_history=_tech_index(),
        benchmark_history=_benchmarks(history),
        financial_snapshots=financials,
    )

    assert buy == []
    assert watch[0]["audit_status"] == "veto"
    assert "最新已披露扣非净利润为负" in watch[0]["veto_reasons"]
    assert metadata["selected_20cm_count"] == 0
    assert any("未绕过一票否决" in item for item in metadata["constraint_unmet"])


def test_huge_bearish_candle_is_vetoed() -> None:
    config = deepcopy(load_strategy_config())
    symbols = ["SH600001"]
    history = _history(symbols)
    latest_index = history.index[-1]
    previous_close = float(history.iloc[-2]["close"])
    history.loc[latest_index, "open"] = previous_close * 1.12
    history.loc[latest_index, "high"] = previous_close * 1.14
    history.loc[latest_index, "low"] = previous_close * 0.99
    history.loc[latest_index, "close"] = previous_close * 1.01
    history.loc[latest_index, "amount"] = 3_000_000.0
    history.loc[latest_index, "pct_return"] = 0.01
    history.loc[latest_index, "ret20_calc"] = 0.05

    buy, watch, _metadata = build_livermore_recommendations(
        history,
        _boards(),
        {"801890.SI": set(symbols)},
        config=config,
        tech_index_history=_tech_index(),
        benchmark_history=_benchmarks(history),
        financial_snapshots=_financials(symbols),
    )

    assert buy == []
    assert watch
    assert "擎天巨量阴线或长上影出逃" in watch[0]["veto_reasons"]


def test_limit_up_close_can_remain_a_conditional_first_board_candidate() -> None:
    config = load_strategy_config()
    symbols = ["SH600001"]
    history = _history(symbols)
    latest_index = history.index[-1]
    previous_close = float(history.iloc[-2]["close"])
    history.loc[history.index[-6:-1], "amount"] = 700_000.0
    history.loc[latest_index, "open"] = previous_close * 1.03
    history.loc[latest_index, "high"] = previous_close * 1.098
    history.loc[latest_index, "low"] = previous_close * 1.02
    history.loc[latest_index, "close"] = previous_close * 1.098
    history.loc[latest_index, "amount"] = 2_000_000.0
    history.loc[latest_index, "pct_return"] = 0.098
    history.loc[latest_index, "limit_up_today"] = 1
    benchmarks = _benchmarks(history)
    sequence = benchmarks.groupby("benchmark_code").cumcount()
    benchmarks["close"] = 1000.0 * (1.02**sequence)

    buy, watch, _metadata = build_livermore_recommendations(
        history,
        _boards(),
        {"801890.SI": set(symbols)},
        config=config,
        tech_index_history=_tech_index(),
        benchmark_history=benchmarks,
        financial_snapshots=_financials(symbols),
    )

    assert buy
    assert "pool2_shrunk_bottom_first_board" in buy[0]["qualified_pools"]
    assert buy[0]["audit_status"] == "pass"
    assert not any("当日已涨停" in reason for reason in buy[0]["veto_reasons"])
    assert any("VWAP" in warning for warning in buy[0]["audit_warnings"])
    assert watch == []


def test_incomplete_ma200_and_volume_profile_are_never_approved() -> None:
    config = load_strategy_config()
    symbols = ["SH600001"]
    history = _history(symbols, periods=190)

    buy, watch, _metadata = build_livermore_recommendations(
        history,
        _boards(),
        {"801890.SI": set(symbols)},
        config=config,
        tech_index_history=_tech_index(),
        benchmark_history=_benchmarks(history),
        financial_snapshots=_financials(symbols),
    )

    assert buy == []
    assert watch
    assert watch[0]["audit_status"] == "unavailable"
    assert any("有效历史不足" in reason for reason in watch[0]["unavailable_reasons"])
    assert any("MA200" in reason for reason in watch[0]["unavailable_reasons"])
    assert any("套牢压制带" in reason for reason in watch[0]["unavailable_reasons"])
