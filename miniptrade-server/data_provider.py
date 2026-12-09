# -*- coding: utf-8 -*-
"""MiniPTrade 数据源适配层（方案A：伊瓦云玉湖大数据 → 本地引擎 DuckDB）。

职责：
  - 从依瓦云(iwaos_daily / iwaos_adj_factor)拉取行情，写入引擎本地 DuckDB
    (stock_daily / adj_factor)，供回测引擎直接使用。
  - 支持增量下载（从本地已有最大日期续下）与全量指定区间。
  - 目标库、起始日期、结束日期均可配置。

用法（被 server.py 的 /api/data/download 调用）：
    from data_provider import download_daily, download_adj_factor
    download_daily(db_path, start='2024-01-01', end='2024-12-31')
    download_adj_factor(db_path, start='2024-01-01', end='2024-12-31')

依赖：iwa_data（伊瓦云客户端，提供 cloud_query）。
"""
from __future__ import annotations
import os
import time
from typing import Optional

# 引擎本地表结构（与 engine/data_loader.py 读取一致）
DAILY_COLS = ["stock_code", "symbol_type", "date", "period",
              "open", "high", "low", "close", "volume", "amount"]
ADJ_COLS = ["ts_code", "trade_date", "adj_factor"]


def _cloud():
    """惰性导入 iwa_data（避免 server 启动时强依赖伊瓦云）。"""
    from local_settings import configured_iwa_endpoint, iwa_query, read_settings, resolve_iwa_key
    endpoint = configured_iwa_endpoint()
    key = resolve_iwa_key(read_settings(), endpoint)
    if not key:
        raise ValueError("请先配置伊瓦数据 Key")
    return lambda sql: iwa_query(sql, key, endpoint)


def _local_max_date(db_path: str, table: str, date_col: str) -> Optional[str]:
    """查本地表已有最大日期（增量续下用）。返回 'YYYY-MM-DD' 或 None。"""
    import duckdb
    try:
        con = duckdb.connect(db_path, read_only=True, config={"threads": 1})
        try:
            row = con.execute(f"SELECT MAX({date_col}) AS mx FROM {table}").fetchone()
        finally:
            con.close()
        if row and row[0]:
            return str(row[0])[:10]
    except Exception:
        pass
    return None


def _write_df(db_path: str, table: str, df, cols: list, date_col: str,
              key_col: str, *, align_factors=False):
    """把 DataFrame 写入本地 DuckDB（短写连接，写完即释放）。

    用 DuckDB 原生注册 DataFrame + INSERT SELECT，比逐行 executemany 快一个数量级。
    """
    import duckdb
    if df is None or df.empty:
        return 0
    keys = [key_col, date_col]
    if table == "stock_daily":
        keys += ["period", "symbol_type"]
    df = df[cols].drop_duplicates(keys, keep="last")
    with duckdb.connect(db_path, config={"threads": 1, "storage_compatibility_version": "v1.0.0"}) as con:
        con.execute("BEGIN")
        # 日期列用 DATE(引擎读出为 Timestamp), 文本列用 VARCHAR, 数值列用 DOUBLE
        _date_cols = ('date', 'trade_date')
        _txt_cols = ('stock_code', 'symbol_type', 'period', 'ts_code')
        con.execute(f"""
            CREATE TABLE IF NOT EXISTS {table} (
                {', '.join(
                    f'"{c}" DATE' if c in _date_cols
                    else f'"{c}" VARCHAR' if c in _txt_cols
                    else f'"{c}" DOUBLE' for c in cols)},
                created_at TIMESTAMP DEFAULT current_timestamp,
                updated_at TIMESTAMP DEFAULT current_timestamp
            )
        """)
        if align_factors:
            df = df.copy()
            for code, batch in df.groupby(key_col):
                stored = con.execute(
                    "SELECT CAST(trade_date AS DATE) AS trade_date, adj_factor "
                    "FROM adj_factor WHERE upper(replace(ts_code, '.SS', '.SH')) = ?",
                    [code],
                ).fetchdf()
                if stored.empty:
                    continue
                stored["trade_date"] = stored["trade_date"].dt.date
                overlap = batch.merge(stored, on="trade_date", suffixes=("", "_stored"))
                ratios = overlap["adj_factor_stored"] / overlap["adj_factor"]
                if ratios.empty or not ratios.between(0, float("inf"), inclusive="neither").all():
                    raise ValueError(f"{code} 缺少可校准的重叠复权因子，请扩大下载日期范围")
                scale = ratios.median()
                if ((ratios / scale - 1).abs() > 0.0001).any():
                    raise ValueError(f"{code} 的复权因子与库内口径不一致，请使用原数据源更新")
                df.loc[batch.index, "adj_factor"] *= scale
        con.register("_tmp_df", df)
        matches = [f't."{key}" = s."{key}"' for key in keys if key != date_col]
        if align_factors:
            matches[0] = "upper(replace(t.ts_code, '.SS', '.SH')) = s.ts_code"
        matches.append(f'CAST(t."{date_col}" AS DATE) = s."{date_col}"')
        con.execute(f"DELETE FROM {table} AS t USING _tmp_df AS s WHERE {' AND '.join(matches)}")
        colnames = ", ".join(f'"{c}"' for c in cols)
        con.execute(f"INSERT INTO {table} ({colnames}) SELECT * FROM _tmp_df")
        con.execute("COMMIT")
    return len(df)


def download_daily(db_path: str, start: Optional[str] = None, end: Optional[str] = None,
                   batch_days: int = 120, on_progress=None) -> dict:
    """从依瓦云 iwaos_daily 同步日线到本地 stock_daily。

    云端列 iwaos_daily: stock_code, trade_date, open, high, low, close,
                        pre_close, change, pct_chg, vol, amount
    本地列 stock_daily: stock_code, symbol_type, date, period, open, high,
                        low, close, volume, amount

    返回 {'rows_synced': N, 'batches': M, 'errors': [...]}
    """
    import pandas as pd
    cloud = _cloud()
    from datetime import date, datetime, timedelta

    # 未指定 end → 今天；未指定 start → 增量（本地 max(date) 次日）
    if not end:
        end = date.today().isoformat()
    if not start:
        start = _local_max_date(db_path, "stock_daily", "date")
        if start:
            d = datetime.strptime(start, "%Y-%m-%d") + timedelta(days=1)
            start = d.date().isoformat()
        else:
            start = "2016-01-01"
    if start > end:
        return {"rows_synced": 0, "batches": 0, "errors": [], "message": "起始日期晚于结束日期，无需下载"}

    result = {"rows_synced": 0, "batches": 0, "errors": []}
    # 按日期分批（避免云端 100 万行硬上限）
    d_start = datetime.strptime(start, "%Y-%m-%d")
    d_end = datetime.strptime(end, "%Y-%m-%d")
    batch_start = d_start
    while batch_start <= d_end:
        batch_end = min(batch_start + timedelta(days=batch_days - 1), d_end)
        s = batch_start.date().isoformat()
        e = batch_end.date().isoformat()
        if on_progress:
            on_progress(f"下载日线 {s} ~ {e} ...")
        try:
            df = cloud(
                f"SELECT stock_code, trade_date, open, high, low, close, vol, amount "
                f"FROM iwaos_daily "
                f"WHERE trade_date >= '{s}' AND trade_date <= '{e}'"
            )
        except Exception as exc:
            result["errors"].append(f"[{s}~{e}] 云端查询失败: {exc}")
            batch_start = batch_end + timedelta(days=1)
            continue
        if df is not None and not df.empty:
            df = df.copy()
            df["date"] = pd.to_datetime(df["trade_date"]).dt.date
            df["volume"] = df["vol"]
            df["symbol_type"] = "stock"
            df["period"] = "1d"
            n = _write_df(db_path, "stock_daily", df, DAILY_COLS, "date",
                          key_col="stock_code")
            result["rows_synced"] += n
        result["batches"] += 1
        batch_start = batch_end + timedelta(days=1)
    return result


def download_adj_factor(db_path: str, start: Optional[str] = None, end: Optional[str] = None,
                        batch_days: int = 180, on_progress=None) -> dict:
    """从依瓦云 iwaos_adj_factor 同步复权因子到本地 adj_factor。

    云端列 iwaos_adj_factor: ts_code, trade_date, adj_factor（需探测）
    本地列 adj_factor: ts_code, trade_date, adj_factor

    返回 {'rows_synced': N, 'batches': M, 'errors': [...]}
    """
    import pandas as pd
    cloud = _cloud()
    from datetime import date, datetime, timedelta

    if not end:
        end = date.today().isoformat()
    if not start:
        start = _local_max_date(db_path, "adj_factor", "trade_date")
        if start:
            d = datetime.strptime(start, "%Y-%m-%d") + timedelta(days=1)
            start = d.date().isoformat()
        else:
            start = "2020-01-01"
    if start > end:
        return {"rows_synced": 0, "batches": 0, "errors": [], "message": "无需下载"}

    result = {"rows_synced": 0, "batches": 0, "errors": []}
    d_start = datetime.strptime(start, "%Y-%m-%d")
    d_end = datetime.strptime(end, "%Y-%m-%d")
    batch_start = d_start
    while batch_start <= d_end:
        batch_end = min(batch_start + timedelta(days=batch_days - 1), d_end)
        s = batch_start.date().isoformat()
        e = batch_end.date().isoformat()
        if on_progress:
            on_progress(f"下载复权因子 {s} ~ {e} ...")
        try:
            df = cloud(
                f"SELECT * FROM iwaos_adj_factor "
                f"WHERE trade_date >= '{s}' AND trade_date <= '{e}'"
            )
        except Exception as exc:
            result["errors"].append(f"[{s}~{e}] 云端查询失败: {exc}")
            batch_start = batch_end + timedelta(days=1)
            continue
        if df is not None and not df.empty:
            df = df.copy()
            # 统一列名: 云端可能是 stock_code/adjust_factor 或 ts_code/adj_factor
            if "ts_code" not in df.columns and "stock_code" in df.columns:
                df = df.rename(columns={"stock_code": "ts_code"})
            if "adj_factor" not in df.columns and "adjust_factor" in df.columns:
                df = df.rename(columns={"adjust_factor": "adj_factor"})
            if "adj_factor" not in df.columns:
                result["errors"].append(f"[{s}~{e}] 云端无 adj_factor 列 (列: {list(df.columns)})")
                batch_start = batch_end + timedelta(days=1)
                continue
            df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
            n = _write_df(db_path, "adj_factor", df, ADJ_COLS, "trade_date",
                          key_col="ts_code")
            result["rows_synced"] += n
        result["batches"] += 1
        batch_start = batch_end + timedelta(days=1)
    return result


def download_all(db_path: str, start: Optional[str] = None, end: Optional[str] = None,
                 on_progress=None, batch_days: int = 120) -> dict:
    """一键下载日线 + 复权因子。返回合并结果。"""
    out = {"daily": None, "adj_factor": None}
    out["daily"] = download_daily(db_path, start, end, on_progress=on_progress,
                                   batch_days=batch_days)
    out["adj_factor"] = download_adj_factor(db_path, start, end, on_progress=on_progress,
                                             batch_days=batch_days)
    return out


def data_status(db_path: str) -> dict:
    """返回本地数据覆盖情况（供前端展示）。"""
    import duckdb
    status = {"db_path": db_path, "daily": None, "adj_factor": None}
    try:
        con = duckdb.connect(db_path, read_only=True, config={"threads": 1})
        try:
            row = con.execute(
                "SELECT count(*), min(date), max(date), count(DISTINCT stock_code) "
                "FROM stock_daily").fetchone()
            status["daily"] = {"rows": row[0], "min_date": str(row[1])[:10] if row[1] else None,
                               "max_date": str(row[2])[:10] if row[2] else None,
                               "stocks": row[3]}
        except Exception:
            status["daily"] = None
        try:
            row = con.execute(
                "SELECT count(*), min(trade_date), max(trade_date) "
                "FROM adj_factor").fetchone()
            status["adj_factor"] = {"rows": row[0],
                                    "min_date": str(row[1])[:10] if row[1] else None,
                                    "max_date": str(row[2])[:10] if row[2] else None}
        except Exception:
            status["adj_factor"] = None
        con.close()
    except Exception as exc:
        status["error"] = str(exc)
    return status


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="MiniPTrade 伊瓦云数据下载器")
    parser.add_argument("--db", default=r"D:/StockData/stock_data.ddb")
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--daily", action="store_true")
    parser.add_argument("--adj", action="store_true")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()

    if args.status:
        import json
        print(json.dumps(data_status(args.db), ensure_ascii=False, indent=2))
    else:
        if not args.daily and not args.adj:
            args.daily = args.adj = True
        if args.daily:
            r = download_daily(args.db, args.start, args.end,
                               on_progress=lambda m: print(m))
            print("日线:", r)
        if args.adj:
            r = download_adj_factor(args.db, args.start, args.end,
                                    on_progress=lambda m: print(m))
            print("复权:", r)


def check_data_gap(db_path: str, start: str, end: str) -> dict:
    """检查本地数据对 [start, end] 区间的覆盖缺口。

    返回 {'ok': bool, 'missing_start': str|None, 'missing_end': str|None,
           'local_min': str|None, 'local_max': str|None, 'reason': str}
    - missing_start: 区间前段本地缺失的起始(需从 start 补到本地min前)
    - missing_end:   区间后段本地缺失的结束(需从本地max后补到 end)
    - 若本地完全覆盖 [start, end] 则 ok=True
    """
    from datetime import date, datetime
    local_min = _local_max_date(db_path, "stock_daily", "date")  # 复用: 取min需单独查
    # 单独查 min/max
    import duckdb
    local_min = local_max = None
    try:
        con = duckdb.connect(db_path, read_only=True, config={"threads": 1})
        try:
            row = con.execute(
                "SELECT min(date), max(date) FROM stock_daily").fetchone()
            local_min = str(row[0])[:10] if row[0] else None
            local_max = str(row[1])[:10] if row[1] else None
        finally:
            con.close()
    except Exception:
        pass

    if not local_min or not local_max:
        return {"ok": False, "missing_start": start, "missing_end": end,
                "local_min": None, "local_max": None,
                "reason": "本地无日线数据，需全量下载"}

    s = datetime.strptime(start, "%Y-%m-%d").date()
    e = datetime.strptime(end, "%Y-%m-%d").date()
    lmin = datetime.strptime(local_min, "%Y-%m-%d").date()
    lmax = datetime.strptime(local_max, "%Y-%m-%d").date()

    missing_start = None
    missing_end = None
    if s < lmin:
        missing_start = start          # 前段缺失: 从 start 补到 local_min
    if e > lmax:
        missing_end = end             # 后段缺失: 从 local_max 补到 end

    ok = (missing_start is None and missing_end is None)
    return {"ok": ok, "missing_start": missing_start, "missing_end": missing_end,
            "local_min": local_min, "local_max": local_max, "reason": ""}


def ensure_data_coverage(db_path: str, start: str, end: str, on_progress=None) -> dict:
    """回测前自动补数据: 检测 [start,end] 缺口并增量下载缺失部分。

    返回 {'downloaded': bool, 'daily_rows': int, 'adj_rows': int, 'detail': str}
    - 前段缺失 → 下载 [start, local_min]
    - 后段缺失 → 下载 [local_max+1day, end]
    - 同时确保复权因子也补齐
    """
    gap = check_data_gap(db_path, start, end)
    total_daily = 0
    total_adj = 0
    detail = []

    # 复权因子独立检查: 即使日线已覆盖, 若复权因子落后于日线也补(保证下载界面一致)
    adj_local_max = _local_max_date(db_path, "adj_factor", "trade_date")
    if adj_local_max and adj_local_max < end:
        if on_progress:
            on_progress(f"[自动补数据] 复权因子 {adj_local_max} ~ {end}")
        ra = download_adj_factor(db_path, adj_local_max, end, on_progress=on_progress)
        total_adj += ra.get("rows_synced", 0)
        detail.append(f"复权缺口 +{ra.get('rows_synced',0)} 行")

    if gap["ok"] and total_adj == 0:
        return {"downloaded": False, "daily_rows": 0, "adj_rows": 0,
                "detail": "本地数据已覆盖回测区间，无需下载"}

    if gap["ok"] and total_adj > 0:
        return {"downloaded": True, "daily_rows": 0, "adj_rows": total_adj,
                "detail": "; ".join(detail)}
    # 后段缺失: 增量续下 [local_max+1, end]
    if gap["missing_end"]:
        d = _local_max_date(db_path, "stock_daily", "date")
        if d:
            from datetime import datetime as _dt, timedelta
            d2 = _dt.strptime(d, "%Y-%m-%d") + timedelta(days=1)
            patch_start = d2.date().isoformat()
        else:
            patch_start = start
        if on_progress:
            on_progress(f"[自动补数据] 日线 {patch_start} ~ {end}")
        r = download_daily(db_path, patch_start, end, on_progress=on_progress)
        total_daily += r.get("rows_synced", 0)
        detail.append(f"日线缺口 {patch_start}~{end} +{r.get('rows_synced',0)} 行")
        # 复权因子同步补
        ra = download_adj_factor(db_path, patch_start, end, on_progress=on_progress)
        total_adj += ra.get("rows_synced", 0)
        detail.append(f"复权缺口 +{ra.get('rows_synced',0)} 行")
    # 前段缺失: 下载 [start, local_min]
    if gap["missing_start"]:
        if on_progress:
            on_progress(f"[自动补数据] 日线 {start} ~ {gap['local_min']}")
        r = download_daily(db_path, start, gap["local_min"], on_progress=on_progress)
        total_daily += r.get("rows_synced", 0)
        detail.append(f"日线缺口 {start}~{gap['local_min']} +{r.get('rows_synced',0)} 行")
        ra = download_adj_factor(db_path, start, gap["local_min"], on_progress=on_progress)
        total_adj += ra.get("rows_synced", 0)
        detail.append(f"复权 +{ra.get('rows_synced',0)} 行")

    return {"downloaded": True, "daily_rows": total_daily, "adj_rows": total_adj,
            "detail": "; ".join(detail)}
