"""Optional per-symbol market downloads."""
from datetime import date, datetime, time, timedelta
import json
import os
import re
from urllib.parse import urlencode
from urllib.request import Request, build_opener
from zoneinfo import ZoneInfo

import duckdb
import pandas as pd

from data_provider import ADJ_COLS, DAILY_COLS, _write_df
from download_minute import FREQ_MAP, ensure_local_table
from local_settings import NoRedirect, read_settings

CAPABILITIES = {"ftshare": {"1d"}, "baostock": {"1d", "5m", "15m", "30m", "60m"},
                "quantbuddy": {"1d"}}
FIELDS = dict(zip(("开盘价", "最高价", "最低价", "收盘价", "成交量", "成交额"), DAILY_COLS[4:]))
SHANGHAI = ZoneInfo("Asia/Shanghai")


def _quantbuddy(code, first, token):
    days = (datetime.now(SHANGHAI).date() - first).days + 2
    if not 1 <= days <= 60:
        raise ValueError("QuantBuddy 下载仅开放最近 60 个自然日内的日线")
    body = {"assets": [code], "query_type": "window", "window_days": days,
            "fields": list(FIELDS), "options": {"partial_ok": False}}
    req = Request("https://www.quantbuddy.cn/skill/fastQuery",
                  json.dumps(body).encode(), {"Content-Type": "application/json",
                                             "Authorization": f"Bearer {token}"})
    with build_opener(NoRedirect()).open(req, timeout=20) as response:
        payload = json.load(response)
    data = payload.get("data") or payload
    matches = [item for item in (data.get("results") or []) if item.get("ticker") == code]
    if not data.get("success") or len(matches) != 1:
        raise ValueError("QuantBuddy 未返回指定股票的历史行情")
    columns = {}
    for field in matches[0]["fields"]:
        intent = field["intent"]
        if intent in FIELDS:
            if field["unit"] != ("股" if intent == "成交量" else "元"):
                raise ValueError("QuantBuddy 返回了未识别的行情单位")
            columns[FIELDS[intent]] = {item["date"]: item["value"] for item in field["series"]}
    if set(columns) != set(FIELDS.values()):
        raise ValueError("QuantBuddy 未返回完整的日线字段")
    return pd.DataFrame(columns).rename_axis("date").reset_index()


def _baostock(code, first, last, period, *, factors=False):
    import baostock as bs

    if bs.login().error_code != "0":
        raise ValueError("BaoStock 登录失败")
    try:
        number, market = code.split(".")
        stamp = "date" if period == "1d" else "time"
        fields = [stamp, *DAILY_COLS[4:]]
        result = bs.query_history_k_data_plus(
            f"{market.lower()}.{number}", ",".join(fields), start_date=str(first),
            end_date=str(last), frequency="d" if period == "1d" else period[:-1], adjustflag="3",
        )
        rows = []
        while result.error_code == "0" and result.next():
            rows.append(result.get_row_data())
        if result.error_code != "0":
            raise ValueError("BaoStock 行情查询失败")
        frame = pd.DataFrame(rows, columns=fields)
        if period != "1d":
            frame["date"] = pd.to_datetime(frame.pop("time").str[:14], format="%Y%m%d%H%M%S")
        if factors:
            events = bs.query_adjust_factor(f"{market.lower()}.{number}",
                                            start_date="1990-01-01", end_date=str(last))
            values = {}
            while events.error_code == "0" and events.next():
                row = dict(zip(events.fields, events.get_row_data()))
                values[row["dividOperateDate"]] = float(row["backAdjustFactor"])
            if events.error_code != "0" or not values:
                raise ValueError("BaoStock 未返回可用的累计后复权因子")
            dates = pd.Index(sorted(values))
            positions = dates.searchsorted(frame["date"], side="right") - 1
            if (positions < 0).any():
                raise ValueError("BaoStock 因子历史无法覆盖所选行情日期")
            return pd.DataFrame({"trade_date": frame["date"],
                                 "adj_factor": [values[dates[i]] for i in positions]})
        return frame
    finally:
        bs.logout()


def _ftshare(code, first, last, token):
    import ftshare

    client = ftshare.market_api(api_key=token, timeout=15)
    bounds = [int(datetime.combine(day, clock, SHANGHAI).timestamp() * 1000)
              for day, clock in ((first, time.min), (last, time(23, 59, 59)))]
    result = client.stock_candlesticks(symbol=code, interval_unit="day", interval_value=1,
                                       adjust_kind="none", since_ts_millis=bounds[0],
                                       until_ts_millis=bounds[1], limit=1000)
    frame = pd.DataFrame(result).rename(columns={"ts_millis": "date", "timestamp": "date",
                                                "vol": "volume", "turnover": "amount"})
    if not frame.empty and pd.api.types.is_numeric_dtype(frame["date"]):
        frame["date"] = pd.to_datetime(frame["date"], unit="ms", utc=True).dt.tz_convert(SHANGHAI).dt.tz_localize(None)
    return frame


def _ftshare_factors(code, first, last, token):
    query = urlencode({"symbol": code, "start_date": first.strftime("%Y%m%d"),
                       "end_date": last.strftime("%Y%m%d"), "page_size": 2000})
    req = Request(f"https://market.ft.tech/gateway/api/v1/market/data/stock-adjust-factor?{query}",
                  headers={"FTSHARE_API_KEY": token})
    with build_opener(NoRedirect()).open(req, timeout=20) as response:
        data = json.load(response)["data"]
    if data["pages"] > 1 or any(row["symbol"] != code for row in data["records"]):
        raise ValueError("FTShare 返回的复权因子范围异常")
    frame = pd.DataFrame(data["records"])
    if frame.empty:
        return frame
    return frame.rename(columns={"adj_factor": "event_factor", "ex_adj_factor": "adj_factor"})


def download(db_path, source, codes, start, end, period, *, factors=False):
    if factors and source not in {"baostock", "ftshare"}:
        raise ValueError("该数据源未接入复权因子")
    if not factors and period not in CAPABILITIES[source]:
        raise ValueError("该数据源不支持所选周期")
    try:
        first, last = date.fromisoformat(start), date.fromisoformat(end)
    except (TypeError, ValueError):
        raise ValueError("请选择起止日期") from None
    if not 0 <= (last - first).days <= 30:
        raise ValueError("请选择最多 31 个自然日的有效日期区间")
    codes = list(dict.fromkeys(x.strip().upper() for x in codes.replace("，", ",").split(",") if x.strip()))
    if not 1 <= len(codes) <= 10 or any(not re.fullmatch(r"\d{6}\.(SH|SZ)", x) for x in codes):
        raise ValueError("请填写 1–10 个沪深股票代码，例如 600519.SH")
    env = {"ftshare": "FTSHARE_API_KEY", "quantbuddy": "QUANTBUDDY_API_KEY"}.get(source)
    token = (os.getenv(env) or read_settings().get(env.lower())) if env else None
    if env and not token:
        raise ValueError(f"请先配置 {env}")
    batches = []
    for code in codes:
        try:
            if source == "baostock":
                frame = _baostock(code, first, last, period, factors=factors)
            elif source == "ftshare":
                frame = (_ftshare_factors if factors else _ftshare)(code, first, last, token)
            else:
                frame = _quantbuddy(code, first, token)
            if frame.empty:
                continue
            if factors:
                frame["trade_date"] = pd.to_datetime(frame["trade_date"]).dt.date
                frame = frame[frame["trade_date"].between(first, last)].assign(ts_code=code)
                frame["adj_factor"] = pd.to_numeric(frame["adj_factor"])
                if not frame["adj_factor"].between(0, float("inf"), inclusive="neither").all():
                    raise ValueError("复权因子存在无效值")
                batches.append(frame[ADJ_COLS])
                continue
            frame["date"] = pd.to_datetime(frame["date"])
            frame = frame[frame["date"].dt.date.between(first, last)]
            if source == "quantbuddy":
                frame = frame[frame["date"].dt.date < datetime.now(SHANGHAI).date()]
            frame = frame.assign(stock_code=code, symbol_type="stock", period=period)
            frame[DAILY_COLS[4:]] = frame[DAILY_COLS[4:]].apply(pd.to_numeric)
            if frame[DAILY_COLS].isna().any().any():
                raise ValueError("行情含有缺失字段")
            batches.append(frame[DAILY_COLS])
        except ImportError:
            raise ValueError(f"当前环境缺少 {source} SDK") from None
        except Exception:
            raise ValueError(f"{source} 无法获取 {code} 的完整行情，请检查日期、网络和数据源权限") from None
    if not batches or all(frame.empty for frame in batches):
        return 0
    if factors:
        return _write_df(db_path, "adj_factor", pd.concat(batches, ignore_index=True),
                         ADJ_COLS, "trade_date", "ts_code", align_factors=True)
    df = pd.concat(batches, ignore_index=True).drop_duplicates(["stock_code", "date"], keep="last")
    if period == "1d":
        df["date"] = df["date"].dt.date
        return _write_df(db_path, "stock_daily", df, DAILY_COLS, "date", "stock_code")
    table = "stock_" + FREQ_MAP[period]
    with duckdb.connect(db_path, config={"threads": 1, "storage_compatibility_version": "v1.0.0"}) as con:
        con.execute("BEGIN")
        ensure_local_table(con, table)
        con.execute(f"DELETE FROM {table} USING df WHERE {table}.stock_code = df.stock_code AND {table}.date = df.date")
        columns = ",".join(DAILY_COLS)
        con.execute(f"INSERT INTO {table} ({columns}) SELECT {columns} FROM df")
        con.execute("COMMIT")
    return len(df)
