"""Download A-share daily bars and adjustment factors into the engine schema."""
from datetime import date, timedelta
import json
import os
from urllib.request import Request, build_opener

import pandas as pd

from data_provider import ADJ_COLS, DAILY_COLS, _write_df
from local_settings import NoRedirect, read_settings


def query(api_name, day, fields, token):
    request = Request("https://api.tushare.pro", json.dumps({
        "api_name": api_name, "token": token,
        "params": {"trade_date": day.strftime("%Y%m%d")},
        "fields": ",".join(fields),
    }).encode(), {"Content-Type": "application/json"})
    try:
        with build_opener(NoRedirect()).open(request, timeout=30) as response:
            payload = json.load(response)
    except (OSError, ValueError):
        raise ValueError("无法连接 Tushare HTTPS 接口") from None
    if payload.get("code") != 0:
        raise ValueError("Tushare 拒绝请求，请检查 Token、接口权限或调用频率")
    data = payload["data"]
    return pd.DataFrame(data["items"], columns=data["fields"])


def download(db_path, start, end, daily, adj):
    token = (os.getenv("TUSHARE_TOKEN") or read_settings().get("tushare_token") or "").strip()
    if not token:
        raise ValueError("请在启动 MiniPTrade 的环境中设置 TUSHARE_TOKEN")
    first, last = date.fromisoformat(start or ""), date.fromisoformat(end or "")
    if not 0 <= (last - first).days <= 30:
        raise ValueError("Tushare 需要明确的起止日期，每次最多 31 个自然日")
    jobs = []
    if daily:
        jobs.append(("daily", "stock_daily", DAILY_COLS, "stock_code", "date"))
    if adj:
        jobs.append(("adj_factor", "adj_factor", ADJ_COLS, "ts_code", "trade_date"))
    results = {"daily": None, "adj_factor": None}
    for api_name, table, columns, code, date_column in jobs:
        fields = ["ts_code", "trade_date", "open", "high", "low", "close", "vol", "amount"] if api_name == "daily" else ADJ_COLS
        batches = []
        for offset in range((last - first).days + 1):
            day = first + timedelta(days=offset)
            if day.weekday() >= 5:
                continue
            frame = query(api_name, day, fields, token)
            if not frame.empty:
                batches.append(frame)
        results[api_name] = {"rows_synced": 0, "errors": []}
        if not batches:
            continue
        frame = pd.concat(batches, ignore_index=True)
        frame["trade_date"] = pd.to_datetime(frame["trade_date"], format="%Y%m%d").dt.date
        if api_name == "daily":
            frame = frame.rename(columns={"ts_code": "stock_code", "trade_date": "date"})
            frame = frame.assign(symbol_type="stock", period="1d",
                                 volume=frame["vol"] * 100, amount=frame["amount"] * 1000)
        results[api_name]["rows_synced"] = _write_df(
            db_path, table, frame, columns, date_column, key_col=code,
        )
    return results
