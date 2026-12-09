# -*- coding: utf-8 -*-
"""MiniPTrade 分钟数据下载工具 —— 从依瓦云端下载分钟行情到本地 DuckDB。

用法:
    python download_minute.py --codes 000001.SZ,600519.SH --start 2024-01-01 --end 2024-12-31 --freq 5m

写入本地 DuckDB 的 stock_1min / stock_5min / stock_15min / stock_30min / stock_60min 表
（date 列为分钟时间戳，data_loader 的 get_minute_history 可自动识别并聚合）。
"""
import argparse
import sys
import time

import duckdb
import pandas as pd

DUCKDB_PATH = r'D:/StockData/stock_data.ddb'
FREQ_MAP = {'1m': '1min', '5m': '5min', '15m': '15min', '30m': '30min', '60m': '60min'}
# 云端分钟表名
CLOUD_TABLE = {'1m': 'iwaos_stock_mins_1min', '5m': 'iwaos_stock_mins_5min',
               '15m': 'iwaos_stock_mins_15min', '30m': 'iwaos_stock_mins_30min',
               '60m': 'iwaos_stock_mins_60min'}


def ensure_local_table(con, local_table: str):
    """确保本地分钟表存在（date 列 TIMESTAMP，与 data_loader 兼容）。"""
    con.execute(f"""
        CREATE TABLE IF NOT EXISTS {local_table} (
            stock_code VARCHAR,
            symbol_type VARCHAR DEFAULT 'stock',
            date TIMESTAMP,
            period VARCHAR,
            open DOUBLE,
            high DOUBLE,
            low DOUBLE,
            close DOUBLE,
            volume BIGINT,
            amount DOUBLE,
            created_at TIMESTAMP DEFAULT current_timestamp,
            updated_at TIMESTAMP DEFAULT current_timestamp
        )
    """)


def download(codes, start, end, freq, db_path=DUCKDB_PATH):
    from data_provider import _cloud
    cloud_query = _cloud()
    cloud_table = CLOUD_TABLE[freq]
    local_table = f'stock_{FREQ_MAP[freq]}'
    total_rows = 0
    for code in codes:
        t0 = time.time()
        # 云端 trade_time 是 UTC+8 偏移（01:30 = 09:30 北京时间），需 +8h 对齐本地
        df = cloud_query(f"SELECT * FROM {cloud_table} WHERE stock_code='{code}' AND trade_time>='{start}' AND trade_time < addDays(toDate('{end}'), 1)")
        if df.empty:
            print(f"  {code}: 无数据 ({time.time()-t0:.1f}s)")
            continue
        # 对齐时区: trade_time 是 UTC(+8偏移)，本地存北京时间
        df['date'] = pd.to_datetime(df['trade_time'], utc=True).dt.tz_convert('Asia/Shanghai').dt.tz_localize(None)
        df['period'] = freq
        df = df.rename(columns={'vol': 'volume'})
        df['symbol_type'] = 'stock'
        df['stock_code'] = df['stock_code'].astype(str)
        cols = ['stock_code', 'symbol_type', 'date', 'period', 'open', 'high', 'low', 'close', 'volume', 'amount']
        df = df[cols]
        with duckdb.connect(db_path, config={"threads": 1, "storage_compatibility_version": "v1.0.0"}) as con:
            cols = "stock_code,symbol_type,date,period,open,high,low,close,volume,amount"
            con.execute("BEGIN TRANSACTION")
            ensure_local_table(con, local_table)
            con.execute(f"DELETE FROM {local_table} USING df WHERE {local_table}.stock_code = df.stock_code AND {local_table}.date = df.date")
            con.execute(f"INSERT INTO {local_table} ({cols}) SELECT DISTINCT {cols} FROM df")
            con.execute("COMMIT")
        total_rows += len(df)
        print(f"  {code}: {len(df)} 行 ({time.time()-t0:.1f}s)")
    print(f"\n完成: {len(codes)} 只, 共 {total_rows} 行 -> {local_table}")
    return total_rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--codes', required=True, help='逗号分隔股票代码，如 000001.SZ,600519.SH')
    ap.add_argument('--start', required=True)
    ap.add_argument('--end', required=True)
    ap.add_argument('--freq', default='5m', choices=['1m', '5m', '15m', '30m', '60m'])
    args = ap.parse_args()
    download(args.codes.split(','), args.start, args.end, args.freq)
    print('下载完成')
