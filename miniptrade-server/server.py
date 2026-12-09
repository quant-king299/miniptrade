"""
MiniPTrade 本地回测服务端 (FastAPI)
====================================
把 miniptrade 回测引擎封装为 HTTP 服务，供客户端(Widget/前端)调用。

原创设计，端点风格参考 SimTradeDesk 但实现完全自研：
  POST /api/backtest/run   跑回测，返回结构化结果(净值曲线/交易明细/指标)
  GET  /api/strategies     列出可用策略
  GET  /api/strategies/{name}  读取策略源码
  GET  /api/history        历史回测记录
  GET  /api/health         健康检查

启动:
  python server.py --port 8901
  python server.py --port 8901 --strategies-dir <路径> --data D:/StockData/stock_data.ddb
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import duckdb
import re
import time
import traceback
import threading
from functools import wraps
import uuid
import uvicorn
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Header, Request, Depends
import local_settings as settings
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# ---- 将 miniptrade 引擎加入路径 (默认项目内自带 engine, 可用 MINIPTRADE_ENGINE_DIR 覆盖) ----
SERVER_DIR = os.path.dirname(os.path.abspath(__file__))
if SERVER_DIR not in sys.path:
    sys.path.insert(0, SERVER_DIR)

ENGINE_DIR = os.environ.get(
    "MINIPTRADE_ENGINE_DIR",
    SERVER_DIR,
)
if ENGINE_DIR not in sys.path:
    sys.path.insert(0, ENGINE_DIR)

from engine import BacktestEngine  # noqa: E402

# 参数优化器（同一目录）
import optimizer  # noqa: E402

# 自然语言生成 + 聚宽转换模块（新增功能）
from llm_client import DeepSeekClient, OutputTruncatedError  # noqa: E402
import ptrade_gen  # noqa: E402

# 数据源适配层（方案A：伊瓦云 → 本地引擎 DuckDB）
import data_provider  # noqa: E402

app = FastAPI(title="MiniPTrade Server", version="0.1.0")

_db_gate = threading.Lock()
_db_activity = ""


def database_operation(label, on_busy=None):
    def decorate(fn):
        @wraps(fn)
        def run(*args, **kwargs):
            global _db_activity
            if not _db_gate.acquire(blocking=False):
                message = f"数据库正在{_db_activity or '处理其他任务'}，请稍后重试"
                if on_busy:
                    return on_busy(message)
                raise HTTPException(409, message)
            _db_activity = label
            try:
                return fn(*args, **kwargs)
            finally:
                _db_activity = ""
                _db_gate.release()
        return run
    return decorate


@app.get("/api/data/activity")
def data_activity():
    return {"activity": _db_activity}

# CORS：允许本地前端(Widget/IWAOS)跨域访问
@app.middleware("http")
async def local_requests_only(request: Request, call_next):
    origin = request.headers.get("origin")
    if (request.url.hostname not in {"127.0.0.1", "localhost", "::1"}
            or request.headers.get("sec-fetch-site") == "cross-site"
            or (origin is not None and origin != str(request.base_url).rstrip("/"))):
        return JSONResponse({"detail": "请从本机 MiniPTrade 窗口访问"}, status_code=403)
    return await call_next(request)


# ======================================================================
# 配置（可被 CLI 覆盖）
# ======================================================================
CONFIG = {
    "strategies_dir": str(Path(__file__).parent / "strategies"),
    "duckdb_path": "",
    "history_dir": str(Path(__file__).parent / "history"),
    "benchmark": "000300.SS",
}


def _expand_user(path: str) -> str:
    """展开 ~ 为用户主目录, 并统一为正斜杠。"""
    if not path:
        return ""
    p = os.path.expanduser(path.strip())
    return p.replace("\\", "/")


def _resolve_db_path(data_path: str = "") -> str:
    """解析回测实际使用的 DuckDB 路径。

    data_path 留空/空白 → 用 CONFIG["duckdb_path"]
    data_path 非空      → 展开 ~ 后使用用户指定路径
    """
    if settings.read_settings().get("data_source"):
        return CONFIG["duckdb_path"]
    p = _expand_user(data_path) if data_path and data_path.strip() else _expand_user(CONFIG["duckdb_path"])
    return p


def _load_config() -> None:
    """从配置文件+环境变量加载/覆盖 CONFIG（数据路径/策略目录可配置）。

    优先级（低→高）：
      1. server.py 内置默认值
      2. 配置文件（--config 或 MINIPTRADE_CONFIG 或 server 同目录 config.json）
      3. 环境变量 MINIPTRADE_DATA / MINIPTRADE_STRATEGIES_DIR
      4. CLI 参数（--data / --strategies-dir）
    """
    cfg_path = None
    for cand in (os.environ.get("MINIPTRADE_CONFIG"),
                 str(Path(__file__).parent / "config.json")):
        if cand and os.path.exists(cand):
            cfg_path = cand
            break
    if cfg_path:
        try:
            with open(cfg_path, "r", encoding="utf-8") as _f:
                _cfg = json.load(_f)
            for k in ("strategies_dir", "duckdb_path", "benchmark"):
                if _cfg.get(k):
                    CONFIG[k] = str(_cfg[k])
            print(f"[配置] 已从 {cfg_path} 加载")
        except Exception as _exc:
            print(f"[配置] 读取 {cfg_path} 失败(忽略): {_exc}")
    # 环境变量覆盖
    if os.environ.get("MINIPTRADE_DATA"):
        CONFIG["duckdb_path"] = os.environ["MINIPTRADE_DATA"]
    if os.environ.get("MINIPTRADE_STRATEGIES_DIR"):
        CONFIG["strategies_dir"] = os.environ["MINIPTRADE_STRATEGIES_DIR"]
    # 统一展开 ~ 并规范路径, 保证所有直接使用处拿到绝对路径
    CONFIG["duckdb_path"] = _expand_user(CONFIG["duckdb_path"])


def _require_market_db(data_path: str = "") -> str:
    path = _resolve_db_path(data_path)
    if not path or not Path(path).is_file():
        raise HTTPException(400, "请先在设置中保存可访问的真实行情 DuckDB")
    return path


_load_config()


def _apply_data_settings(values):
    if values.get("duckdb_path"):
        CONFIG["duckdb_path"] = values["duckdb_path"]


_apply_data_settings(settings.read_settings())


def _settings_origin(request: Request):
    if request.headers.get("origin") not in (None, str(request.base_url).rstrip("/")):
        raise HTTPException(403, "请从 MiniPTrade 本机页面打开设置")


MARKET_KEYS = {"tushare": "tushare_token", "ftshare": "ftshare_api_key",
               "quantbuddy": "quantbuddy_api_key"}


class LocalSettingsInput(BaseModel):
    download_source: Optional[str] = None
    download_key: Optional[str] = None
    models: list[str] = Field(default_factory=list, max_length=16)
    profile_id: Optional[str] = None
    data_source: Optional[str] = None
    duckdb_path: Optional[str] = None
    iwa_key: Optional[str] = None
    iwa_endpoint: Optional[str] = None
    model_url: Optional[str] = None
    model_name: Optional[str] = None
    model_key: Optional[str] = None


def _merged_settings(payload, action):
    values = settings.read_settings()
    if ("model" in action and values.get("model_url")
            and payload.model_url is not None
            and payload.model_url.strip().rstrip("/") != values["model_url"].rstrip("/")
            and not (payload.model_key or "").strip()):
        raise HTTPException(400, "切换模型服务地址后，请输入该服务的 API Key")
    allowed = ({"model_url", "model_name", "model_key"} if "model" in action
               else {"data_source", "duckdb_path"} if action == "save-data"
               else {"iwa_key", "iwa_endpoint"})
    for key, value in payload.model_dump(exclude_none=True).items():
        if key in allowed and (value.strip() or key not in {"iwa_key", "model_key"}):
            values[key] = value.strip()
    return values


def _inspect_duckdb(path):
    file = Path(path).expanduser().resolve()
    if not file.is_file():
        raise ValueError("找不到 DuckDB 文件，请输入本机文件的完整路径")
    with duckdb.connect(str(file), read_only=True, config={"threads": 1}) as con:
        sample = con.execute(
            """SELECT d.stock_code, CAST(d.date AS DATE), d.open, d.high, d.low, d.close,
                      d.volume, d.amount, a.adj_factor
               FROM stock_daily d LEFT JOIN adj_factor a
                 ON a.ts_code = d.stock_code AND a.trade_date = d.date
               WHERE d.period = '1d' AND d.symbol_type IN ('stock', 'index')
               LIMIT 1"""
        ).fetchone()
    if sample is None:
        raise ValueError("stock_daily 中没有可用的 1d 日线记录")
    return str(file)


@app.get("/api/local-settings", dependencies=[Depends(_settings_origin)])
def get_local_settings():
    values = settings.read_settings()
    return {
        "active_model_id": values.get("active_model_id"),
        "verified_models": [
            {"id": profile_id, "model": profile["model_name"], "url": profile["model_url"]}
            for profile_id, profile in values.get("verified_models", {}).items()
        ],
        **{key: values.get(key, "") for key in ("data_source", "duckdb_path", "model_url", "model_name")},
        "download_source": values.get("download_source", "iwa"),
        "configured_market_keys": [
            source for source, key in MARKET_KEYS.items() if values.get(key) or os.getenv(key.upper())
        ],
        "has_iwa_key": bool(settings.resolve_iwa_key(values, settings.configured_iwa_endpoint())),
        "iwa_endpoint": settings.configured_iwa_endpoint(),
        "has_model_key": bool(values.get("model_key") or os.getenv("MINIPTRADE_LLM_API_KEY")),
    }


@app.post("/api/local-settings/{action}", dependencies=[Depends(_settings_origin)])
def update_local_settings(action: str, payload: LocalSettingsInput):
    if action == "save-data":
        return _save_data_settings(payload)
    if action == "save-download":
        source = payload.download_source
        if source not in {"iwa", "baostock", *MARKET_KEYS}:
            raise HTTPException(400, "未知下载数据源")
        values = settings.read_settings()
        values["download_source"] = source
        key = (payload.download_key or "").strip()
        if key and source in MARKET_KEYS:
            values[MARKET_KEYS[source]] = key
        settings.save_settings(values)
        return {"message": "下载数据源设置已保存"}
    return _update_local_settings(action, payload)


@database_operation("校验并切换数据库")
def _save_data_settings(payload: LocalSettingsInput):
    return _update_local_settings("save-data", payload)


def _update_local_settings(action: str, payload: LocalSettingsInput):
    global _llm_instance
    values = _merged_settings(payload, action)
    try:
        if action == "activate-model":
            profile = values.get("verified_models", {}).get(payload.profile_id)
            if profile is None:
                raise ValueError("请先验证该模型")
            values.update(profile, active_model_id=payload.profile_id)
            settings.save_settings(values)
            _llm_instance = None
            return {"message": "已切换模型"}
        if action == "model-batch":
            models = list(dict.fromkeys(name.strip() for name in payload.models if name.strip()))
            if not models:
                raise ValueError("当前供应商没有可批量验证的模型")
            config = settings.model_config({**values, "model_name": models[0]})
            results = []
            verified = {}
            for name in models:
                candidate = {"model_url": config["baseURL"], "model_key": config["apiKey"], "model_name": name}
                try:
                    settings.verify_model(candidate)
                except (ValueError, OSError) as exc:
                    results.append({"model": name, "ok": False, "message": str(exc)})
                else:
                    profile_id = str(uuid.uuid5(uuid.NAMESPACE_URL, config["baseURL"] + "#" + name))
                    verified[profile_id] = candidate
                    results.append({"model": name, "ok": True})
            if verified:
                current = settings.read_settings()
                current.setdefault("verified_models", {}).update(verified)
                if not current.get("active_model_id"):
                    selected = next(iter(verified))
                    current.update(verified[selected], active_model_id=selected)
                elif current["active_model_id"] in verified:
                    current.update(verified[current["active_model_id"]])
                settings.save_settings(current)
                _llm_instance = None
            return {"results": results}
        if action == "model-test":
            settings.verify_model(values)
            return {"message": "API Key 和选定模型验证通过"}
        if action == "iwa-test":
            endpoint = settings.iwa_endpoint(payload.iwa_endpoint or settings.configured_iwa_endpoint())
            settings.iwa_query("SELECT stock_code FROM iwaos_daily LIMIT 1",
                               settings.resolve_iwa_key(values, endpoint), endpoint)
            return {"message": "伊瓦数据访问验证通过"}
        if action not in {"save-data", "save-model", "save-iwa"}:
            raise ValueError("未知设置操作")
        if action == "save-data":
            values["duckdb_path"] = _inspect_duckdb(values.get("duckdb_path", ""))
            values["data_source"] = "duckdb"
        elif action == "save-iwa":
            endpoint = settings.iwa_endpoint(payload.iwa_endpoint or settings.configured_iwa_endpoint())
            if not settings.resolve_iwa_key(values, endpoint):
                raise ValueError("请先登录伊瓦 AI，或填写伊瓦数据 Key")
            values["iwa_endpoint"] = endpoint
        else:
            config = settings.model_config(values)
            settings.verify_model(values)
            profile_id = str(uuid.uuid5(uuid.NAMESPACE_URL, config["baseURL"] + "#" + config["model"]))
            values.setdefault("verified_models", {})[profile_id] = {
                "model_url": config["baseURL"], "model_name": config["model"], "model_key": config["apiKey"]
            }
            values["active_model_id"] = profile_id
        settings.save_settings(values)
        _apply_data_settings(values)
        _llm_instance = None
        return {"message": "设置已保存"}
    except (ValueError, OSError, duckdb.Error) as exc:
        raise HTTPException(400, str(exc)) from None

# ======================================================================
# 异步任务基础设施（线程池 + 任务注册表）
# ======================================================================
_task_executor = ThreadPoolExecutor(max_workers=4)
_tasks: dict = {}
_tasks_lock = threading.Lock()


def _create_task(task_type: str) -> str:
    """创建任务记录，返回 task_id。"""
    task_id = uuid.uuid4().hex[:12]
    with _tasks_lock:
        _tasks[task_id] = {
            "task_id": task_id,
            "type": task_type,
            "status": "pending",  # pending/running/done/error/cancelled
            "progress": 0,
            "created_at": time.time(),
            "result": None,
            "error": None,
            "cancel": False,
        }
    return task_id


def _get_task(task_id: str) -> dict:
    with _tasks_lock:
        t = _tasks.get(task_id)
        if t is None:
            raise HTTPException(status_code=404, detail=f"任务不存在: {task_id}")
        return {
            "task_id": t["task_id"],
            "type": t["type"],
            "status": t["status"],
            "progress": t["progress"],
            "error": t["error"],
        }


def _finish_task(task_id: str, result=None, error=None):
    with _tasks_lock:
        t = _tasks.get(task_id)
        if t:
            t["result"] = result
            t["error"] = error
            t["status"] = "error" if error else "done"
            t["progress"] = 100


def _mark_running(task_id: str):
    with _tasks_lock:
        t = _tasks.get(task_id)
        if t:
            t["status"] = "running"


def _update_progress(task_id: str, progress: float):
    """更新任务进度(0-100)，供异步回测 worker 上报真实进度。"""
    with _tasks_lock:
        t = _tasks.get(task_id)
        if t:
            t["progress"] = max(0, min(100, round(progress, 1)))


def _is_cancelled(task_id: str) -> bool:
    with _tasks_lock:
        t = _tasks.get(task_id)
        return bool(t and t["cancel"])


def _request_cancel(task_id: str):
    with _tasks_lock:
        t = _tasks.get(task_id)
        if t:
            t["cancel"] = True


# ======================================================================
# 请求/响应模型
# ======================================================================
class BacktestRequest(BaseModel):
    strategy: str                                  # 策略文件名(含或不含 .py)
    start_date: str = "2024-01-01"
    end_date: str = "2024-12-31"
    capital: float = 100000
    frequency: str = "1d"
    benchmark: str = "000300.SS"
    strict_mode: bool = False                      # 严格模式: 按原生 PTrade 行为报错
    data_path: str = ""                            # 留空使用已配置的 DuckDB


# ======================================================================
# 工具函数
# ======================================================================
def _resolve_strategy(name: str) -> Path:
    """把策略名解析为文件路径，防止路径穿越。"""
    name = name.replace("\\", "/").split("/")[-1]
    if not name.endswith(".py"):
        name += ".py"
    p = Path(CONFIG["strategies_dir"]) / name
    if not p.exists():
        raise HTTPException(status_code=404, detail=f"策略不存在: {name}")
    return p


def _load_history() -> list:
    p = CONFIG["history_dir"]
    if os.path.exists(p):
        try:
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
    return []


_history_lock = threading.Lock()


def _write_history(hist):
    path = Path(CONFIG["history_dir"])
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temp.open("w", encoding="utf-8") as f:
            json.dump(hist, f, ensure_ascii=False, separators=(",", ":"))
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _save_history(entry: dict, result: dict):
    entry.setdefault("id", uuid.uuid4().hex[:10])
    try:
        with _history_lock:
            hist = _load_history()
            hist.insert(0, {**entry, "result": result})
            _write_history(hist[:100])
    except (OSError, TypeError, ValueError):
        traceback.print_exc()


def _diagnose_backtest(result: dict, strategy_path: str, capital: float) -> dict:
    """回测结果自动诊断: 0成交/低成交归因 (资金不足一手/无行情/代码异常/信号未触发)。"""
    diag = {"level": "", "title": "", "detail": "", "suggestions": []}
    try:
        trades = result.get("trades", [])
        metrics = result.get("metrics", {})
        if trades:
            if len(trades) <= 2:
                diag = {"level": "info", "title": f"回测完成，仅 {len(trades)} 笔交易",
                        "detail": "交易笔数较少，可能是策略信号条件较严格或标的单一。",
                        "suggestions": []}
            return diag
        # ---- 0 成交: 归因分析 ----
        try:
            with open(strategy_path, encoding="utf-8") as f:
                code = f.read()
        except Exception:
            code = ""
        sec_codes = [c for c in dict.fromkeys(re.findall(
            r"['\"](\d{6}\.(?:SZ|SH|SS|XSHE|XSHG))['\" ]", code))
            if not c.startswith(('000300', '000905', '000001.SS', '399001'))]  # 排除常见基准指数
        reasons = []
        has_order = bool(re.search(r"\b(order|order_value|order_target|order_target_value)\s*\(", code))
        for sec in sec_codes[:8]:
            base = sec.split(".")[0]
            sql = ("SELECT close FROM stock_daily WHERE stock_code LIKE "
                   f"'{base}.%' AND period='1d' AND symbol_type='stock' "
                   "ORDER BY date DESC LIMIT 1")
            row = None
            try:
                con = duckdb.connect(CONFIG["duckdb_path"], read_only=True, config={"threads": 1})
                row = con.execute(sql).fetchone()
                con.close()
            except Exception:
                row = None
            if row is None:
                reasons.append(f"{sec} 本地无行情数据")
                continue
            last_close = float(row[0])
            if int(capital / last_close / 100) < 1:
                reasons.append(
                    f"{sec} 最新股价 {last_close:.2f} 元, 一手需 {last_close*100:,.0f} 元, "
                    f"本金 {capital:,.0f} 元买不起一手 → 所有买单被取消")
        if not has_order:
            reasons.append("策略代码中未检测到任何下单调用 (order/order_value/order_target)")
        if not reasons:
            reasons.append("下单调用存在且资金充足, 但回测期间策略条件从未满足 (信号未触发)")
        diag = {
            "level": "warning",
            "title": "回测完成，但 0 笔交易",
            "detail": "；".join(reasons[:3]),
            "suggestions": [
                "提高本金(至少 股价×100) 或改用低价标的",
                "查看日志面板 [WARNING] 委托取消的具体原因",
                "点击 AI 面板的「分析本次回测」让 AI 给出修改方案",
            ][:3],
        }
    except Exception as e:
        diag = {"level": "", "title": "", "detail": f"诊断失败: {e}", "suggestions": []}
    return diag


@app.delete("/api/history/{hid}")
def delete_history(hid: str):
    """删除一条回测历史记录。"""
    with _history_lock:
        hist = _load_history()
        new_hist = [x for x in hist if x.get("id") != hid]
        if len(new_hist) == len(hist):
            raise HTTPException(status_code=404, detail=f"记录不存在: {hid}")
        try:
            _write_history(new_hist)
        except OSError:
            raise HTTPException(500, "无法更新回测历史文件") from None
    return {"ok": True, "deleted": hid}


class OptimizeRequest(BaseModel):
    strategy: str
    optimization_start: str = "2024-01-01"
    optimization_end: str = "2024-06-30"
    holdout_start: Optional[str] = None
    holdout_end: Optional[str] = None
    initial_capital: float = 100000
    n_trials: Optional[int] = None
    parameters: Optional[dict[str, list[int | float]]] = None
    objective: str = "sharpe"


# ======================================================================
# 接口
# ======================================================================
# 独立网页版前端（浏览器访问 http://127.0.0.1:8901 即用，不依赖 IWAOS）
WEBUI_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "webui")
_resource_dir = Path(SERVER_DIR) if getattr(sys, "frozen", False) else Path(SERVER_DIR).parent / "miniptrade-electron"
_node_modules = _resource_dir / "node_modules"
for _route, _assets in (
    ("/vendor/echarts", _node_modules / "echarts" / "dist"),
    ("/vendor/monaco", _node_modules / "monaco-editor" / "min" / "vs"),
):
    if _assets.is_dir():
        app.mount(_route, StaticFiles(directory=_assets))
if os.path.isdir(WEBUI_DIR):
    app.mount("/static", StaticFiles(directory=WEBUI_DIR), name="webui")

    @app.get("/")
    def index():
        resp = FileResponse(os.path.join(WEBUI_DIR, "index.html"))
        # 强制不缓存: 前端修复后浏览器必须拉最新版, 否则旧 JS 缓存导致曲线/详情不渲染
        resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        resp.headers["Pragma"] = "no-cache"
        resp.headers["Expires"] = "0"
        return resp


@app.get("/icon.png", include_in_schema=False)
def app_icon():
    icon = _resource_dir / "icon.png"
    return FileResponse(icon, media_type="image/png")


@app.get("/api/health")
def health():
    return {"status": "ok", "engine": "miniptrade", "version": "0.1.0"}


@app.get("/api/config")
def get_config():
    """返回当前配置(前端展示数据源路径默认值等)。"""
    return {
        "duckdb_path": _resolve_db_path(),
        "duckdb_default": _resolve_db_path(),
        "strategies_dir": CONFIG["strategies_dir"],
        "benchmark": CONFIG["benchmark"],
    }


# ======================================================================
# 自然语言生成 PTrade 策略 + 聚宽转 PTrade（新增模块）
# ======================================================================
class ChatRequest(BaseModel):
    prompt: str
    purpose: str = "generation"          # generation / editing
    existing_code: str = ""
    max_tokens: int = 4000
    # ---- 运行时上下文 (前端注入, 让 AI 感知回测环境) ----
    capital: float | None = None         # 当前本金
    strategy_name: str = ""              # 当前策略名
    last_backtest_log: str = ""          # 最近一次回测日志尾部
    last_diagnosis: str = ""             # 最近一次诊断结论


class ConvertRequest(BaseModel):
    source_code: str
    engine: str = "model"                # model / easyxt_rules
    prompt: str = ""
    max_tokens: int = 4000


_llm_instance: Optional[DeepSeekClient] = None


def _get_llm() -> DeepSeekClient:
    global _llm_instance
    if _llm_instance is None:
        values = settings.read_settings()
        if not values.get("model_url"):
            raise HTTPException(400, "请先在设置中配置 AI 大模型")
        _llm_instance = DeepSeekClient(settings.model_config(values))
    return _llm_instance


def _stream_ptrade(run):
    """把生成/转换过程包装成 ndjson 流式事件（SSE）。"""
    from queue import SimpleQueue
    from threading import Thread
    from fastapi.responses import StreamingResponse
    events = SimpleQueue()

    def work():
        try:
            def emit(text):
                events.put({"type": "delta", "text": text})

            emit.status = lambda text: events.put({"type": "status", "text": text})
            result = run(emit)
            events.put({"type": "result", "result": result})
        except HTTPException as exc:
            events.put({"type": "error", "status": exc.status_code, "detail": exc.detail})
        except OutputTruncatedError as exc:
            events.put({"type": "error", "status": 422, "detail": str(exc)})
        except Exception:
            import traceback as _tb
            _tb.print_exc()
            events.put({"type": "error", "status": 500, "detail": "请求失败，请稍后重试"})

    def generate():
        Thread(target=work, daemon=True).start()
        while True:
            event = events.get()
            yield json.dumps(event, ensure_ascii=False) + "\n"
            if event["type"] in ("result", "error"):
                break

    return StreamingResponse(generate(), media_type="application/x-ndjson")


def _build_runtime_context(req: ChatRequest) -> str:
    """把回测运行时事实拼成提示词, 注入 AI 上下文, 让其规避资金/数据不可行问题。"""
    parts = []
    if req.capital is not None:
        parts.append(f"用户当前回测本金: {req.capital:,.0f} 元")
        # 提取标的并查最新股价, 计算可买手数
        codes = list(dict.fromkeys(re.findall(
            r"['\"](\d{6}\.(?:SZ|SH|SS|XSHE|XSHG))['\" ]", req.existing_code or req.prompt)))
        for sec in codes[:5]:
            base = sec.split(".")[0]
            try:
                con = duckdb.connect(CONFIG["duckdb_path"], read_only=True, config={"threads": 1})
                row = con.execute(
                    "SELECT close FROM stock_daily WHERE stock_code LIKE "
                    f"'{base}.%' AND period='1d' AND symbol_type='stock' "
                    "ORDER BY date DESC LIMIT 1").fetchone()
                con.close()
            except Exception:
                row = None
            if row:
                px = float(row[0])
                lots = int(req.capital / px / 100)
                warn = ("⚠ 本金不足以买一手!" if lots < 1
                        else f"约可买 {lots} 手 ({lots*100} 股)")
                parts.append(f"标的 {sec} 最新收盘 {px:.2f} 元/股 → 本金 {req.capital:,.0f} 元{warn}")
            else:
                parts.append(f"标的 {sec} 本地无行情数据(回测将无数据)")
    if req.strategy_name:
        parts.append(f"当前编辑的策略文件: {req.strategy_name}")
    if req.last_diagnosis:
        parts.append(f"最近一次回测诊断: {req.last_diagnosis}")
    if req.last_backtest_log:
        tail = req.last_backtest_log[-1500:]
        parts.append(f"最近一次回测日志尾部:\n{tail}")
    if not parts:
        return ""
    return (
        "\n\n[运行时环境事实 — 生成代码时必须遵守]\n" + "\n".join(parts) +
        "\n注意: A股一手=100股, order_value 按股价折算股数, 本金不足一手时委托会被取消(0成交)。"
        "若本金不足, 请主动换用低价标的或提示用户提高本金。\n"
    )


@app.post("/api/chat")
def api_chat(req: ChatRequest, accept: str = Header(default="")):
    """自然语言生成/修改/解释/问答 PTrade。返回 ndjson 流或完整结果。"""
    if not req.prompt.strip() and not req.existing_code:
        raise HTTPException(400, "请输入策略需求描述")
    # 注入运行时上下文
    _rt = _build_runtime_context(req)
    if _rt:
        req.prompt = req.prompt + _rt
    purpose = req.purpose or "generation"
    # 解释/问答/修改 走通用对话
    if purpose in ("explain", "edit", "chat"):
        if "application/x-ndjson" in accept:
            return _stream_ptrade(lambda emit: ptrade_gen.chat_ptrade(
                prompt=req.prompt, purpose=purpose, existing_code=req.existing_code,
                max_tokens=req.max_tokens, on_delta=emit, llm=_get_llm()))
        return ptrade_gen.chat_ptrade(
            prompt=req.prompt, purpose=purpose, existing_code=req.existing_code,
            max_tokens=req.max_tokens, llm=_get_llm())
    # 生成/修改策略代码
    if "application/x-ndjson" in accept:
        return _stream_ptrade(lambda emit: ptrade_gen.generate_ptrade(
            prompt=req.prompt, existing_code=req.existing_code,
            purpose=req.purpose, max_tokens=req.max_tokens, on_delta=emit,
            llm=_get_llm()))
    return ptrade_gen.generate_ptrade(
        prompt=req.prompt, existing_code=req.existing_code,
        purpose=req.purpose, max_tokens=req.max_tokens, llm=_get_llm())


@app.post("/api/convert")
def api_convert(req: ConvertRequest, accept: str = Header(default="")):
    """聚宽源码 -> PTrade。engine=model/easyxt_rules。返回流式或完整结果。"""
    if not req.source_code.strip():
        raise HTTPException(400, "请提供聚宽策略源码")
    if "application/x-ndjson" in accept:
        return _stream_ptrade(lambda emit: ptrade_gen.convert_joinquant_ptrade(
            source_code=req.source_code, engine=req.engine, prompt=req.prompt,
            on_delta=emit, llm=_get_llm()))
    return ptrade_gen.convert_joinquant_ptrade(
        source_code=req.source_code, engine=req.engine, prompt=req.prompt,
        llm=_get_llm())


@app.post("/api/generated/save")
def save_generated(body: dict):
    """把生成/转换的策略代码保存为 .py 文件。body: {name, code}。"""
    name = (body.get("name") or "").replace("\\", "/").split("/")[-1]
    code = body.get("code", "")
    if not name or not code.strip():
        raise HTTPException(400, "需要 name 和 code")
    if not name.endswith(".py"):
        name += ".py"
    try:
        compile(code, name, "exec", dont_inherit=True)
    except SyntaxError as exc:
        raise HTTPException(400, f"代码语法错误: {exc}") from exc
    path = ptrade_gen.save_strategy(code, name, CONFIG["strategies_dir"])
    return {"ok": True, "path": str(path), "name": name, "strategies": [
        f[:-3] for f in sorted(os.listdir(CONFIG["strategies_dir"])) if f.endswith(".py")
    ]}


@app.post("/api/strategies/save")
def save_strategy_new(body: dict):
    """把生成/转换的策略代码保存为 .py 文件。body: {name, code}。"""
    name = (body.get("name") or "").replace("\\", "/").split("/")[-1]
    code = body.get("code", "")
    if not name or not code.strip():
        raise HTTPException(400, "需要 name 和 code")
    if not name.endswith(".py"):
        name += ".py"
    try:
        compile(code, name, "exec", dont_inherit=True)
    except SyntaxError as exc:
        raise HTTPException(400, f"代码语法错误: {exc}") from exc
    path = ptrade_gen.save_strategy(code, name, CONFIG["strategies_dir"])
    return {"ok": True, "path": str(path), "name": name, "strategies": [
        f[:-3] for f in sorted(os.listdir(CONFIG["strategies_dir"])) if f.endswith(".py")
    ]}


_NEW_STRATEGY_TEMPLATE = '''# -*- coding: utf-8 -*-
"""
新建策略模板
===========
按 PTrade 规范实现 initialize(context) 与 handle_data(context, data)。
数据: 本地 DuckDB 日线 (D:/StockData/stock_data.ddb)
"""

def initialize(context):
    # 标的与参数在这里配置
    g.security = '000001.SZ'
    set_benchmark('000300.SS')

def handle_data(context, data):
    # 策略逻辑写在这里
    # 历史数据: hist = get_history(N, '1d', ['close'], g.security)
    # 下单: order_value(g.security, value) / order_target(g.security, amount)
    pass
'''


@app.post("/api/strategies/create")
def create_strategy(body: dict):
    """新建一个空白策略文件。body: {name}，返回 {ok, name, strategies}。"""
    name = (body.get("name") or "").replace("\\", "/").split("/")[-1].replace(".py", "")
    if not name:
        raise HTTPException(400, "需要 name")
    sdir = CONFIG["strategies_dir"]
    if not os.path.isdir(sdir):
        os.makedirs(sdir, exist_ok=True)
    path = os.path.join(sdir, name + ".py")
    if os.path.exists(path):
        raise HTTPException(409, f"策略已存在: {name}")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_NEW_STRATEGY_TEMPLATE)
    return {"ok": True, "name": name, "strategies": [
        f[:-3] for f in sorted(os.listdir(sdir)) if f.endswith(".py")
    ]}


@app.get("/api/strategies")
def list_strategies():
    """列出可用策略文件。"""
    sdir = CONFIG["strategies_dir"]
    if not os.path.isdir(sdir):
        return {"strategies": [], "error": f"策略目录不存在: {sdir}"}
    files = []
    for f in sorted(os.listdir(sdir)):
        if f.endswith(".py"):
            files.append({
                "name": f[:-3],
                "file": f,
                "path": os.path.join(sdir, f),
            })
    return {"strategies": files, "dir": sdir}


@app.get("/api/strategies/{name}")
def get_strategy(name: str):
    """读取策略源码。"""
    p = _resolve_strategy(name)
    try:
        code = p.read_text(encoding="utf-8")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"读取失败: {e}")
    return {"name": p.stem, "file": p.name, "code": code}


@app.put("/api/strategies/{name}")
def save_strategy(name: str, body: dict):
    """保存策略源码（仅允许覆盖已存在策略）。"""
    p = _resolve_strategy(name)
    code = (body or {}).get("code")
    if code is None:
        raise HTTPException(status_code=400, detail="缺少 code 字段")
    try:
        # 语法校验
        compile(code, str(p), "exec")
    except SyntaxError as e:
        raise HTTPException(status_code=400, detail=f"语法错误: {e}")
    try:
        p.write_text(code, encoding="utf-8")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"保存失败: {e}")
    return {"saved": True, "name": p.stem}


# PTrade API 补全数据（供 Monaco 编辑器自动补全）
_PTRADE_COMPLETIONS = [
    {"label": n, "kind": "function", "insertText": n + "(", "detail": "PTrade API"}
    for n in [
        "last_price", "paused", "every_bar", "get_history", "get_fundamentals",
        "get_index_stocks", "get_stock_status", "get_industry_for_stocks",
        "get_instruments", "get_previous_trading_date", "get_next_trading_date",
        "get_trading_dates", "get_mtss_data", "get_lb_rb_data", "get_price",
        "get_current_data", "order", "order_target", "order_value",
        "order_target_value", "order_shares", "order_lots", "set_yesterday_position",
        "get_yesterday_position", "cancel_order", "get_open_orders", "get_orders",
        "get_trades", "get_position", "get_positions", "run_daily", "run_weekly",
        "run_monthly", "run_interval", "set_benchmark", "set_universe",
        "set_slippage", "set_fixed_slippage", "set_limit_mode", "set_commission",
        "set_stamp_duty", "set_transfer_fee", "set_option", "set_price_limit",
        "log", "record", "plot",
    ]
]


@app.get("/api/editor/completions")
def editor_completions():
    """返回 PTrade API 补全数据。"""
    return _PTRADE_COMPLETIONS


@app.post("/api/backtest/demo")
@database_operation("运行示例")
def run_demo_backtest(source: str = "local"):
    if source != "local":
        raise HTTPException(400, "示例回测仅支持设置中选定的 DuckDB")
    db_path = _resolve_db_path()
    if not Path(db_path).is_file():
        raise HTTPException(400, "请先在设置中保存有真实日线的 DuckDB")
    with duckdb.connect(db_path, read_only=True, config={"threads": 1}) as con:
        days = con.execute("""
            SELECT DISTINCT CAST(date AS DATE) AS trading_date FROM stock_daily
            WHERE stock_code = '000001.SZ' AND period = '1d'
            ORDER BY trading_date DESC LIMIT 60
        """).fetchall()
    if not days:
        raise HTTPException(400, "该库没有示例标的 000001.SZ 的真实日线")
    strategy = Path(__file__).with_name("examples") / "first_backtest.py"
    engine = BacktestEngine(db_path, str(days[-1][0]), str(days[0][0]))
    try:
        engine.run(str(strategy))
    except (ValueError, duckdb.Error) as exc:
        raise HTTPException(400, f"无法使用该 DuckDB 运行示例：{exc}") from None
    if engine.last_result is None:
        raise HTTPException(500, engine.last_error or "示例回测未完成")
    return {**engine.last_result, "demo_source": "local", "frequency": "1d",
            "market_source": Path(db_path).name}


@app.post("/api/backtest/run")
@database_operation("回测")
def run_backtest(req: BacktestRequest):
    """使用配置的 DuckDB 跑回测，返回结构化结果。"""
    _dp = _require_market_db(req.data_path)
    p = _resolve_strategy(req.strategy)
    t0 = time.time()
    try:
        print(f"[回测] 数据源: {_dp} (请求 data_path={req.data_path!r})")
        engine = BacktestEngine(
            duckdb_path=_dp,
            start_date=req.start_date,
            end_date=req.end_date,
            initial_capital=req.capital,
            frequency=req.frequency,
            benchmark=req.benchmark,
            strict_mode=req.strict_mode,
        )
        report_text = engine.run(str(p))
        if engine.last_result is None:
            raise HTTPException(status_code=400,
                detail=getattr(engine, "last_error", None) or "策略初始化失败")
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"回测执行失败: {e}")

    elapsed = round(time.time() - t0, 2)
    result = engine.last_result or {}
    result["elapsed_sec"] = elapsed
    result["frequency"] = req.frequency
    result["market_source"] = Path(_dp).name
    result["diagnosis"] = _diagnose_backtest(result, str(p), req.capital)

    # 存入历史
    _save_history({
        "id": uuid.uuid4().hex[:10],
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "strategy": p.stem,
        "start_date": req.start_date,
        "end_date": req.end_date,
        "capital": req.capital,
        "frequency": req.frequency,
        "benchmark": req.benchmark,
        "elapsed_sec": elapsed,
        "metrics": result.get("metrics", {}),
    }, result)

    return result


@app.get("/api/optimize/suggestions/{strategy}")
def optimize_suggestions(strategy: str):
    source = _resolve_strategy(strategy).read_text(encoding="utf-8-sig")
    try:
        return {"parameters": optimizer.suggested_parameters(source)}
    except SyntaxError as exc:
        raise HTTPException(400, f"策略语法错误：{exc.msg}") from None


@app.post("/api/optimize/run")
@database_operation("优化")
def run_optimize(req: OptimizeRequest):
    """运行参数优化（网格/随机搜索 + walk-forward 验证）。"""
    db_path = _require_market_db()
    p = _resolve_strategy(req.strategy)
    t0 = time.time()
    try:
        result = optimizer.run_optimization(
            strategy_path=str(p),
            optimization_start=req.optimization_start,
            optimization_end=req.optimization_end,
            holdout_start=req.holdout_start,
            holdout_end=req.holdout_end,
            initial_capital=req.initial_capital,
            n_trials=req.n_trials,
            parameters=req.parameters,
            objective=req.objective,
            duckdb_path=db_path,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    except Exception:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="优化执行失败，详见服务端日志")

    result["elapsed_sec"] = round(time.time() - t0, 2)
    return result


# ---- 异步回测任务 ----
@app.post("/api/backtest/async/run")
def run_backtest_async(req: BacktestRequest):
    """异步启动回测，立即返回 task_id。回测前自动补全数据缺口。"""
    db_path = _require_market_db(req.data_path)
    p = _resolve_strategy(req.strategy)
    task_id = _create_task("backtest")

    @database_operation("回测", on_busy=lambda message: _finish_task(task_id, error=message))
    def _worker():
        _mark_running(task_id)
        _t_start = time.time()
        try:
            _dp = db_path
            print(f"[回测] 数据源: {_dp} (请求 data_path={req.data_path!r})")
            engine = BacktestEngine(
                duckdb_path=_dp,
                start_date=req.start_date,
                end_date=req.end_date,
                initial_capital=req.capital,
                frequency=req.frequency,
                benchmark=req.benchmark,
                strict_mode=req.strict_mode,
            )
            engine.run(str(p), progress_cb=lambda done, total: _update_progress(task_id, done * 100.0 / total if total else 0))
            if _is_cancelled(task_id):
                _finish_task(task_id, error="已取消")
                return
            if engine.last_result is None:
                # 策略加载/初始化失败 (如严格模式下原生对齐校验报错)
                _err = getattr(engine, "last_error", None) or "策略初始化失败 (详见服务端日志)"
                _finish_task(task_id, error=_err)
                return
            result = engine.last_result
            result["elapsed_sec"] = round(time.time() - _t_start, 2)
            result["frequency"] = req.frequency
            result["market_source"] = Path(_dp).name
            # 自动诊断 (0成交归因等)
            result["diagnosis"] = _diagnose_backtest(result, str(p), req.capital)
            # 存入历史 (异步回测同样记录)
            _save_history({
                "id": uuid.uuid4().hex[:10],
                "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                "strategy": p.stem,
                "start_date": req.start_date,
                "end_date": req.end_date,
                "capital": req.capital,
                "frequency": req.frequency,
                "benchmark": req.benchmark,
                "elapsed_sec": result["elapsed_sec"],
                "metrics": result.get("metrics", {}),
            }, result)
            _finish_task(task_id, result=result)
        except Exception as e:
            _finish_task(task_id, error=str(e))

    _task_executor.submit(_worker)
    return {"task_id": task_id, "status": "pending"}


@app.get("/api/backtest/async/{task_id}/status")
def backtest_async_status(task_id: str):
    return _get_task(task_id)


@app.get("/api/backtest/async/{task_id}/result")
def backtest_async_result(task_id: str):
    with _tasks_lock:
        t = _tasks.get(task_id)
        if t is None:
            raise HTTPException(status_code=404, detail=f"任务不存在: {task_id}")
        if t["status"] == "done":
            return {"status": "done", "result": t["result"]}
        if t["status"] == "error":
            return {"status": "error", "error": t["error"]}
        return {"status": t["status"], "progress": t["progress"]}


@app.post("/api/backtest/async/{task_id}/cancel")
def backtest_async_cancel(task_id: str):
    _request_cancel(task_id)
    return {"status": "cancelled", "task_id": task_id}


@app.get("/api/history")
def get_history():
    return {"history": [
        {key: value for key, value in entry.items() if key != "result"}
        for entry in _load_history()
    ]}


@app.get("/api/history/{hid}")
def get_history_result(hid: str):
    for entry in _load_history():
        if entry.get("id") == hid:
            return {"result": entry.get("result")}
    raise HTTPException(404, "历史记录不存在")


# ======================================================================
# 分钟数据下载 API（从依瓦云端下载分钟行情到本地 DuckDB）
# ======================================================================
class MinuteDownloadRequest(BaseModel):
    codes: str = ""           # 逗号分隔，如 000001.SZ,600519.SH
    start_date: str = "2024-01-01"
    end_date: str = "2024-12-31"
    freq: str = "5m"          # 1m/5m/15m/30m/60m


@app.post("/api/minute/download")
def download_minute_api(req: MinuteDownloadRequest):
    """兼容旧接口，使用与数据页相同的校验和写库路径。"""
    result = data_download_api(DataDownloadRequest(
        codes=req.codes, start_date=req.start_date, end_date=req.end_date,
        minute=req.freq, daily=False, adj=False,
    ))
    if not req.freq:
        raise HTTPException(400, "请选择分钟周期")
    from download_minute import FREQ_MAP
    codes = list(dict.fromkeys(c.strip().upper() for c in req.codes.replace("，", ",").split(",") if c.strip()))
    return {"ok": True, "rows": result["minute_rows"],
            "table": f"stock_{FREQ_MAP[req.freq]}", "codes": codes}


# ======================================================================
# 数据下载 API（方案A：伊瓦云 → 本地引擎 DuckDB）
# ======================================================================
def _auto_ensure_data(start_date: str, end_date: str):
    """回测前自动补数据: 检测 [start,end] 缺口并增量下载缺失部分。
    仅在本地数据覆盖不足时触发, 已覆盖则无操作(零开销)。
    """
    if settings.read_settings().get("data_source") != "iwa" or not start_date or not end_date:
        return
    db_path = str(settings.IWA_DB)
    gap = data_provider.check_data_gap(db_path, start_date, end_date)
    if gap["ok"]:
        return
    print(f"[自动补数据] 回测区间 {start_date}~{end_date} 超出本地覆盖"
          f"({gap['local_min']}~{gap['local_max']}), 自动增量下载...")
    data_provider.ensure_data_coverage(
        db_path, start_date, end_date,
        on_progress=lambda m: print(m))


class DataDownloadRequest(BaseModel):
    source: str = "iwa"
    minute: str = ""
    codes: str = ""
    start_date: str = ""      # 留空 = 增量（从本地 max 续下）
    end_date: str = ""        # 留空 = 今天
    daily: bool = True         # 下载日线
    adj: bool = True           # 下载复权因子


@app.get("/api/data/status")
@database_operation("读取覆盖情况")
def data_status_api():
    """返回本地数据覆盖情况（供前端展示）。"""
    db_path = _resolve_db_path()
    return {**data_provider.data_status(db_path), "backtest_db_path": db_path}


@app.post("/api/data/download")
@database_operation("下载更新")
def data_download_api(req: DataDownloadRequest):
    """从伊瓦云下载日线/复权因子到本地引擎 DuckDB。返回各表同步行数。"""
    if not settings.read_settings().get("duckdb_path"):
        raise HTTPException(400, "请先在设置中选择并保存 DuckDB")
    db_path = _resolve_db_path()
    if not Path(db_path).is_file():
        raise HTTPException(400, "找不到已选的 DuckDB，请在设置中检查文件路径")
    start = req.start_date or None
    end = req.end_date or None
    if req.source in {"ftshare", "baostock", "quantbuddy"}:
        from extra_market_data import download
        if (req.daily and req.minute) or not (req.daily or req.minute or req.adj):
            raise HTTPException(400, "请选择日线、分钟行情或复权因子，日线和分钟行情请分开下载")
        if req.adj and req.source == "quantbuddy":
            raise HTTPException(400, "QuantBuddy 暂未接入复权因子")
        result = {}
        if req.adj:
            try:
                rows = download(db_path, req.source, req.codes, start, end, "1d", factors=True)
                result["adj_factor"] = {"rows_synced": rows, "errors": [] if rows else ["所选范围没有复权因子"]}
            except (ValueError, duckdb.Error) as exc:
                message = str(exc) if isinstance(exc, ValueError) else "复权因子写库失败，请检查表结构和写权限"
                result["adj_factor"] = {"rows_synced": 0, "errors": [message]}
        if req.daily or req.minute:
            try:
                rows = download(db_path, req.source, req.codes, start, end, req.minute or "1d")
                if not rows:
                    raise ValueError("所选范围没有可写入的行情")
                result.update({"minute_rows": rows} if req.minute else
                              {"daily": {"rows_synced": rows, "errors": []}})
            except (ValueError, duckdb.Error) as exc:
                message = str(exc) if isinstance(exc, ValueError) else "行情写库失败，请检查表结构和写权限"
                if not result:
                    raise HTTPException(400 if isinstance(exc, ValueError) else 409, message) from None
                result["daily"] = {"rows_synced": 0, "errors": [message]}
        return result
    if req.source == "tushare":
        from tushare_data import download
        if req.minute or not (req.daily or req.adj):
            raise HTTPException(400, "Tushare 当前支持股票日线和复权因子，请取消分钟周期")
        if not start or not end:
            raise HTTPException(400, "请选择 Tushare 下载的起止日期")
        try:
            return download(db_path, start, end, req.daily, req.adj)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        except duckdb.Error:
            raise HTTPException(409, "Tushare 写库失败，请检查表结构与写权限") from None
    if req.source != "iwa":
        raise HTTPException(400, "未知行情数据源")
    result = {"daily": None, "adj_factor": None}
    if req.minute:
        from datetime import date
        from download_minute import FREQ_MAP, download
        codes = list(dict.fromkeys(c.strip().upper() for c in req.codes.replace("，", ",").split(",") if c.strip()))
        try:
            first, last = date.fromisoformat(start or ""), date.fromisoformat(end or "")
            if last < first or (last - first).days > 30:
                raise ValueError
        except ValueError:
            raise HTTPException(400, "分钟下载需要明确的起止日期，最多 31 个自然日") from None
        if req.minute not in FREQ_MAP or not 1 <= len(codes) <= 10 or any(
            not re.fullmatch(r"[0-9]{6}\.(SH|SZ|BJ)", code) for code in codes
        ):
            raise HTTPException(400, "请选择分钟周期并填写 1–10 个股票代码，例如 000001.SZ")
        try:
            result["minute_rows"] = download(codes, first.isoformat(), last.isoformat(), req.minute, db_path)
        except ValueError as exc:
            raise HTTPException(400, detail=f"分钟数据下载失败：{exc}") from None
        except duckdb.Error:
            raise HTTPException(409, detail="分钟数据写入失败，请检查数据库占用和写权限") from None
    try:
        if req.daily:
            result["daily"] = data_provider.download_daily(
                db_path, start, end)
        if req.adj:
            result["adj_factor"] = data_provider.download_adj_factor(
                db_path, start, end)
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"数据下载失败: {exc}")
    return result


# ======================================================================
# 入口
# ======================================================================
# 云端自举状态(异步后台线程, 避免阻塞启动)
_bootstrap_state = {"running": False, "done": False, "error": None,
                    "daily_rows": 0, "adj_rows": 0, "message": ""}
_bootstrap_lock = threading.Lock()


BOOT_STATE = _bootstrap_state


def _bootstrap_data():
    """启动时若本地行情库不存在/为空，后台异步从依瓦云拉取基础数据建库。

    让轻量用户无需自带 ddb 文件即可体验。server 立即启动(health 可用)，
    数据在后台线程下载，前端可查 /api/data/bootstrap-status 看进度。
    """
    db = CONFIG["duckdb_path"]
    if os.path.exists(db):
        try:
            st = data_provider.data_status(db)
            if st.get("daily") and st["daily"].get("rows"):
                with _bootstrap_lock:
                    BOOT_STATE["done"] = True
                    BOOT_STATE["message"] = "本地数据已存在，无需自举"
                return  # 已有数据
        except Exception:
            pass
    # 尝试云端自举(异步)
    try:
        import iwa_data  # noqa: F401
    except Exception as exc:
        with _bootstrap_lock:
            BOOT_STATE["done"] = True
            BOOT_STATE["message"] = f"无法访问云端({exc})，请放入 stock_data.ddb"
        return
    from datetime import date, timedelta
    end = date.today().isoformat()
    start = (date.today() - timedelta(days=90)).isoformat()

    def _worker():
        with _bootstrap_lock:
            BOOT_STATE["running"] = True
            BOOT_STATE["message"] = f"正在从依瓦云下载 {start}~{end} 基础数据..."
        try:
            def _cb(m):
                with _bootstrap_lock:
                    BOOT_STATE["message"] = m
                print(f"  {m}")
            r = data_provider.download_all(db, start, end, on_progress=_cb, batch_days=10)
            with _bootstrap_lock:
                BOOT_STATE["running"] = False
                BOOT_STATE["done"] = True
                BOOT_STATE["daily_rows"] = r.get("daily", {}).get("rows_synced", 0)
                BOOT_STATE["adj_rows"] = r.get("adj_factor", {}).get("rows_synced", 0)
                BOOT_STATE["message"] = (f"自举完成: 日线 {BOOT_STATE['daily_rows']} 行, "
                                          f"复权 {BOOT_STATE['adj_rows']} 行")
        except Exception as exc:
            with _bootstrap_lock:
                BOOT_STATE["running"] = False
                BOOT_STATE["done"] = True
                BOOT_STATE["message"] = f"云端自举失败: {exc}"
            print(f"[云端自举] 失败: {exc}")
    threading.Thread(target=_worker, daemon=True).start()
    print(f"[云端自举] 后台启动, 数据将下载到 {db}")


@app.get("/api/data/bootstrap-status")
def bootstrap_status():
    """返回云端自举进度(前端展示)。"""
    with _bootstrap_lock:
        return dict(BOOT_STATE)


def main():
    parser = argparse.ArgumentParser(description="MiniPTrade 本地回测服务端")
    parser.add_argument("--port", type=int, default=8901)
    parser.add_argument("--host", default="127.0.0.1", choices=["127.0.0.1"])
    parser.add_argument("--strategies-dir", default=CONFIG["strategies_dir"])
    parser.add_argument("--data", default=CONFIG["duckdb_path"])
    parser.add_argument("--config", default=None, help="配置文件路径(JSON)")
    args = parser.parse_args()

    if args.config:
        try:
            with open(args.config, "r", encoding="utf-8") as _f:
                _cfg = json.load(_f)
            for k in ("strategies_dir", "duckdb_path", "benchmark"):
                if _cfg.get(k):
                    CONFIG[k] = str(_cfg[k])
        except Exception as _exc:
            print(f"[配置] 读取 {args.config} 失败: {_exc}")

    if getattr(sys, "frozen", False):
        from shutil import copyfile

        packaged_strategies = Path(SERVER_DIR) / "examples"
        history_path = settings.ROOT / "history"
        user_strategies = settings.ROOT / "strategies"
        user_strategies.mkdir(parents=True, exist_ok=True)
        for demo in packaged_strategies.glob("*.py"):
            destination = user_strategies / demo.name
            if not destination.exists():
                copyfile(demo, destination)
        CONFIG["history_dir"] = str(history_path)
        if args.strategies_dir == CONFIG["strategies_dir"] and not os.getenv("MINIPTRADE_STRATEGIES_DIR"):
            args.strategies_dir = str(user_strategies)

    CONFIG["strategies_dir"] = args.strategies_dir
    CONFIG["duckdb_path"] = args.data

    # 数据自举(异步后台, 不阻塞启动)
    _apply_data_settings(settings.read_settings())

    print(f"MiniPTrade Server 启动: http://{args.host}:{args.port}")
    print(f"  策略目录: {CONFIG['strategies_dir']}")
    print(f"  数据源:   {CONFIG['duckdb_path']}")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if stream is not None:
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    main()
