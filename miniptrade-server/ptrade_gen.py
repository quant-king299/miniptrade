# -*- coding: utf-8 -*-
"""PTrade 策略生成与转换逻辑 —— MiniPTrade 模块。

提供：
  - PTrade system prompt（自然语言生成用）
  - generate_ptrade(): 自然语言 -> PTrade 策略代码（流式/非流式）
  - convert_joinquant_ptrade(): 聚宽源码 -> PTrade（模型 or 离线规则转换器）
  - 生成后自动落盘到 strategies_dir，供回测
"""
from __future__ import annotations
import ast
import os
import re
import time
from typing import Optional

from llm_client import DeepSeekClient, extract_code

# ----------------------------------------------------------------------
# PTrade 系统提示词（面向目标券商 PTrade 版本，区分回测/模拟/实盘）
# ----------------------------------------------------------------------
PTRADE_SYSTEM = """你是量化交易策略代码生成专家。目标平台：恒生 PTrade（以用户实际使用的平台接口为准）。

必须遵守 PTrade 策略模板（仅输出可直接粘贴到 PTrade 策略编辑器的完整 Python 代码，不要 Markdown 包裹）：

【回调结构】
- 必须定义模块级 initialize(context) 和 handle_data(context, data)。不要把回调封装在类内。
- 可选回调：before_trading_start(context, data)、after_trading_end(context, data)。
- 用 g.xxx 保存跨回调状态，如 g.security = '600519.SS'。

【★initialize 阶段铁律 — 真实 PTrade 硬性约束】
- initialize 阶段【禁止】调用任何行情/数据/查询 API，包括但不限于：get_history、get_index_stocks、get_current_data、get_price、get_fundamentals、get_instruments、get_stock_status、get_ipo_stocks、get_industry_stocks、get_Ashares、get_trading_dates 等。
  真实 PTrade 会报错 "不支持在[程序初始化]阶段运行xxx"。
- initialize 里只能做：初始化 g.xxx 状态变量、set_benchmark/set_slippage 等参数配置、用 run_daily/run_monthly 等注册调度回调。
- 所有需要行情/数据的初始化逻辑（如获取股票池 get_index_stocks、取历史行情）必须移到 before_trading_start(context, data) 回调里执行。
- 示例：
  def initialize(context):
      set_benchmark('000300.SS')
      g.security = '000001.SZ'
      run_daily(context, trade, time='09:35')
  def before_trading_start(context, data):
      g.stock_pool = get_index_stocks('000300.SS')   # 数据获取放这里
  def handle_data(context, data):
      pass

【定时调度】
- 调度 API（原生 PTrade 严格签名，第一参数必须传 context，否则真实 PTrade 会报 TypeError）:
  run_daily(context, func, time='HH:MM')
  run_weekly(context, func, weekday, time='HH:MM')      # weekday: 0=周一...6=周日
  run_monthly(context, func, day, time='HH:MM')         # day 必传: 1-31 或每月第N个交易日
  示例: run_monthly(context, rebalance, 1, time='09:35')
  ⚠ 禁止写成 run_monthly(rebalance, 1, time='09:35') — 真实 PTrade 会报 missing 'day' 错误
  在 initialize 中注册，回调签名 func(context, data)。

【历史行情】
- get_history(count, frequency='1d', field=['close','open','high','low','volume'], security_list=code)
  返回 DataFrame（日期索引，列=field）。取最后一行用 .iloc[-1]，不要用 [-1]（那是日期标签会 KeyError）。
- 单股票 security 直接传字符串；多股票传列表返回带 code 列的长表。
- 代码格式：沪市 .SH（如 600519.SH），深市 .SZ（如 000333.SZ）。避免用 .SS。

【持仓与账户】
- context.portfolio.cash（现金）、context.portfolio.portfolio_value（总资产）。
- get_position(code) 返回持仓对象（.amount 股数 / .cost_basis 成本）；get_positions() 返回全部持仓 dict。

【下单】
- order_value(code, 金额)：按金额全仓买入。
- order_target(code, 数量)：调整到目标股数（0=清仓）。
- order_shares(code, 股数)：按股数下单（负数卖出）。
- 注意：金额下单按收盘价估算股数，会四舍五入到 100 股整数手。

【基准】
- set_benchmark('000300.SS') 设置基准指数（沪深300）。⚠ 原生 PTrade 基准代码必须用 .SS 后缀(如 '000300.SS'/'000905.SS')，用 .SH 会报'无法获取数据，设置基准失败'。

【费用语义】
- 默认含佣金（万3，最低5元）、印花税（卖出千1）、过户费。策略里不要重复计算手续费。

【输出要求】
- 只输出完整可运行的 Python 代码，不要 Markdown 包裹，不要解释。
- 不要 import 任何第三方库（numpy/pandas 由平台注入）；不要定义类。
- 若需求涉及 PTrade 不支持的接口（如分钟级数据、融资融券），在代码开头用 # 注释说明"需人工核对"。

【★本地 MiniPTrade 引擎兼容约束 — 生成代码必须严格遵守，否则回测直接报错】
生成的目标是【本地 MiniPTrade 回测引擎】能直接跑通，不是真实 PTrade。该引擎已实现的 API 与签名如下，只准使用这些，禁止使用未列出的原生 PTrade API：

【已实现 API 与精确签名】
- get_history(count, frequency='1d', field=None, security_list=None, fq=None, include=False, fill='nan', is_dict=False)
  返回 DataFrame（日期索引）。取最后值必须用 .iloc[-1]，禁止用 ['close'][-1]（KeyError）。
  单只 security 传字符串；多只传列表。
- get_current_data(code=None, fields=None)  — 支持无参调用返回 {code: snapshot} 全市场快照 dict；单只可传 code。
  快照对象支持属性: .last(最新价) .last_price .paused(停牌) .name(股票名) .is_st(是否ST) .high_limit .low_limit .open .close .high .low .volume .amount
- get_price(code, dt=None)  — 取某日收盘价
- get_index_stocks(index_code, date=None)  — 指数成分股列表（如 '000300.SS'）
- get_Ashares(date=None)  — 返回全部A股代码列表
- get_stock_status(security_list, status_type='ST')  — 返回 {code: bool} 判断ST
- get_instruments(security_list=None)  — 股票基础信息(含 name/list_date/industry)
- get_industry_for_stocks(stock_list)  — {code: industry}
- get_fundamentals(...)  — 基本面数据
- get_previous_trading_date / get_next_trading_date / get_trading_dates

【下单】
- order(security, amount)  — 按股数(正买负卖)
- order_target(security, amount)  — 调整到目标股数(0=清仓)
- order_value(security, value)  — 按金额全仓买入(自动折算成100股整数手)
- order_target_value(security, value)
- order_shares / order_lots
- cancel_order / get_open_orders / get_orders / get_trades

【持仓与账户】
- context.portfolio.cash(现金) / context.portfolio.portfolio_value(总资产) / context.portfolio.positions(持仓dict) / context.portfolio.available_cash()
- context.portfolio.positions 是 dict: {code: Position}，Position 有 .amount(股数) .price .cost_basis .cost
- get_positions() / get_position(code)
- 遍历持仓: for code, pos in context.portfolio.positions.items(): pos.amount / pos.price
  ⚠ 禁止用 context.portfolio.positions[code].name 取股票名(本地 Position 无 name)，取名字用 get_instruments()。

【定时调度】(第一参数必须传 context，与原生 PTrade 一致)
- run_daily(context, func, time='HH:MM')
- run_weekly(context, func, weekday, time='HH:MM')   # weekday: 1=周一..5=周五
- run_monthly(context, func, day, time='HH:MM')      # day: 1-31 或 None=每月首个交易日
- run_interval(context, func, period_seconds)
回调签名统一 func(context, data)。

【基准/费用】
- set_benchmark('000300.SS')  — 指数必须用 .SS 后缀
- set_slippage / set_fixed_slippage / set_commission / set_stamp_duty / set_transfer_fee / set_limit_mode / set_price_limit

【代码后缀规则】
- 沪市用 .SS（如 600519.SS），深市用 .SZ（如 000001.SZ）。禁止用 .SH（本地引擎不识别会报错）。
- 指数一律 .SS（000300.SS / 000905.SS）。

【禁止使用(本地引擎不支持，会 NameError/AttributeError)】
- 禁止 get_current_data() 后访问不存在的属性（已支持 .name/.is_st/.paused/.high_limit/.low_limit）
- 禁止 import 任何第三方库
- 禁止定义类；回调必须是模块级 def

【保证能跑的最小模板】
def initialize(context):
    set_benchmark('000300.SS')
    g.security = '000001.SZ'   # 注意低价股(如平安000001.SZ)更易成交
    run_daily(context, trade, time='09:35')
def handle_data(context, data):
    pass
def trade(context, data):
    hist = get_history(20, '1d', ['close'], g.security)
    if len(hist) < 20: return
    close = hist['close']
    ma5 = close.iloc[-5:].mean()
    ma20 = close.mean()
    if ma5 > ma20:
        order_value(g.security, context.portfolio.cash)   # 全仓买入
    elif ma5 < ma20:
        order_target(g.security, 0)                       # 清仓
"""


def _ptrade_purpose_suffix(purpose: str) -> str:
    if purpose == "editing":
        return "\n请基于我提供的现有代码做针对性修改，保留原有逻辑与关键配置，只改动需要调整的部分。"
    return ""


def generate_ptrade(prompt: str, existing_code: str = "", purpose: str = "generation",
                    max_tokens: int = 4000, on_delta=None, llm: Optional[DeepSeekClient] = None,
                    auto_fix: bool = True) -> dict:
    """自然语言 -> PTrade 策略代码（带自动校验+自修复循环）。

    auto_fix=True 时: 生成后做静态校验(未定义函数引用/语法/非法import)，
    发现问题自动带错误信息让 AI 重生成，最多重试 2 次，确保一次产出可运行代码。

    on_delta: 可选, 流式回调 fn(text)。返回 {code, warnings, engine:'model'}。
    """
    llm = llm or DeepSeekClient()
    base_user = prompt.strip()
    if existing_code:
        base_user += f"\n\n以以下代码为修改基准：\n{existing_code}"
    base_user += _pt_purpose_for(purpose)

    def _call(user_text):
        messages = [{"role": "system", "content": PTRADE_SYSTEM},
                    {"role": "user", "content": user_text}]
        if on_delta:
            return llm.stream_chat(messages, on_delta, max_tokens=max_tokens)
        return llm.chat(messages, max_tokens=max_tokens)

    code = extract_code(_call(base_user))
    warnings = _check_code(code)
    if auto_fix:
        for attempt in range(2):
            errs = _static_validate(code)
            if not errs:
                break
            status = getattr(on_delta, "status", None)
            if status:
                status(f"静态检查发现问题，正在进行第 {attempt + 1} 次修正")
            # 把错误喂回 AI 重新生成
            fix_prompt = (base_user +
                "\n\n你上次生成的代码存在以下问题，请修复后重新输出完整可运行的代码：\n"
                + "\n".join("- " + e for e in errs) +
                "\n只输出修复后的完整代码，不要解释。")
            code = extract_code(_call(fix_prompt))
            warnings = _check_code(code)
    return {"code": code, "warnings": warnings, "engine": "model"}


def _pt_purpose_for(purpose: str) -> str:
    if purpose == "editing":
        return "\n\n请基于以上代码做针对性修改，保持原有逻辑与输出格式，只补充需要调整的部分。"
    return ""


def convert_joinquant_ptrade(source_code: str, engine: str = "model",
                             prompt: str = "", on_delta=None,
                             llm: Optional[DeepSeekClient] = None) -> dict:
    """聚宽源码 -> PTrade。

    engine='model': 用模型改写（默认）。
    engine='easyxt_rules': 用内嵌离线规则转换器（converters/jq_to_ptrade_unified_v3）。
    返回 {code, warnings, engine}。转换失败抛 ValueError。
    """
    if engine == "easyxt_rules":
        return _convert_via_easyxt(source_code)
    # 模型转换
    user = (
        "将以下聚宽(JoinQuant)策略转换为恒生 PTrade 策略。保留原策略行为。\n"
        "注意：聚宽 attribute_history -> PTrade get_history（count 是数量，返回 DataFrame 日期索引）；"
        "order/order_value -> PTrade order_value/order_target/order_shares；"
        "证券代码后缀 .XSHE->.SZ、.XSHG->.SH；context.portfolio 语义保留。\n"
        f"附加要求：{prompt or '保留原策略行为'}\n\n{source_code}"
    )
    llm = llm or DeepSeekClient()
    messages = [{"role": "system", "content": PTRADE_SYSTEM},
                {"role": "user", "content": user}]
    if on_delta:
        raw = llm.stream_chat(messages, on_delta, max_tokens=4000)
    else:
        raw = llm.chat(messages, max_tokens=4000)
    code = extract_code(raw)
    warnings = _check_code(code)
    return {"code": code, "warnings": warnings, "engine": "model"}


def _convert_via_easyxt(source_code: str) -> dict:
    """聚宽源码 -> PTrade（离线规则转换器, BACKTEST 模式）。

    转换器已内嵌于本项目 converters/，不依赖 EasyXT。
    """
    # 语法检查输入
    try:
        compile(source_code, "joinquant.py", "exec", dont_inherit=True)
    except SyntaxError as exc:
        raise ValueError(f"聚宽源码语法错误: {exc}") from exc
    try:
        from converters.jq_to_ptrade_unified_v3 import (
            JQToPtradeUnifiedConverter, StrategyType,
        )
    except ImportError as exc:
        raise ValueError(f"无法导入聚宽转换器: {exc}") from exc
    engine = JQToPtradeUnifiedConverter(verbose=False, convert_security_codes=True)
    result = engine.convert(source_code, strategy_type=StrategyType.BACKTEST)
    code = result if isinstance(result, str) else result.get("code", str(result))
    # 校验输出
    try:
        compile(code, "strategy.py", "exec", dont_inherit=True)
    except SyntaxError as exc:
        raise ValueError(f"转换输出语法错误: {exc}") from exc
    warnings = _check_code(code)
    return {"code": code, "warnings": warnings, "engine": "easyxt_rules"}


def _static_validate(code: str) -> list:
    """深度静态校验: 编译 + 检测未定义函数引用(如 run_daily 引用了未定义的回调)。
    返回错误列表(非空=需修复)。只做确定性检查, 不阻断。"""
    errs = []
    try:
        compile(code, "strategy.py", "exec", dont_inherit=True)
    except SyntaxError as exc:
        return [f"语法错误: {exc}"]
    try:
        tree = ast.parse(code)
    except Exception as exc:
        return [f"解析失败: {exc}"]
    # 收集模块级定义的函数名
    defined = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    # 收集 run_daily/run_weekly/run_monthly/run_interval 引用的回调名
    sched_fns = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in ("run_daily", "run_weekly", "run_monthly", "run_interval"):
                # 找 func 参数: 原生形式 run_xxx(context, func, ...) 中 func 是位置第2个(下标1)
                # 也可能是 kwargs func=xxx
                for kw in node.keywords:
                    if kw.arg == "func" and isinstance(kw.value, ast.Name):
                        sched_fns.add(kw.value.id)
                # 位置参数: 第0个可能是 context(非callable)或 func
                args = node.args
                for a in args:
                    if isinstance(a, ast.Name) and a.id not in ("context", "data"):
                        # context 首参跳过, 其余位置参数若是函数引用则记录
                        sched_fns.add(a.id)
    # 去掉 context/data 等平台注入名
    sched_fns -= {"context", "data"}
    for fn in sched_fns:
        if fn not in defined:
            errs.append(f"引用了未定义的函数 '{fn}' (run_daily/run_monthly 等注册的回调必须先在模块级定义)")
    # 检查 import 第三方库
    for node in ast.walk(tree):
        mods = []
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        if isinstance(node, ast.ImportFrom) and node.module:
            mods.append(node.module)
        if any(m.split(".")[0] in {"tushare", "jqdata", "qmt", "xtquant", "numpy", "pandas"} for m in mods):
            errs.append(f"禁止 import 第三方库: {mods}")
    # 检查 initialize 阶段是否调用了行情/数据 API (真实 PTrade 硬性约束)
    _DATA_APIS = {"get_history", "get_index_stocks", "get_current_data", "get_price",
                  "get_fundamentals", "get_instruments", "get_stock_status", "get_ipo_stocks",
                  "get_industry_stocks", "get_Ashares", "get_trading_dates", "get_trade_days",
                  "get_all_trades_days", "get_previous_trading_date", "get_next_trading_date",
                  "get_mtss_data", "get_lb_rb_data", "get_stock_blocks", "get_trend_data"}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "initialize":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
                    if sub.func.id in _DATA_APIS:
                        errs.append(f"initialize 阶段调用了 {sub.func.id}() — 真实 PTrade 报'不支持在[程序初始化]阶段运行xxx'。请把该调用移到 before_trading_start(context, data) 回调里")
    return errs


def _check_code(code: str) -> list:
    """对生成的 PTrade 代码做基础检查，返回警告列表（不阻断）。"""
    warnings = []
    try:
        compile(code, "strategy.py", "exec", dont_inherit=True)
    except SyntaxError as exc:
        return [f"输出未通过 Python 语法检查: {exc}"]
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return warnings
    funcs = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    if "initialize" not in funcs:
        warnings.append("缺少 initialize(context) 回调")
    if "handle_data" not in funcs:
        warnings.append("缺少 handle_data(context, data) 回调")
    # 检查代码后缀 (原生 PTrade 实测: 沪市/指数用 .SS, .SH 会报"无法获取数据"; 深市用 .SZ)
    if re.search(r"\.SH\b", code):
        warnings.append("检测到 .SH 后缀，原生 PTrade 无法识别(报'无法获取数据')，沪市应改为 .SS、深市改为 .SZ")
    # 检查 [-1] 位置索引风险
    if re.search(r"\[['\"][a-z_]+['\"]\]\s*\[-1\]", code):
        warnings.append("检测到 ['close'][-1] 位置索引，应为 .iloc[-1]（否则 KeyError）")
    # 检查非法 import
    for node in ast.walk(tree):
        mods = [a.name for a in node.names] if isinstance(node, ast.Import) else []
        if isinstance(node, ast.ImportFrom) and node.module:
            mods.append(node.module)
        if any(m.split(".")[0] in {"tushare", "jqdata", "qmt", "xtquant"} for m in mods):
            warnings.append("检测到第三方库 import（tushare/jqdata/qmt），本地引擎可能无法运行")
    return warnings


def save_strategy(code: str, name: str, strategies_dir: str) -> str:
    """把生成的策略代码保存为 .py 文件，返回文件路径。"""
    if not name.endswith(".py"):
        name += ".py"
    os.makedirs(strategies_dir, exist_ok=True)
    path = os.path.join(strategies_dir, name)
    with open(path, "w", encoding="utf-8") as f:
        f.write(code)
    return path

# ----------------------------------------------------------------------
# 通用 AI 对话：解释代码 / 修改建议 / 自由问答
# ----------------------------------------------------------------------
GENERAL_SYSTEM = """你是量化交易与编程助手，专精恒生 PTrade 策略。你可以解释代码、回答量化问题、给出修改建议。

回答要求：
- 解释代码时：分点说明每个回调/关键逻辑的作用，指出潜在风险（如位置索引 [-1]、.SS 后缀、未来函数）。
- 给出修改建议时：除了文字说明，若涉及代码改动，用 ```python 代码块给出修改后的代码片段。
- 语言用中文，简洁专业。
"""


def chat_ptrade(prompt: str, purpose: str = "explain", existing_code: str = "",
                max_tokens: int = 2000, on_delta=None,
                llm: Optional[DeepSeekClient] = None) -> dict:
    """通用 AI 对话：解释代码 / 修改建议 / 自由问答。

    purpose:
      - explain : 解释现有代码（existing_code 必填）
      - edit    : 修改现有代码，返回可应用的完整代码（供前端"应用修改"）
      - chat    : 通用问答（不涉及代码）
    返回 {text, code?, warnings, mode}。
    """
    llm = llm or DeepSeekClient()
    if purpose == "explain":
        user = (f"请解释下面这段 PTrade 策略代码的作用和关键逻辑，指出潜在风险：\n\n"
                f"{existing_code}\n\n我的问题（可选）：{prompt}")
        messages = [{"role": "system", "content": GENERAL_SYSTEM},
                    {"role": "user", "content": user}]
    elif purpose == "edit":
        user = (f"请基于下面这段 PTrade 策略代码，按照我的要求修改。只输出修改后的完整可运行代码，"
                f"不要解释，不要 Markdown 包裹。\n\n要求：{prompt}\n\n现有代码：\n{existing_code}")
        messages = [{"role": "system", "content": PTRADE_SYSTEM},
                    {"role": "user", "content": user}]
    else:  # chat
        user = (f"你是量化交易助手，请回答：{prompt}\n\n"
                f"如果涉及当前策略，这是我的代码：\n{existing_code}")
        messages = [{"role": "system", "content": GENERAL_SYSTEM},
                    {"role": "user", "content": user}]

    if on_delta:
        raw = llm.stream_chat(messages, on_delta, max_tokens=max_tokens)
    else:
        raw = llm.chat(messages, max_tokens=max_tokens)

    if purpose == "explain":
        return {"text": raw.strip(), "code": "", "mode": "explain", "warnings": []}
    if purpose == "edit":
        code = extract_code(raw)
        return {"code": code, "text": "", "mode": "edit", "warnings": _check_code(code)}
    return {"text": raw.strip(), "code": "", "mode": "chat", "warnings": []}
