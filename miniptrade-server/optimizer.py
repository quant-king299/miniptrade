"""
MiniPTrade 参数优化器
======================
自研轻量参数优化器（无外部依赖，对齐 SimTradeDesk 的 ParameterSpace 模式）。

核心机制：
1. 参数空间定义在策略的 optimization/optimize_params.py（ParameterSpace 类 + custom_mapping）
2. 参数化策略生成：把策略源码 `context.<param> = <原值>` 替换成 trial 值
3. 搜索算法：网格搜索（全组合） + 随机搜索（大空间采样）
4. walk-forward 验证：优化期(optimization) 选参 + 留存期(holdout) 验证防过拟合
"""
from __future__ import annotations

import ast
import math
import importlib.util
import itertools
import json
import os
import random
import re
import sys
import time
import types
from pathlib import Path
from typing import Any, Optional


class ParameterSpace:
    """参数空间基类（对齐 SimTradeDesk）。

    子类用类属性定义候选值列表：
        class MyParameterSpace(ParameterSpace):
            ma_period = [3, 5, 7, 10, 15, 20, 30]
            max_position = [1, 2, 3]
    """
    pass


def load_parameter_space(strategy_path: str) -> Optional[dict]:
    """从策略的 optimization/optimize_params.py 加载参数空间。

    支持两种策略形态：
      - 目录（SimTradeDesk）：<dir>/backtest.py + <dir>/optimization/optimize_params.py
      - 文件（miniptrade）：<dir>/<name>.py + <dir>/<name>/optimization/optimize_params.py

    期望文件结构:
        class <Name>ParameterSpace(ParameterSpace):
            ma_period = [3, 5, 7, 10, 15, 20, 30]
            max_position = [1, 2, 3]

        custom_mapping = {
            "max_position": "context.max_position",
            "ma_period": "context.ma_period",
        }
    """
    strategy_path = os.path.abspath(strategy_path)
    strategy_dir = os.path.dirname(strategy_path)
    strategy_stem = Path(strategy_path).stem

    # 候选参数空间文件位置
    candidates = [
        os.path.join(strategy_dir, "optimization", "optimize_params.py"),
        os.path.join(strategy_dir, strategy_stem, "optimization", "optimize_params.py"),
    ]
    params_file = next((p for p in candidates if os.path.exists(p)), None)
    if not params_file:
        return None

    # 用 importlib 加载
    spec = importlib.util.spec_from_file_location("optimize_params", params_file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # 找 ParameterSpace 子类（类属性 = 候选值）
    space = {}
    for name, obj in vars(mod).items():
        if isinstance(obj, type) and name != "ParameterSpace" and name.endswith("ParameterSpace"):
            for k, v in vars(obj).items():
                if not k.startswith("_") and isinstance(v, list):
                    space[k] = v
            break

    mapping = getattr(mod, "custom_mapping", {})
    if not space:
        return None
    return {"space": space, "mapping": mapping}


def suggested_parameters(source):
    """Recognize common grid settings without executing the strategy."""
    scales = {"g.grid_size": (0.8, 1, 1.2), "g.shares_per_grid": (0.5, 1, 1.5)}
    suggestions = {}
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = ast.unparse(node.targets[0])
        if target not in scales or not isinstance(node.value, ast.Constant):
            continue
        value = node.value.value
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            continue
        candidates = [round(value * scale, 8) for scale in scales[target]]
        if target == "g.shares_per_grid":
            candidates = [max(100, round(item / 100) * 100) for item in candidates]
            candidates.append(value)
        suggestions[target] = sorted(set(candidates))
    return suggestions


def _parametrize_source(source: str, params: dict, mapping: dict, changes=None) -> str:
    """把策略源码中 context.<param> = <原值> 替换成 trial 值。

    mapping: {"ma_period": "context.ma_period", ...}
    """
    out = source
    for param, target in mapping.items():
        if param not in params:
            continue
        value = params[param]
        # 替换 context.xxx = <原值> 行
        # 匹配: context.ma_period = 5 或 context.ma_period=5
        pattern = re.compile(
            rf"(^[^\S\n]*{re.escape(target)}[^\S\n]*=[^\S\n]*)([^#\n]*?)([^\S\n]*)(?=#|$)",
            re.MULTILINE,
        )
        # 值转字面量
        val_lit = repr(value)
        matches = list(pattern.finditer(out))
        if len(matches) != 1:
            raise ValueError(f"参数 {param} 必须对应策略中唯一的赋值：{target}")
        match = matches[0]
        if changes is not None and match[2] != val_lit:
            changes.append({"name": param, "before": match[2], "after": val_lit})
        out = out[:match.start(2)] + val_lit + out[match.end(2):]
    return out


def _resolve_param_space(space: dict, n_trials: Optional[int]) -> list[dict]:
    """把参数空间展开成候选组合列表。

    - 全网格（组合数 ≤ 200）
    - 随机采样（组合数 > 200，采样 n_trials）
    """
    keys = list(space.keys())
    if not keys:
        return [{}]
    # 笛卡尔积
    combos = list(itertools.product(*(space[k] for k in keys)))
    if n_trials is None or len(combos) <= n_trials:
        return [dict(zip(keys, c)) for c in combos]
    # 随机采样
    random.shuffle(combos)
    return [dict(zip(keys, c)) for c in combos[:n_trials]]


def run_optimization(
    strategy_path: str,
    optimization_start: str,
    optimization_end: str,
    holdout_start: Optional[str],
    holdout_end: Optional[str],
    initial_capital: float = 100000,
    n_trials: Optional[int] = None,
    objective: str = "sharpe",
    duckdb_path: str = "D:/StockData/stock_data.ddb",
    progress_cb=None,
    parameters=None,
) -> dict:
    """运行参数优化。

    流程：
    1. 加载参数空间 + 参数化策略
    2. 遍历候选组合，每个组合在优化期跑回测，记录目标指标
    3. 选出最优参数，在留存期(holdout)验证
    4. 返回 best_params + trials + holdout 验证结果
    """
    from engine import BacktestEngine

    strategy_path = os.path.abspath(strategy_path)
    strategy_dir = os.path.dirname(strategy_path)
    with open(strategy_path, encoding="utf-8") as f:
        source = f.read()
    if parameters:
        if any(not re.fullmatch(r"(?:g|context)\.[A-Za-z_]\w*", target)
               or not values or any(type(value) not in (int, float) or not math.isfinite(value)
                                    for value in values)
               for target, values in parameters.items()):
            raise ValueError("候选参数必须是 g 或 context 的属性，候选值须为有限数字")
        if math.prod(map(len, parameters.values())) > 100:
            raise ValueError("候选参数组合超过 100 组，请减少候选值")
        space = parameters
        mapping = {target: target for target in space}
    else:
        ps = load_parameter_space(strategy_path)
        if not ps:
            raise ValueError("请在优化页填写候选参数，或先点击「推荐参数」")
        space, mapping = ps["space"], ps["mapping"]
    if set(space) - set(mapping):
        raise ValueError("每个待优化参数都需要在 custom_mapping 中指定策略赋值")
    combos = _resolve_param_space(space, n_trials)
    if not combos:
        raise ValueError("没有可评估的参数组合")

    # 临时策略目录
    tmp_dir = os.path.join(strategy_dir, ".optimize_tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    tmp_strategy = os.path.join(tmp_dir, "_opt_trial.py")

    trials = []
    best = None
    t0 = time.time()
    total = len(combos)

    for idx, params in enumerate(combos):
        # 生成参数化策略
        trial_source = _parametrize_source(source, params, mapping)
        with open(tmp_strategy, "w", encoding="utf-8") as f:
            f.write(trial_source)

        # 跑优化期回测
        try:
            engine = BacktestEngine(
                duckdb_path=duckdb_path,
                start_date=optimization_start,
                end_date=optimization_end,
                initial_capital=initial_capital,
            )
            engine.run(tmp_strategy)
            if engine.last_result is None:
                raise ValueError(engine.last_error or "回测未返回结果")
            res = engine.last_result
            metrics = res.get("metrics", {})
            score = _extract_score(metrics, objective)
            if score is None:
                raise ValueError("回测未返回所选优化目标的得分")
        except Exception as e:
            trials.append({"params": params, "score": None, "error": str(e)})
            continue

        trials.append({
            "params": params,
            "score": score,
            "metrics": metrics,
        })
        if best is None or score > best["score"]:
            best = {"params": dict(params), "score": score, "metrics": metrics}

        if progress_cb:
            progress_cb(idx + 1, total, best)

    # walk-forward: 留存期验证
    holdout_result = None
    if holdout_start and holdout_end and best:
        best_source = _parametrize_source(source, best["params"], mapping)
        with open(tmp_strategy, "w", encoding="utf-8") as f:
            f.write(best_source)
        try:
            engine = BacktestEngine(
                duckdb_path=duckdb_path,
                start_date=holdout_start,
                end_date=holdout_end,
                initial_capital=initial_capital,
            )
            engine.run(tmp_strategy)
            holdout_result = engine.last_result or {}
        except Exception as e:
            holdout_result = {"error": str(e)}

    # 清理临时文件
    try:
        if os.path.exists(tmp_strategy):
            os.remove(tmp_strategy)
    except Exception:
        pass

    if best is None:
        raise ValueError("所有参数组合均失败：" + trials[0]["error"])

    elapsed = round(time.time() - t0, 2)
    changes = []
    optimized_source = _parametrize_source(source, best["params"], mapping, changes)
    compile(optimized_source, strategy_path, "exec")
    return {
        "source": source,
        "optimized_source": optimized_source,
        "parameter_changes": changes,
        "strategy": Path(strategy_path).stem,
        "parameter_space": space,
        "objective": objective,
        "n_combos": total,
        "best_params": best["params"] if best else None,
        "best_score": best["score"] if best else None,
        "best_metrics": best["metrics"] if best else {},
        "trials": sorted(trials, key=lambda trial: (trial["score"] is not None, trial["score"]), reverse=True),
        "holdout": holdout_result,
        "elapsed_sec": elapsed,
    }


def _extract_score(metrics: dict, objective: str) -> Optional[float]:
    """从指标中提取优化目标得分。"""
    key_map = {
        "sharpe": "sharpe",
        "total_return": "total_return",
        "annual_return": "annual_return",
        "win_rate": "win_rate",
    }
    key = key_map.get(objective, "sharpe")
    v = metrics.get(key)
    if v is None:
        return None
    try:
        return float(v)
    except Exception:
        return None