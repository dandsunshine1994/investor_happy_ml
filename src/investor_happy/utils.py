# src/trackOrder/utils.py
from __future__ import annotations

import logging
import json
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd


__all__ = ["init_logger", "log_and_print", "merge_scores"]


def init_logger(
    name: str = "investor_happy",
    level: Union[int, str] = "INFO",
    log_file: Optional[Union[str, Path]] = None,
    rotate: bool = True,
    max_bytes: int = 5 * 1024 * 1024,   # 5MB
    backup_count: int = 3,
    json_format: bool = False,
    propagate: bool = False,
    reinit: bool = False,
) -> logging.Logger:
    """
    初始化并返回 logger。
    - 避免重复 handler：默认如果 logger 已有 handler 则直接返回；传 reinit=True 强制重建。
    - 支持控制台 + 可选文件（滚动日志）。
    - 支持简易 JSON 日志（json_format=True）。
    """
    logger = logging.getLogger(name)
    logger.setLevel(level if isinstance(level, int) else getattr(logging, str(level).upper(), logging.INFO))
    logger.propagate = propagate

    if logger.handlers and not reinit:
        return logger

    # 清空旧 handler（当 reinit=True 或首次创建）
    for h in list(logger.handlers):
        logger.removeHandler(h)

    # ---- formatter ----
    if json_format:
        class JsonFormatter(logging.Formatter):
            def format(self, record: logging.LogRecord) -> str:
                payload = {
                    "level": record.levelname,
                    "time": self.formatTime(record, datefmt="%Y-%m-%d %H:%M:%S"),
                    "logger": record.name,
                    "msg": record.getMessage(),
                    "module": record.module,
                    "func": record.funcName,
                    "line": record.lineno,
                }
                return json.dumps(payload, ensure_ascii=False)
        formatter = JsonFormatter()
    else:
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

    # ---- console handler ----
    ch = logging.StreamHandler()
    ch.setLevel(logger.level)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # ---- file handler（可选）----
    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        if rotate:
            fh = RotatingFileHandler(log_path, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8")
        else:
            fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setLevel(logger.level)
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    return logger


def log_and_print(
    msg: str,
    level: str = "info",
    logger: Optional[logging.Logger] = None,
    also_print: bool = True,
) -> None:
    """
    同时写日志与可选 print。
    用法：
        logger = init_logger()
        log_and_print("训练开始", logger=logger)
    """
    if logger is None:
        logger = init_logger()

    lvl = str(level).lower()
    if   lvl == "debug": logger.debug(msg)
    elif lvl == "warning": logger.warning(msg)
    elif lvl == "error": logger.error(msg)
    elif lvl == "critical": logger.critical(msg)
    else: logger.info(msg)

    if also_print:
        print(msg)


def merge_scores(
    x: Union[int, float, np.ndarray, pd.Series, pd.DataFrame],
    *,
    strict: bool = True
):
    """
    将原始 1–10 分数映射为 {0,1,2}：
      1,2,3  -> 0
      4-8    -> 1
      9,10   -> 2
    - 支持标量 / ndarray / Series / DataFrame。
    - NaN 原样保留。
    - strict=True（默认）遇到越界值报错；False 时越界值返回 NaN。
    """
    def _map_scalar(v):
        if pd.isna(v):
            return np.nan
        iv = int(v)
        if   iv in (1, 2, 3): return 0
        elif iv in (4, 5, 6, 7, 8): return 1
        elif iv in (9, 10): return 2
        if strict:
            raise ValueError(f"无效分数: {v}（需在 1-10 范围内）")
        return np.nan

    if isinstance(x, pd.Series):
        return x.apply(_map_scalar)
    if isinstance(x, pd.DataFrame):
        # 尝试对同名列逐列映射；非数值/不需要映射的列保持不变
        out = x.copy()
        for col in out.columns:
            try:
                out[col] = out[col].apply(_map_scalar)
            except Exception:
                # 不是目标列就跳过
                pass
        return out
    if isinstance(x, np.ndarray):
        vfunc = np.vectorize(_map_scalar, otypes=[float])
        return vfunc(x)
    # 标量
    return _map_scalar(x)
