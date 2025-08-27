# src/trackOrder/dataio.py
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from investor_happy.utils import merge_scores


@dataclass
class DatasetConfig:
    id_col: str                   # 例："客户号"
    label_col: str                # 例："score"
    drop_cols: List[str]          # 训练前删除的列
    coerce_numeric_cols: List[str]  # 需要强转为数值的列（无穷/非法→NaN）
    categorical_fix_map: Dict[str, Dict[str, str]]  # 类别替换（例：{"sex_cmp":{"U":"M"}}）
    ordered_cats_map: Dict[str, List[str]]          # 有序类别全集（例：{"风险等级":["R1","R2","R3","R4"]}}


def read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() in [".xlsx", ".xls"]:
        # 需要 openpyxl：已在 pyproject 里可加依赖 openpyxl
        return pd.read_excel(path)
    return pd.read_csv(path)


def coerce_numeric(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    if not cols:
        return df
    out = df.copy()
    out[cols] = out[cols].apply(pd.to_numeric, errors="coerce")
    return out


def filter_finite_rows(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    if not cols:
        return df
    mask = np.isfinite(df[cols].to_numpy(dtype=float)).all(axis=1)
    return df.loc[mask].copy()


def apply_category_fixes(df: pd.DataFrame, mapping: Dict[str, Dict[str, str]]) -> pd.DataFrame:
    """按列做值替换；不存在的列自动跳过。"""
    out = df.copy()
    for col, repl in (mapping or {}).items():
        if col in out.columns:
            out[col] = out[col].replace(repl)
    return out


def enforce_ordered_categories(df: pd.DataFrame, ordered_map: Dict[str, List[str]]) -> pd.DataFrame:
    """把有序类别列 cast 成 Pandas Categorical（后续编码更稳）"""
    out = df.copy()
    for col, cats in (ordered_map or {}).items():
        if col in out.columns:
            out[col] = pd.Categorical(out[col], categories=cats, ordered=True)
    return out


def split_features_labels(
    df: pd.DataFrame,
    id_col: str,
    label_col: str,
    drop_cols: List[str],
    label_transform=merge_scores,   # 可替换
) -> Tuple[pd.DataFrame, pd.Series]:
    """返回 X(以 id_col 为 index) 和 y(同 index)"""
    cols_to_drop = list(set(drop_cols + [label_col]))
    X = df.drop(columns=cols_to_drop, errors="ignore").set_index(id_col, inplace=False)
    y_raw = df[[id_col, label_col]].set_index(id_col, inplace=False)[label_col]
    y = y_raw.apply(label_transform)
    return X, y


def detect_num_cat_cols(X: pd.DataFrame) -> Tuple[List[str], List[str]]:
    num_mask = X.dtypes.apply(pd.api.types.is_numeric_dtype)
    num_cols = X.columns[num_mask].tolist()
    cat_cols = X.columns[~num_mask].tolist()
    return num_cols, cat_cols


def train_test_split_xy(
    X: pd.DataFrame, y: pd.Series, test_size: float = 0.3, random_state: int = 42
):
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )


def quick_load_and_prepare(path: str | Path, cfg: DatasetConfig):
    """一站式：读取→数值化→去非有限行→类别修正→有序化→拆分 X/y。"""
    df = read_table(path)
    df = coerce_numeric(df, cfg.coerce_numeric_cols)
    df = filter_finite_rows(df, cfg.coerce_numeric_cols)
    df = apply_category_fixes(df, cfg.categorical_fix_map)
    df = enforce_ordered_categories(df, cfg.ordered_cats_map)
    X, y = split_features_labels(df, cfg.id_col, cfg.label_col, cfg.drop_cols)
    return X, y
