# src/trackOrder/eval.py
from __future__ import annotations
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd

import time
import traceback

from sklearn.base import BaseEstimator, clone
from sklearn.base import clone as sk_clone
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score, f1_score, cohen_kappa_score,
    precision_recall_curve, auc, precision_recall_fscore_support
)
from investor_happy.utils import log_and_print

# --------- 小工具 ----------
def pct(x):
    if x is None: return None
    try:
        return round(float(x) * 100, 2)
    except Exception:
        return None

# --------- 极端类评测（只看 0/2） ----------
def _extreme_metrics(y_true, y_pred, ext_labels=(0,2)):
    prc, rec, f1s, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=list(ext_labels), zero_division=0
    )
    return {
        "labels": list(ext_labels),
        "precision": prc.tolist(),
        "recall": rec.tolist(),
        "f1": f1s.tolist(),
        "support": sup.tolist(),
        "ext_macro_f1": float(np.mean(f1s)),
        "ext_recall_macro": float(np.mean(rec)),
        "ext_precision_macro": float(np.mean(prc)),
    }

def evaluate_2class(y_pred, y_true, ext_labels=(0, 2)):
    y_pred = np.asarray(y_pred); y_true = np.asarray(y_true)
    mask_ext = np.isin(y_pred, ext_labels)
    coverage_rate = float(np.round(mask_ext.mean() * 100, 2))
    if mask_ext.sum() == 0:
        return {
            "coverage_rate%": 0.0, "labels": list(ext_labels),
            "precision%": [0.0, 0.0], "recall%": [0.0, 0.0], "f1%": [0.0, 0.0],
            "ext_macro_f1%": 0.0, "ext_recall_macro%": 0.0, "ext_precision_macro%": 0.0,
        }
    rep = _extreme_metrics(y_true[mask_ext], y_pred[mask_ext], ext_labels=ext_labels)
    return {
        "coverage_rate%": coverage_rate,
        "labels": rep["labels"],
        "precision%": [round(v*100,2) for v in rep["precision"]],
        "recall%":    [round(v*100,2) for v in rep["recall"]],
        "f1%":        [round(v*100,2) for v in rep["f1"]],
        "ext_macro_f1%": round(rep["ext_macro_f1"]*100, 2),
        "ext_recall_macro%": round(rep["ext_recall_macro"]*100, 2),
        "ext_precision_macro%": round(rep["ext_precision_macro"]*100, 2),
    }

# --------- 概率化适配器 ----------
def fit_with_proba(model: BaseEstimator, Xtr, ytr, method='sigmoid', random_state=42):
    # 尝试克隆；失败则直接用原实例（不再 clone）
    try:
        m = sk_clone(model)
    except Exception:
        m = model  # 软回退：用于非严格 sklearn 风格的估计器

    if hasattr(m, "predict_proba"):
        return m.fit(Xtr, ytr)
    
    if hasattr(m, "decision_function"):
        classes, cnt = np.unique(ytr, return_counts=True)
        if cnt.min() >= 5:
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
            cal = CalibratedClassifierCV(m, method=method, cv=cv)
            return cal.fit(Xtr, ytr)
        X_fit, X_cal, y_fit, y_cal = train_test_split(
            Xtr, ytr, test_size=0.2, stratify=ytr, random_state=random_state
        )
        base = m.fit(X_fit, y_fit)
        cal = CalibratedClassifierCV(base, method=method, cv='prefit')
        return cal.fit(X_cal, y_cal)
    
    raise ValueError(f"{type(m).__name__} 无 predict_proba/decision_function，无法概率化。")

# --------- 拒识策略 ----------
def reject_by_top1(proba, tau: float):
    pmax = proba.max(axis=1)
    yhat = proba.argmax(axis=1)
    keep = (pmax >= tau)
    yrej = np.full_like(yhat, fill_value=-1); yrej[keep] = yhat[keep]
    return yrej, keep

def reject_by_margin(proba, m: float):
    ps = np.sort(proba, axis=1)
    margin = ps[:, -1] - ps[:, -2]
    yhat = proba.argmax(axis=1)
    keep = (margin >= m)
    yrej = np.full_like(yhat, fill_value=-1); yrej[keep] = yhat[keep]
    return yrej, keep

def tau_for_coverage(proba, target_cov: float):
    pmax = proba.max(axis=1)
    return float(np.quantile(pmax, 1 - target_cov))

def metrics_on_mask(y_true, y_pred_rej, mask):
    if mask.sum() == 0:
        return {"coverage":0.0, "acc":np.nan, "macro_f1":np.nan, "qwk":np.nan}
    y_t = y_true[mask]; y_p = y_pred_rej[mask]
    from sklearn.metrics import cohen_kappa_score
    return {
        "coverage": float(mask.mean()),
        "acc": accuracy_score(y_t, y_p),
        "macro_f1": f1_score(y_t, y_p, average='macro', zero_division=0),
        "qwk": cohen_kappa_score(y_t, y_p, weights="quadratic"),
    }

def pr_metrics_for_class(y_true, proba_col, pos_class, p_min=0.9):
    y_bin = (y_true == pos_class).astype(int)
    precision, recall, _ = precision_recall_curve(y_bin, proba_col)
    pr_auc = auc(recall, precision)
    mask = precision >= p_min
    rec_at_p = float(recall[mask].max()) if mask.any() else np.nan
    return pr_auc, rec_at_p

# --------- 单模型基础评测 ----------
def base_eval_with_proba(model, Xtr, ytr, Xte, yte, name="model"):
    mdl = fit_with_proba(model, Xtr, ytr)
    proba = mdl.predict_proba(Xte)
    yhat  = proba.argmax(axis=1)

    acc = accuracy_score(yte, yhat)
    macro_f1 = f1_score(yte, yhat, average="macro", zero_division=0)
    qwk = cohen_kappa_score(yte, yhat, weights="quadratic")

    ext2 = evaluate_2class(yhat, yte, ext_labels=(0,2))
    pr0, rec0 = pr_metrics_for_class(yte, proba[:,0], pos_class=0, p_min=0.9)
    pr2, rec2 = pr_metrics_for_class(yte, proba[:,2], pos_class=2, p_min=0.9)

    return {
        "name": name, "proba": proba, "yhat": yhat,
        "base_acc": acc, "base_macro_f1": macro_f1, "base_qwk": qwk,
        "ext2": ext2, "prauc_c0": pr0, "rec90_c0": rec0, "prauc_c2": pr2, "rec90_c2": rec2,
    }

# --------- 在指定覆盖率/策略下的表现表 ----------
def eval_at_coverages(proba, y_true, coverages=(0.4,0.6,0.8), policy="top1"):
    rows = []
    for cov in coverages:
        if policy == "top1":
            tau = tau_for_coverage(proba, cov)
            yrej, keep = reject_by_top1(proba, tau)
            thr = tau
        elif policy == "margin":
            # 简单搜索 margin，找到覆盖率最接近的点
            grid = np.linspace(0.02, 0.5, 25)
            best = None
            for m in grid:
                yrej_tmp, keep_tmp = reject_by_margin(proba, m)
                cov_tmp = float(keep_tmp.mean())
                if best is None or abs(cov_tmp - cov) < abs(best[0] - cov):
                    best = (cov_tmp, m, yrej_tmp, keep_tmp)
            _, thr, yrej, keep = best
        else:
            raise ValueError("policy must be 'top1' or 'margin'.")
        mtr = metrics_on_mask(y_true, yrej, keep)
        rows.append({
            "coverage": round(cov*100,2),
            "policy": policy,
            "threshold": round(thr, 4),
            "acc%": pct(mtr["acc"]),
            "macro_f1%": pct(mtr["macro_f1"]),
            "qwk": None if np.isnan(mtr["qwk"]) else round(mtr["qwk"], 3),
        })
    return pd.DataFrame(rows)

# --------- RC 曲线与 AURC ----------
def rc_curve_and_aurc(proba, y_true, policy="top1"):
    covs, errs = [], []
    if policy == "top1":
        taus = np.linspace(0.5, 0.99, 50)
        for t in taus:
            yrej, keep = reject_by_top1(proba, t)
            cov = float(keep.mean())
            if cov == 0: continue
            acc = accuracy_score(y_true[keep], yrej[keep])
            covs.append(cov); errs.append(1-acc)
    else:
        margins = np.linspace(0.02, 0.8, 50)
        for m in margins:
            yrej, keep = reject_by_margin(proba, m)
            cov = float(keep.mean())
            if cov == 0: continue
            acc = accuracy_score(y_true[keep], yrej[keep])
            covs.append(cov); errs.append(1-acc)
    order = np.argsort(covs)
    covs = np.array(covs)[order]; errs = np.array(errs)[order]
    aurc = float(np.trapz(errs, covs))
    return pd.DataFrame({"coverage": covs, "risk": errs}), aurc

# --------- 总控：多模型基准 ----------
def run_reject_benchmark(
    models: dict, Xtr, ytr, Xte, yte,
    preprocessor=None,
    coverages=(0.4, 0.6, 0.8),
    policies=("top1", "margin"),
    random_state=42,
    logger=None,
):
    """
    评测流程（带日志）：
      - 如提供 preprocessor：先在 Xtr 上 fit，再 transform Xtr/Xte（防泄漏）
      - 对每个模型：确保概率化 → 基础三类指标 → 极端类能力（子集） → 覆盖率表 → RC/AURC
    返回：
      base_df, cov_df, aurc_df, ext2_reports
    """
    t0 = time.time()
    log_and_print(">>> Benchmark started", logger=logger)

    if preprocessor is not None:
        log_and_print("Fitting preprocessor on train ...", logger=logger)
        pre_fit = clone(preprocessor).fit(Xtr, ytr)
        Xtr_t = pre_fit.transform(Xtr)
        Xte_t = pre_fit.transform(Xte)
    else:
        Xtr_t, Xte_t = Xtr, Xte

    base_list, table_at_cov, rc_stats = [], [], []
    ext2_reports: Dict[str, dict] = {}

    # ← 新增：测试集上的预测缓存
    cache = {}

    for idx, (name, model) in enumerate(models.items(), start=1):
        t_model = time.time()
        log_and_print(f"[{idx}/{len(models)}] ==> Training & evaluating: {name}", logger=logger)
        try:
            base = base_eval_with_proba(model, Xtr_t, ytr, Xte_t, yte, name=name)
            ext2_reports[name] = base["ext2"]

            log_and_print(
                (f"[{name}] base_acc={base['base_acc']:.4f}, "
                 f"macro_f1={base['base_macro_f1']:.4f}, "
                 f"qwk={base['base_qwk']:.4f}, "
                 f"ext_cov%={base['ext2']['coverage_rate%']:.2f}, "
                 f"ext_macro_f1%(ext)={base['ext2']['ext_macro_f1%']:.2f}"),
                logger=logger
            )

            base_list.append({
                "model": name,
                "base_acc%": pct(base["base_acc"]),
                "base_macro_f1%": pct(base["base_macro_f1"]),
                "base_qwk": round(base["base_qwk"], 3),
                "prauc_c0%": pct(base["prauc_c0"]),
                "rec90_c0%": pct(base["rec90_c0"]),
                "prauc_c2%": pct(base["prauc_c2"]),
                "rec90_c2%": pct(base["rec90_c2"]),
                "ext_cov%": base["ext2"]["coverage_rate%"],
                "ext_macro_f1%(ext)": base["ext2"]["ext_macro_f1%"],
            })

            # 新增：把本次测试结果缓存下来，后面 dump_artifacts 直接用
            cache[name] = {
                "yhat": base["yhat"],
                "proba": base["proba"],   # (n_samples, n_classes)
            }

            proba = base["proba"]

            for pol in policies:
                df_cov = eval_at_coverages(proba, yte, coverages=coverages, policy=pol)
                df_cov.insert(0, "model", name)
                table_at_cov.append(df_cov)

                rc_df, aurc = rc_curve_and_aurc(proba, yte, policy=pol)
                rc_stats.append({"model": name, "policy": pol, "AURC": round(aurc, 5)})

            log_and_print(f"[{name}] done in {time.time()-t_model:.1f}s", logger=logger)

        except Exception as e:
            log_and_print(f"[{name}] ERROR: {e}", logger=logger)
            log_and_print(traceback.format_exc(), logger=logger)
            # 跳过该模型
            continue

    if len(base_list) == 0:
        raise RuntimeError("All models failed during benchmarking.")

    base_df = pd.DataFrame(base_list).sort_values("base_macro_f1%", ascending=False)
    cov_df  = pd.concat(table_at_cov, ignore_index=True)
    aurc_df = pd.DataFrame(rc_stats).sort_values("AURC")

    log_and_print(f"<<< Benchmark finished in {time.time()-t0:.1f}s", logger=logger)
    return base_df, cov_df, aurc_df, ext2_reports, cache
