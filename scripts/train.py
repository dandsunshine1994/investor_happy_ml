# scripts/train.py

from __future__ import annotations

"""
Train script for investor_happy

- Loads data via trackOrder.dataio (no leakage)
- Builds ColumnSpec and preprocessor from trackOrder.basemodels
- Creates baseline models + ExtremeSelectiveStackingGap ("ext3")
- Runs run_reject_benchmark and saves outputs to ./outputs

Run:
    python -m scripts.train \
        --data data/raw/x_all_250811.xlsx \
        --include-heavy \
        --objective ext_precision_macro

Notes:
- Do NOT pass preprocessor into run_reject_benchmark; baselines are wrapped
  with Pipeline(pre, model), while ext3 internally receives the same preprocessor
  via stack_params={"scaler": pre}.
"""

import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
import traceback

from sklearn.base import clone
from sklearn.pipeline import Pipeline as SkPipe
from sklearn.linear_model import LogisticRegression

from investor_happy.utils import init_logger, log_and_print
from investor_happy.dataio import (
    DatasetConfig,
    quick_load_and_prepare,
    detect_num_cat_cols,
    train_test_split_xy,
)
from investor_happy.basemodels import ColumnSpec, make_preprocessor, make_base_models
from investor_happy.stacking import ExtremeSelectiveStackingGap
from investor_happy.eval import run_reject_benchmark



def _lgb_compatible_df(df: pd.DataFrame) -> pd.DataFrame:
    """将 object/日期列转换为 LightGBM 可接受的 dtype：
       - 能转成日期的 → datetime64[ns] → int64（天）
       - 其他 object → category（让 LGBM 原生类别特征）
    """
    df2 = df.copy()
    for col in df2.columns:
        s = df2[col]
        if pd.api.types.is_object_dtype(s):
            # 先尝试当日期解析
            dt = pd.to_datetime(s, errors="coerce", utc=False)
            if dt.notna().mean() > 0.8:  # 大部分能解析成日期
                # 用“天”为单位（也可用秒：dt.view('int64')//1_000_000_000）
                df2[col] = (dt.view("int64") // 86_400_000_000)  # 转成 int64
            else:
                df2[col] = s.astype("category")
        elif pd.api.types.is_datetime64_any_dtype(s):
            df2[col] = (s.view("int64") // 86_400_000_000)
        # 其他（数值/布尔）保持不动
    return df2

# ----------------------------- CLI -----------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Investor Happy – training & benchmarking")
    p.add_argument("--data", type=str, default="data/raw/x_all_250811.xlsx",
                   help="Path to raw Excel/CSV data file.")
    p.add_argument("--test-size", type=float, default=0.30, help="Test split ratio.")
    p.add_argument("--seed", type=int, default=42, help="Random seed.")
    p.add_argument("--include-heavy", action="store_true", help="Include heavy models (XGB/Cat/MLP/TabPFN).")
    p.add_argument("--use-calibrated", action="store_true", help="Add calibrated variants for some models.")
    p.add_argument("--objective", type=str, default="ext_precision_macro",
                   choices=["ext_macro_f1", "ext_precision_macro", "ext_recall_macro"],
                   help="Tuning objective for ext3's thresholds.")
    p.add_argument("--outputs", type=str, default="outputs", help="Output directory.")
    return p.parse_args()


# ------------------------ Column grouping ----------------------

def build_column_spec(num_cols: list[str]) -> ColumnSpec:
    """Define your column groups here. Adjust per your dataset.
    Any numeric columns not listed in abs/rate/bounded/zero go to min_fill.
    """
    # === Your curated groups (from your original notebook) ===
    abs_macro = [
        "人均地区生产总值",
        "年末总人口",
        "职工平均工资",
    ]
    rate_macro = [
        "gdp_per_pct",
        "人口自然增长率(‰)",
        "职工平均工资pct",
    ]
    bounded_rate = [
        "0收益天数占比","gain_pct","loss_pct",
        "where10","where60","where120",
    ]
    zero_cols = [
        "aip_times", "buy_times", "contrabuy_times", "contrasell_times",
        "hold_shr", "mom_buy", "mom_sell", "mombuy_times", "momsell_times",
        "open_length", "sell_times", "分红次数", "分红率", "分红率2",
        "突破前高的次数", "连续正收益天数", "连续负收益天数",
        "high10", "high60", "high120", "low10", "low60", "low120",
    ]

    # min_fill = remaining numeric cols not in other groups
    listed = set(abs_macro) | set(rate_macro) | set(bounded_rate) | set(zero_cols)
    min_fill = sorted([c for c in num_cols if c not in listed])

    spec = ColumnSpec(
        abs_macro=abs_macro,
        rate_macro=rate_macro,
        bounded_rate=bounded_rate,
        zero_fill=zero_cols,
        min_fill=min_fill,
        ordered_cat={"风险等级": ["R1", "R2", "R3", "R4"]},
        onehot_cat=["sex_cmp"],
    )
    return spec



def dump_artifacts(
        models, Xtr, ytr, Xte, top_models, art, logger, 
        eval_cache=None, save_models=False):
    
    log_and_print(f"[DEBUG] in dump_artifacts1: models keys = {list(models.keys())}", logger=logger)
    
    import time, joblib, json

    (art / "probas").mkdir(parents=True, exist_ok=True)
    (art / "models").mkdir(parents=True, exist_ok=True)
    (art / "metrics").mkdir(parents=True, exist_ok=True)

    for name in top_models:
        t0 = time.time()
        payload = {}

        # 1) 优先复用评测缓存（快）
        if eval_cache is not None and name in eval_cache:
            y_pred = eval_cache[name]["yhat"]
            proba  = eval_cache[name]["proba"]
            payload["y_pred"] = np.asarray(y_pred)
            if proba is not None:
                payload["proba"] = np.asarray(proba)
            model_used = models.get(name, None)  # 仅用于可能的导出
            used_cache = True
        else:
            # 2) 才考虑重新拟合（慢）
            m = models[name]
            m.fit(Xtr, ytr)
            y_pred = m.predict(Xte)
            payload["y_pred"] = np.asarray(y_pred)
            if hasattr(m, "predict_proba"):
                try:
                    proba = m.predict_proba(Xte)
                    payload["proba"] = np.asarray(proba)
                except Exception:
                    pass
            model_used = m
            used_cache = False

        # 3) 存预测
        np.savez_compressed(art / "probas" / f"{name}.npz", **payload)

        # 4) 可选：落盘模型（很慢很大，默认关）
        if save_models and model_used is not None:
            try:
                joblib.dump(model_used, art / "models" / f"{name}.joblib", compress=3)
            except Exception:
                pass

        # 5) 简单进度日志
        dt = time.time() - t0
        log_and_print(f"[dump] {name} "
                      f"({'cache' if used_cache else 'refit'}) "
                      f"saved in {dt:.2f}s", logger=logger)

    log_and_print(f"[DEBUG] in dump_artifacts2: models keys = {list(models.keys())}", logger=logger)
    
    # 6) 额外单独处理 LightGBM —— 即便它不在 topK，也会执行
    for name, m in models.items():    
        if "lgb" not in name.lower():
            continue

        try:
            log_and_print(f"[DEBUG][FI] try export LGB FI for '{name}' (type={type(m).__name__})", logger=logger)

            # 拿到分类器本体；若是 Pipeline 就取 named_steps['clf']
            if hasattr(m, "named_steps"):
                clf = m.named_steps.get("clf")
            else:
                clf = m

            # 若尚未拟合，这里快速拟合一次（只用于导出 FI）
            fitted = hasattr(clf, "booster_")
            if not fitted:
                Xfit = _lgb_compatible_df(Xtr) if isinstance(Xtr, pd.DataFrame) else Xtr
                clf = clone(clf)
                clf.fit(Xfit, ytr)
                used_feats = Xfit.columns if isinstance(Xfit, pd.DataFrame) else [f"f{i}" for i in range(clf.n_features_)]
            else:
                # 已拟合：尽量拿到当时用的特征名（没有就给占位名）
                used_feats = (Xtr.columns if isinstance(Xtr, pd.DataFrame)
                            else [f"f{i}" for i in range(getattr(clf, "n_features_", len(getattr(clf, "feature_importances_", []))))])

            fi = clf.feature_importances_
            imp_df = (pd.DataFrame({"feature": used_feats, "importance": fi})
                        .sort_values("importance", ascending=False))

            out_csv = art / "metrics" / f"feature_importance_{name}.csv"
            imp_df.head(50).to_csv(out_csv, index=False, encoding="utf-8-sig")
            how = "reused" if fitted else "refit"
            log_and_print(f"[INFO] 导出 LGBM 特征重要性（{name}，{how}）→ {out_csv.name}", logger=logger)

        except Exception as e:
            tb = traceback.format_exc(limit=2)
            log_and_print(f"[WARN] LGBM 特征重要性导出失败（{name}）：{e}\n{tb}", logger=logger)


    # 7) ext3 元信息
    if "ext3" in models:
        ext3 = models["ext3"]
        meta = {
            "t0": getattr(ext3, "t0", None),
            "t2": getattr(ext3, "t2", None),
            "gap": getattr(ext3, "gap", None),
            "margin": getattr(ext3, "margin", None),
            "objective": getattr(ext3, "objective", None),
            "pred_frac_bounds": getattr(ext3, "pred_frac_bounds", None),
        }
        
        if getattr(ext3, "best_report_", None) is not None:
            meta["best_report"] = ext3.best_report_

        with open(art / "metrics" / "ext3_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)




# ------------------------- Main pipeline -----------------------

def main():
    args = parse_args()
    out_dir = Path(args.outputs)
    out_dir.mkdir(parents=True, exist_ok=True)

    logger = init_logger(log_file=out_dir / "train.log")

    # ---------- 1) Load & basic cleanup ----------
    cfg = DatasetConfig(
        id_col="客户号",
        label_col="score",
        drop_cols=[
            "产品代码", "仓位占比_时间顺序", "仓位时间顺序", "年度标识", "收益时间顺序", "产品类型",
        ],
        coerce_numeric_cols=["hold_return", "all_return"],
        categorical_fix_map={
            "sex_cmp": {"U": "M"},
            "风险等级": {"R1": "R2"},
        },
        ordered_cats_map={"风险等级": ["R1", "R2", "R3", "R4"]},
    )

    data_path = Path(args.data)
    log_and_print(f"Loading data from {data_path} ...", logger=logger)
    X, y = quick_load_and_prepare(data_path, cfg)

    # Column sanity
    num_cols, cat_cols = detect_num_cat_cols(X)
    log_and_print(f"#rows={len(X)}, #num={len(num_cols)}, #cat={len(cat_cols)}", logger=logger)

    # ---------- 2) Spec, preprocessor & models ----------
    spec = build_column_spec(num_cols)
    pre = make_preprocessor(spec, with_macro_pca=True, macro_pca_var=0.95, random_state=args.seed)

    base_models = make_base_models(
        random_state=args.seed,
        use_calibrated=args.use_calibrated,
        include_heavy=args.include_heavy,
        # tabpfn_path=None,  # set path if you want TabPFN
    )

    # base_models = make_base_models(
    #     random_state=args.seed,
    #     use_calibrated=args.use_calibrated,
    #     include_heavy=args.include_heavy,
    #     tabpfn_path=r"/home/shenl/models/tabpfn-v2-classifier-finetuned-zk73skhh.ckpt",  
    #     tabpfn_device="cuda"
    # )


    # Meta-model for stacking (multinomial LR by default; can be replaced)
    meta_model = LogisticRegression(max_iter=300, multi_class="multinomial")
    
    # ext3 只用筛过的子集（按 make_base_models 返回的 key 来选）
    chosen = ["logistic", "et", "lgb", "mlp", "gnb", "rf", "cat"]  # 不要重复写 et 两次
    base_for_ext3 = {k: base_models[k] for k in chosen if k in base_models}


    # ---------- 3) Split ----------
    Xtr, Xte, ytr, yte = train_test_split_xy(X, y, test_size=args.test_size, random_state=args.seed)


    # ---------- 4) ExtremeSelectiveStackingGap (ext3) ----------
    stack_params = dict(
        n_folds=5,
        task_type="classification",
        scaler=pre,                 # the SAME preprocessor; will be fit within CV folds
        resampler=None,
        proba_strategy="auto",
        calibrate_method="sigmoid",
        calibrate_cv=3,
        pass_through=False,
        pass_through_pca=None,
        scale_meta=False,
        random_state=args.seed,
    )

    ext3 = ExtremeSelectiveStackingGap(
        base_models=base_for_ext3,         # or choose a subset
        meta_model=meta_model,
        stack_params=stack_params,
        low_label=0, high_label=2, abstain_label=1,
        tune_mode="cv",
        objective=args.objective,        # "ext_precision_macro" (default) | others
        t0=0.60, t2=0.70,
        t_grid_low=np.linspace(0.40, 0.85, 21),
        t_grid_high=np.linspace(0.70, 0.95, 26),
        min_precision_0=0.78,
        min_precision_2=0.83,
        min_recall_0=0.35,
        min_recall_2=0.35,
        pred_frac_bounds=(0.10, 0.80),
        gap=0.02,
        margin=0.05,
        n_splits=5,
        random_state=args.seed,
    )

    # ---------- 5) Baselines (wrap with preprocessor) ----------
    
    models_with_pre = {
        name: SkPipe([("pre", pre), ("clf", mdl)]) for name, mdl in base_models.items()}

    models_with_pre["ext3"] = ext3

    # ---------- 6) Benchmark (NO external preprocessor here!) ----------
    log_and_print("Running benchmark ...", logger=logger)
    base_df, cov_df, aurc_df, ext_reports, eval_cache = run_reject_benchmark(
        models=models_with_pre,
        Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte,
        preprocessor=None,                        # IMPORTANT: avoid double-transform
        coverages=(0.4, 0.6, 0.8),
        policies=("top1", "margin"),
        random_state=args.seed,
        logger=logger
    )

    # ---------- 7) Save results ----------
    base_csv = out_dir / "base_models_base.csv"
    cov_csv = out_dir / "base_models_cov.csv"
    aurc_csv = out_dir / "base_models_aurc.csv"
    ext_json = out_dir / "base_models_ext_reports.json"

    base_df.to_csv(base_csv, index=False)
    cov_df.to_csv(cov_csv, index=False)
    aurc_df.to_csv(aurc_csv, index=False)

    with open(ext_json, "w", encoding="utf-8") as f:
        json.dump(ext_reports, f, ensure_ascii=False, indent=2)

    log_and_print(f"Saved: {base_csv}", logger=logger)
    log_and_print(f"Saved: {cov_csv}", logger=logger)
    log_and_print(f"Saved: {aurc_csv}", logger=logger)
    log_and_print(f"Saved: {ext_json}", logger=logger)

    # Show top-5 models by macro-F1
    try:
        top5 = base_df.sort_values("base_macro_f1%", ascending=False).head(5)
        log_and_print("\nTop-5 models by base_macro_f1%:\n" + str(top5), logger=logger)
    except Exception:
        pass

    log_and_print(f"[DEBUG] after top5: models keys = {list(models_with_pre.keys())}", logger=logger)


    # --- 8) 固化 artifacts，供 Streamlit 读取 ---
    art = Path("outputs")
    top_models = list(base_df.sort_values("base_macro_f1%", ascending=False)["model"].head(5))
    
    dump_artifacts(
        models=models_with_pre,
        Xtr=Xtr, ytr=ytr, Xte=Xte,
        top_models=top_models,
        art=art,
        logger=logger,
        eval_cache=eval_cache,     # ★ 用缓存，秒级完成
        save_models=False         # ★ 关掉大模型导出
        )



if __name__ == "__main__":
    main()
