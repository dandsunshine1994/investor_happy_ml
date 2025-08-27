"""
迁入 04_ovo_v2.py 的核心类：
- StackingEnsemble
- ExtremeSelectiveStackingGap
后续把脚本行为改成函数/类方法，避免 import 副作用。
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from sklearn.base import clone, BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold

import warnings
warnings.simplefilter(action='ignore')


# ---------- 小工具 ----------
def _ensure_dataframe(X, columns=None):
    if isinstance(X, pd.DataFrame):
        return X
    return pd.DataFrame(X, columns=columns)

def _probify_estimator(est, method="sigmoid", cv=3):
    """若估计器不支持 predict_proba，则用 CalibratedClassifierCV 包一层。"""
    if hasattr(est, "predict_proba"):
        return est
    if hasattr(est, "decision_function"):
        return CalibratedClassifierCV(est, method=method, cv=cv)
    # 实在不行，退化为硬预测并 one-hot（不建议，但保证流程不断）
    return est  # 先返回；构造 meta 时再特殊处理

def _ensure_dataframe(X, columns=None):
    if isinstance(X, pd.DataFrame):
        return X
    return pd.DataFrame(X, columns=columns)

def _extreme_metrics(y_true, y_pred, ext_labels=(0, 2)):
    from sklearn.metrics import precision_recall_fscore_support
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


def _adapt_estimator_for_n_classes(est, n_classes: int):
    """根据类别数，调整部分树模型的 objective / loss_function 等参数。
    - 对 baseline（三分类）不影响；仅在 ext3/二分类探测器里 n_classes==2 时生效。
    """
    try:
        from lightgbm import LGBMClassifier
    except Exception:
        LGBMClassifier = ()
    try:
        from xgboost import XGBClassifier
    except Exception:
        XGBClassifier = ()
    try:
        from catboost import CatBoostClassifier
    except Exception:
        CatBoostClassifier = ()

    # LightGBM
    if isinstance(est, LGBMClassifier):
        params = est.get_params()
        if n_classes == 2:
            params.pop("num_class", None)
            params["objective"] = "binary"
            # 保留之前的 verbosity
        return LGBMClassifier(**params)
    
    # XGB
    elif isinstance(est, XGBClassifier):
        params = est.get_params()
        if n_classes == 2:
            params.pop("num_class", None)
            params["objective"] = "binary:logistic"
        return XGBClassifier(**params)
    
    # CatBoost
    elif isinstance(est, CatBoostClassifier):
        if n_classes == 2:
            est.set_params(loss_function="Logloss", verbose=0)
        else:
            est.set_params(loss_function="MultiClass", verbose=0)
        return est
    
    # 其他估计器不动
    return est


class StackingEnsemble(BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        base_models: dict,
        meta_model=None,
        n_folds: int = 5,
        task_type: str = "classification",
        scaler=None,                    # 可以是 ColumnTransformer / Pipeline
        resampler=None,                 # 如 SMOTE()；可为 None
        proba_strategy: str = "auto",   # 保留占位
        calibrate_method: str = "sigmoid",
        calibrate_cv: int = 3,
        pass_through: bool = False,     # 是否把预处理后的特征拼到 meta
        pass_through_pca: int | None = None,  # 若给 int，表示 PCA 维数；给 float(0<1)，表示保留方差比
        scale_meta: bool = False,       # 如果需要对元特征再做缩放，可以在外部管道做，这里只保留参数位
        random_state: int = 42,
    ):
        self.base_models = base_models
        self.meta_model = meta_model
        self.n_folds = n_folds
        self.task_type = task_type
        self.scaler = scaler
        self.resampler = resampler
        self.proba_strategy = proba_strategy
        self.calibrate_method = calibrate_method
        self.calibrate_cv = calibrate_cv
        self.pass_through = pass_through
        self.pass_through_pca = pass_through_pca
        self.scale_meta = scale_meta
        self.random_state = random_state

        # 拟合后属性
        self.base_full_ = {}       # 各基模型在全量训练上的最终模型（用于 _build_meta_test）
        self.meta_model_ = None
        self.scaler_ = None
        self.pca_ = None
        self.classes_ = None
        self._feature_names_in_ = None

    # 统一的推理期预处理（防止双重 transform）
    def _preprocess(self, X):
        X_df = _ensure_dataframe(X, columns=self._feature_names_in_)
        if self.scaler_ is None:
            return X_df
        X_tr = self.scaler_.transform(X_df)
        return _ensure_dataframe(X_tr)

    # ---------- 训练 ----------
    def fit(self, X, y):
        if self.task_type != "classification":
            raise ValueError("StackingEnsemble 目前仅实现了 classification。")

        # 记住列名，保证 ColumnTransformer 能按字符串选列
        self._feature_names_in_ = getattr(X, "columns", None)
        X_df = _ensure_dataframe(X, columns=self._feature_names_in_)
        y = np.asarray(y)
        self.classes_ = np.unique(y)

        # 全量拟合 scaler_（推理期使用）；折内我们会各自 clone 以防泄漏
        if self.scaler is not None:
            self.scaler_ = clone(self.scaler).fit(X_df, y)
        else:
            self.scaler_ = None

        # ===== 1) K 折 OOF：为每个基模型构建元特征 =====
        kf = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state)
        oof_parts = {name: np.zeros((len(X_df), len(self.classes_))) for name in self.base_models.keys()}

        for tr_idx, va_idx in kf.split(X_df, y):
            Xtr = X_df.iloc[tr_idx]; ytr = y[tr_idx]
            Xva = X_df.iloc[va_idx]

            # 折内 scaler（clone & fit on train fold）
            if self.scaler is not None:
                fold_scaler = clone(self.scaler).fit(Xtr, ytr)
                Xtr_t = _ensure_dataframe(fold_scaler.transform(Xtr))
                Xva_t = _ensure_dataframe(fold_scaler.transform(Xva))
            else:
                Xtr_t, Xva_t = Xtr, Xva

            # 折内可选重采样（例如 SMOTE）
            if self.resampler is not None:
                Xtr_t, ytr = self.resampler.fit_resample(Xtr_t, ytr)

            # 每个基模型在该折上训练，并在验证折上产生 OOF 概率
            for name, est in self.base_models.items():
                if est is None:
                    raise TypeError(f"Base model '{name}' is None; please remove or replace it.")

                # clone + 适配 + 概率化
                est_fold = clone(est)
                # 新增：按当前折的 ytr 类别数适配目标函数
                est_fold = _adapt_estimator_for_n_classes(est_fold, n_classes=len(np.unique(ytr)))
                # 再做概率化包装
                est_fold = _probify_estimator(est_fold, method=self.calibrate_method, cv=self.calibrate_cv)
                
                # 防呆：永远不是 None，且必须有 fit
                if est_fold is None or not hasattr(est_fold, "fit"):
                    raise TypeError(f"Base model '{name}' became non-fit-able after adaptation/calibration: {repr(est_fold)}")


                est_fold.fit(Xtr_t, ytr)

                if hasattr(est_fold, "predict_proba"):
                    proba_va = est_fold.predict_proba(Xva_t)
                    # 若类别顺序不一致，重排到 self.classes_ 顺序
                    if hasattr(est_fold, "classes_"):
                        map_idx = [int(np.where(est_fold.classes_ == c)[0][0]) for c in self.classes_]
                        proba_va = proba_va[:, map_idx]
                else:
                    # 极端兜底：硬预测再 one-hot
                    yhat_va = est_fold.predict(Xva_t)
                    proba_va = np.zeros((len(Xva_t), len(self.classes_)))
                    for j, c in enumerate(self.classes_):
                        proba_va[:, j] = (yhat_va == c).astype(float)

                oof_parts[name][va_idx, :] = proba_va

        # 拼接元特征（按模型名固定顺序）
        base_names = list(self.base_models.keys())
        meta_train_list = [oof_parts[name] for name in base_names]
        meta_train = np.hstack(meta_train_list)  # 形状：(n_samples, sum_k K)

        # 可选：拼接 pass-through 特征
        X_full_tr = self._preprocess(X_df)  # 用全量 scaler_ 变换后的特征
        if self.pass_through:
            if isinstance(self.pass_through_pca, (int, float)):
                # int: 维度个数； float: 保留方差比
                self.pca_ = PCA(n_components=self.pass_through_pca, random_state=self.random_state)
                Z = self.pca_.fit_transform(X_full_tr)
                meta_train = np.hstack([meta_train, Z])
            else:
                meta_train = np.hstack([meta_train, np.asarray(X_full_tr)])

        # ===== 2) 训练元模型 =====
        if self.meta_model is None:
            # 没有 meta_model 时，默认用一个多项逻辑回归（你也可以改成别的）
            from sklearn.linear_model import LogisticRegression
            self.meta_model_ = LogisticRegression(max_iter=200, multi_class="multinomial")
        else:
            self.meta_model_ = clone(self.meta_model)

        self.meta_model_.fit(meta_train, y)

        # ===== 3) 在全量训练上训练“最终版”基模型（用于预测期）=====
        self.base_full_.clear()
        for name, est in self.base_models.items():
            est_full = clone(est)
            est_full = _adapt_estimator_for_n_classes(est_full, n_classes=len(np.unique(y)))
            est_full = _probify_estimator(est_full, method=self.calibrate_method, cv=self.calibrate_cv)

            # 使用全量 scaler_ 变换后的特征
            Xtr_full = X_full_tr
            ytr_full = y
            if self.resampler is not None:
                Xtr_full, ytr_full = self.resampler.fit_resample(Xtr_full, ytr_full)

            est_full.fit(Xtr_full, ytr_full)
            self.base_full_[name] = est_full

        return self

    # ---------- 构建 meta_test ----------
    def _build_meta_test(self, X):
        Xp = self._preprocess(X)  # 统一入口：仅此处做 transform

        # 用“全量训练”的基模型来生成每个模型的概率
        base_names = list(self.base_models.keys())
        parts = []
        for name in base_names:
            est = self.base_full_[name]
            if hasattr(est, "predict_proba"):
                proba = est.predict_proba(Xp)
                # 重排列到 self.classes_ 顺序
                if hasattr(est, "classes_"):
                    map_idx = [int(np.where(est.classes_ == c)[0][0]) for c in self.classes_]
                    proba = proba[:, map_idx]
            else:
                # 兜底
                yhat = est.predict(Xp)
                proba = np.zeros((len(Xp), len(self.classes_)))
                for j, c in enumerate(self.classes_):
                    proba[:, j] = (yhat == c).astype(float)
            parts.append(proba)

        meta_test = np.hstack(parts)

        # pass-through
        if self.pass_through:
            if self.pca_ is not None:
                Z = self.pca_.transform(Xp)
                meta_test = np.hstack([meta_test, Z])
            else:
                meta_test = np.hstack([meta_test, np.asarray(Xp)])

        return meta_test

    # ---------- 预测 ----------
    def predict_proba(self, X):
        if self.task_type != "classification":
            raise ValueError("predict_proba only available for classification.")
        meta_test = self._build_meta_test(X)  # 统一在这里做 transform/拼接
        if not hasattr(self.meta_model_, "predict_proba"):
            raise AttributeError("meta_model does not support predict_proba.")
        proba = self.meta_model_.predict_proba(meta_test)

        # 对齐列顺序（有些元模型可能重新编码了类别）
        if hasattr(self.meta_model_, "classes_"):
            map_idx = [int(np.where(self.meta_model_.classes_ == c)[0][0]) for c in self.classes_]
            proba = proba[:, map_idx]
        return proba

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]





# ============ ExtremeSelectiveStackingGap 最终版 ============
class ExtremeSelectiveStackingGap(BaseEstimator, ClassifierMixin):
    """
    通过两个二分类堆叠器（检测 low/high），在 OOF 上网格寻优 (t0, t2)，
    预测时按阈值 + gap/margin 进行选择性分类：{low, abstain, high}。
    - 与 StackingEnsemble 解耦：通过 stack_params 注入（含 scaler 等）
    - 训练期：det0_/det2_ 分别拟合，且使用 StratifiedKFold 产生 p0_oof/p2_oof 用于寻优
    - 推理期：detX_.predict_proba(X) → p0/p2 → 组合为三类概率并归一化
    """

    def __init__(
        self,
        base_models,
        meta_model,
        stack_params=None,
        low_label=0, high_label=2, abstain_label=1,
        tune_mode="cv",
        objective="ext_macro_f1",
        t0=0.60, t2=0.70,
        t_grid_low=None, t_grid_high=None,
        min_precision_0=0.70, min_precision_2=0.80,
        min_recall_0=None,   min_recall_2=None,
        pred_frac_bounds=(0.35, 0.70),
        gap=0.05,
        margin=0.10,
        n_splits=5, random_state=42,
    ):
        # 堆叠器配置
        self.base_models = base_models
        self.meta_model = meta_model
        self.stack_params = stack_params
        # 选择性分类配置
        self.low_label = low_label
        self.high_label = high_label
        self.abstain_label = abstain_label
        self.tune_mode = tune_mode
        self.objective = objective

        self.t0 = t0
        self.t2 = t2
        self.t_grid_low  = t_grid_low
        self.t_grid_high = t_grid_high
        self.min_precision_0 = min_precision_0
        self.min_precision_2 = min_precision_2
        self.min_recall_0 = min_recall_0
        self.min_recall_2 = min_recall_2
        self.pred_frac_bounds = pred_frac_bounds
        self.gap = gap
        self.margin = margin
        self.n_splits = n_splits
        self.random_state = random_state

        # 拟合后属性
        self.det0_ = None
        self.det2_ = None
        self.classes_ = None
        self._feature_names_in_ = None
        self.best_report_ = None  # 保存寻优时的最佳极端类报告（可选）

    # ---- 生成一个新的二分类堆叠器（正类为1） ----
    def _new_stack(self):
        # 依赖：同文件中的 StackingEnsemble
        params = {} if self.stack_params is None else dict(self.stack_params)
        return StackingEnsemble(
            base_models=self.base_models,
            meta_model=self.meta_model,
            **params
        )

    # ---- 从二分类堆叠器取正类(=1)概率 ----
    def _pos_proba_of_binary(self, det, X):
        proba = det.predict_proba(X)
        if hasattr(det, "classes_"):
            cls = np.asarray(det.classes_)
            if proba.shape[1] == cls.shape[0]:
                if 1 in cls:
                    idx = int(np.where(cls == 1)[0][0])
                else:
                    idx = -1
                return proba[:, idx]
        return proba[:, -1]

    # ---- 统一得到 p0, p2 ----
    def _scores(self, X):
        X_df = _ensure_dataframe(X, columns=self._feature_names_in_)
        p0 = self._pos_proba_of_binary(self.det0_, X_df)
        p2 = self._pos_proba_of_binary(self.det2_, X_df)
        return p0, p2

    # ---- 解码规则（阈值 + margin + gap）----
    def _decode_from_scores(self, p0, p2, t0, t2):
        p0 = np.asarray(p0); p2 = np.asarray(p2)
        y_hat = np.full_like(p0, fill_value=self.abstain_label, dtype=int)
        cond0 = (p0 >= t0) & ((p0 - p2) >= self.margin) & ((p0 - p2) >= self.gap)
        cond2 = (p2 >= t2) & ((p2 - p0) >= self.margin) & ((p2 - p0) >= self.gap)
        y_hat[cond0] = self.low_label
        y_hat[cond2] = self.high_label
        return y_hat

    # ---- OOF 寻优 (t0, t2) ----
    def _tune_thresholds(self, X_df, y):
        n = len(y)
        p0_oof = np.zeros(n); p2_oof = np.zeros(n)
        y0 = (y == self.low_label).astype(int)
        y2 = (y == self.high_label).astype(int)

        kf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        for tr, va in kf.split(np.zeros(n), y):
            Xtr = X_df.iloc[tr]; Xva = X_df.iloc[va]
            det0 = self._new_stack().fit(Xtr, y0[tr])
            det2 = self._new_stack().fit(Xtr, y2[tr])
            p0_oof[va] = self._pos_proba_of_binary(det0, Xva)
            p2_oof[va] = self._pos_proba_of_binary(det2, Xva)

        lo, hi = int(self.pred_frac_bounds[0] * n), int(self.pred_frac_bounds[1] * n)
        best = (-1.0, float(self.t0), float(self.t2), None)

        for t0 in self._t_grid_low:
            for t2 in self._t_grid_high:
                y_hat = self._decode_from_scores(p0_oof, p2_oof, t0, t2)
                pred_ext = int(np.sum((y_hat == self.low_label) | (y_hat == self.high_label)))
                if not (lo <= pred_ext <= hi):
                    continue

                rep = _extreme_metrics(y, y_hat, ext_labels=(self.low_label, self.high_label))
                p0, p2 = rep["precision"][0], rep["precision"][1]
                r0, r2 = rep["recall"][0],    rep["recall"][1]

                if (self.min_precision_0 is not None and p0 < self.min_precision_0): continue
                if (self.min_precision_2 is not None and p2 < self.min_precision_2): continue
                if (self.min_recall_0    is not None and r0 < self.min_recall_0):    continue
                if (self.min_recall_2    is not None and r2 < self.min_recall_2):    continue

                score = rep[self.objective]
                if score > best[0]:
                    best = (float(score), float(t0), float(t2), rep)

        self.best_report_ = best[3]
        return best[1], best[2]

    # ---- sklearn 标准接口 ----
    def fit(self, X, y):
        self._feature_names_in_ = getattr(X, "columns", None)
        X_df = _ensure_dataframe(X, columns=self._feature_names_in_)
        y = np.asarray(y)
        # 拟合后 classes_
        self.classes_ = np.array([self.low_label, self.abstain_label, self.high_label])

        # 两个二分类探测器：全量拟合（供预测阶段使用）
        y0 = (y == self.low_label).astype(int)
        y2 = (y == self.high_label).astype(int)
        self.det0_ = self._new_stack().fit(X_df, y0)
        self.det2_ = self._new_stack().fit(X_df, y2)

        # OOF 网格寻优
        if self.tune_mode != "fixed":
            self._t_grid_low  = self.t_grid_low  if self.t_grid_low  is not None else np.linspace(0.40, 0.85, 31)
            self._t_grid_high = self.t_grid_high if self.t_grid_high is not None else np.linspace(0.40, 0.95, 31)
            self.t0, self.t2 = self._tune_thresholds(X_df, y)  # 内部使用 self._t_grid_*
        return self

    def predict(self, X):
        p0, p2 = self._scores(X)
        return self._decode_from_scores(p0, p2, self.t0, self.t2)

    def predict_proba(self, X):
        p0, p2 = self._scores(X)
        # abstain 概率采取 1 - max(p0, p2)，再归一化
        p1 = np.clip(1.0 - np.maximum(p0, p2), 1e-9, 1.0)
        proba = np.vstack([p0, p1, p2]).T
        proba = proba / proba.sum(axis=1, keepdims=True)
        return proba