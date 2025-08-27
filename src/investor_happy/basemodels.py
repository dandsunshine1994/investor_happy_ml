# src/trackOrder/basemodels.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    PowerTransformer,
    QuantileTransformer,
    StandardScaler,
)

# ======== 自定义变换器 ========

class Logit01(BaseEstimator, TransformerMixin):
    """
    针对 [0,1] 的比例特征：clip→贝叶斯平滑→logit
    """
    def __init__(self, eps: float = 1e-4, smooth: bool = True):
        self.eps = eps
        self.smooth = smooth

    def fit(self, X, y=None):
        self.alpha_ = 0.5 if self.smooth else 0.0
        self.beta_ = 0.5 if self.smooth else 0.0
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        Xc = np.clip(X, 0.0, 1.0)
        if self.smooth:
            Xc = (Xc + self.alpha_) / (1.0 + self.alpha_ + self.beta_)
        Xc = np.clip(Xc, self.eps, 1.0 - self.eps)
        return np.log(Xc / (1.0 - Xc))


class MinValueImputer(BaseEstimator, TransformerMixin):
    """将 NaN 填充为训练集该列最小值（全 NaN 用 0）"""
    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        with np.errstate(all="ignore"):
            mins = np.nanmin(arr, axis=0)
        self.min_ = np.where(np.isfinite(mins), mins, 0.0)
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float).copy()
        inds = np.where(np.isnan(arr))
        arr[inds] = np.take(self.min_, inds[1])
        return arr


class Winsorizer(BaseEstimator, TransformerMixin):
    """逐列按分位裁剪"""
    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        with np.errstate(all="ignore"):
            self.lo_ = np.nanpercentile(X, self.lower * 100, axis=0)
            self.hi_ = np.nanpercentile(X, self.upper * 100, axis=0)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float).copy()
        lo = np.where(np.isfinite(self.lo_), self.lo_, np.nanmin(X, axis=0))
        hi = np.where(np.isfinite(self.hi_), self.hi_, np.nanmax(X, axis=0))
        for i in range(X.shape[1]):
            X[:, i] = np.clip(X[:, i], lo[i], hi[i])
        return X


def replace_inf(X):
    X = np.asarray(X, dtype=float).copy()
    X[np.isinf(X)] = np.nan
    return X


class SafeYeoJohnson(BaseEstimator, TransformerMixin):
    """单列 Yeo-Johnson 失败则回退为分位数正态化"""
    def __init__(self, fallback: str = "quantile"):
        self.fallback = fallback

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.models_ = []
        for j in range(X.shape[1]):
            pt = PowerTransformer(method="yeo-johnson", standardize=True)
            try:
                pt.fit(X[:, [j]])
                self.models_.append(pt)
            except Exception:
                if self.fallback == "quantile":
                    fb = QuantileTransformer(
                        output_distribution="normal",
                        n_quantiles=min(1000, X.shape[0]),
                        random_state=0,
                    )
                else:
                    fb = FunctionTransformer(lambda z: z)
                fb.fit(X[:, [j]])
                self.models_.append(fb)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        cols = [m.transform(X[:, [j]]) for j, m in enumerate(self.models_)]
        return np.hstack(cols)


# ======== 编码器工厂 ========

def make_ohe(min_freq: float = 0.01) -> OneHotEncoder:
    """兼容老版本 sklearn 的 OHE 工厂"""
    try:
        return OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=min_freq,
            sparse_output=False,
        )
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def make_ord(categories: List[List[str]]) -> Pipeline:
    return Pipeline(
        [("impute", SimpleImputer(strategy="most_frequent")),
         ("ord", OrdinalEncoder(categories=categories, dtype=np.float64))]
    )


# ======== 列分组规范 ========

@dataclass
class ColumnSpec:
    """把列分组显式化，方便在不同数据集上重用。"""
    abs_macro: List[str]
    rate_macro: List[str]
    bounded_rate: List[str]
    zero_fill: List[str]
    min_fill: List[str]
    ordered_cat: Dict[str, List[str]]     # 例：{"风险等级": ["R1","R2","R3","R4"]}
    onehot_cat: List[str]                 # 例：["sex_cmp"]


# ======== 基础流水线 ========

# 绝对值特征：inf→nan→中位数→去常数→轻剪尾→YJ/Quantile
abs_pipeline = Pipeline([
    ("inf2nan", FunctionTransformer(lambda X: np.where(np.isfinite(X), X, np.nan))),
    ("impute", SimpleImputer(strategy="median")),
    ("no_constant", VarianceThreshold(0.0)),
    ("clip", FunctionTransformer(
        lambda X: np.clip(
            X,
            np.nanpercentile(X, 0.1, axis=0),
            np.nanpercentile(X, 99.9, axis=0),
        ),
        feature_names_out="one-to-one",
    )),
    ("yj_safe", SafeYeoJohnson(fallback="quantile")),
])

# 比率/百分比：inf→nan→中位数→Winsor→scale
rate_pipeline = Pipeline([
    ("inf2nan", FunctionTransformer(replace_inf, validate=False, feature_names_out="one-to-one")),
    ("impute_med", SimpleImputer(strategy="median")),
    ("winsor", Winsorizer(0.02, 0.98)),
    ("scale", StandardScaler()),
])

# 稀疏/非负计数：inf→nan→0填充→Winsor→YJ→scale
zero_pipeline = Pipeline([
    ("inf2nan", FunctionTransformer(replace_inf, validate=False, feature_names_out="one-to-one")),
    ("impute0", SimpleImputer(strategy="constant", fill_value=0)),
    ("winsor", Winsorizer(0.01, 0.99)),
    ("yj_safe", SafeYeoJohnson(fallback="quantile")),
    ("scale", StandardScaler()),
])

# 其它连续值：inf→nan→最小值填充→Winsor→YJ→scale
min_pipeline = Pipeline([
    ("inf2nan", FunctionTransformer(replace_inf, validate=False, feature_names_out="one-to-one")),
    ("impute", MinValueImputer()),
    ("winsor", Winsorizer(0.01, 0.99)),
    ("yj_safe", SafeYeoJohnson(fallback="quantile")),
    ("scale", StandardScaler()),
])

# [0,1] 比率：inf→nan→中位数(+指示)→logit→Winsor→scale
bounded_rate_pipeline = Pipeline([
    ("inf2nan", FunctionTransformer(replace_inf, validate=False, feature_names_out="one-to-one")),
    ("impute_med", SimpleImputer(strategy="median", add_indicator=True)),
    ("logit", Logit01(eps=1e-4, smooth=True)),
    ("winsor", Winsorizer(0.01, 0.99)),
    ("scale", StandardScaler()),
])


def _step_name(prefix: str, col: str) -> str:
    # 统一生成 ColumnTransformer/FeatureUnion 的安全名称
    # 避免出现双下划线、空格、奇怪字符
    name = f"{prefix}_{col}"
    return name.replace("__", "_").replace(" ", "_")

def make_preprocessor(
    spec: ColumnSpec,
    with_macro_pca: bool = True,
    macro_pca_var: float = 0.95,
    random_state: int = 42
) -> ColumnTransformer | Pipeline:
    """
    组装最终预处理器：
    - 宏观绝对值/比率两路（可选并联 PCA）
    - [0,1] 比率、zero/min 两类数值流
    - 有序类别（如 风险等级）、One-Hot 类别（如 sex_cmp）
    """
    # 宏观两路 + 可选 PCA 并联
    macro_pre = ColumnTransformer(
        transformers=[
            ("abs",  abs_pipeline,  spec.abs_macro),
            ("rate", rate_pipeline, spec.rate_macro),
        ],
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=True,
    )

    if with_macro_pca:
        macro_union = FeatureUnion([
            ("macro_raw", macro_pre),
            ("macro_pca", Pipeline([
                ("pre", macro_pre),
                ("pca", PCA(n_components=macro_pca_var, whiten=True, random_state=random_state)),
            ])),
        ])
        macro_block = ("macro", macro_union, spec.rate_macro + spec.abs_macro)
    else:
        macro_block = ("macro", macro_pre, spec.rate_macro + spec.abs_macro)

    # 有序类别（逐列挂载；每列一个安全名称）
    ord_blocks = []
    for col, cats in (spec.ordered_cat or {}).items():
        ord_blocks.append((_step_name("ord", col), make_ord([cats]), [col]))

    pre = ColumnTransformer(
        transformers=[
            macro_block,
            ("bounded", bounded_rate_pipeline, spec.bounded_rate),
            ("zero",    zero_pipeline,         spec.zero_fill),
            ("min",     min_pipeline,          spec.min_fill),
            *ord_blocks,  # ✅ 名称不含双下划线
            ("ohe", Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("onehot", make_ohe(min_freq=0.01)),
            ]), spec.onehot_cat),
        ],
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=True,
    )
    return pre


# ======== 基模型工厂（不做训练/评估） ========

def make_base_models(random_state: int = 42,
                     use_calibrated: bool = False,
                     include_heavy: bool = True,
                     tabpfn_path: Optional[str] = None,
                     tabpfn_device: str = "cpu") -> Dict[str, BaseEstimator]:
    """
    返回一个 {name: estimator} 字典；**不拟合**。
    - use_calibrated: 对部分模型额外返回校准版本（_cal 后缀）
    - include_heavy: 是否包含 XGB/CatBoost/MLP/TabPFN 等较重模型
    - tabpfn_path: 提供则尝试加入 TabPFN 分类器（可选依赖）
    """
    from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.naive_bayes import GaussianNB
    from sklearn.svm import SVC, LinearSVC
    from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
    from sklearn.pipeline import Pipeline as SkPipeline

    models: Dict[str, BaseEstimator] = {}

    # 轻模型
    models["logistic"] = LogisticRegression(multi_class="multinomial", max_iter=200)
    models["ridge"] = RidgeClassifier(alpha=1.0, class_weight="balanced")
    models["rf"] = RandomForestClassifier(
        n_estimators=600, class_weight="balanced_subsample", n_jobs=-1, random_state=random_state
    )
    models["et"] = ExtraTreesClassifier(
        n_estimators=800, class_weight="balanced", n_jobs=-1, random_state=random_state
    )
    models["svc"] = SkPipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(C=2.0, gamma="scale", probability=True, random_state=random_state)),
    ])
    models["linSVC"] = SkPipeline([
        ("scaler", StandardScaler()),
        ("lsvc", LinearSVC(dual=False, random_state=random_state)),
    ])
    models["sgd"] = SkPipeline([
        ("scaler", StandardScaler()),
        ("sgd", SGDClassifier(loss="log_loss", alpha=1e-4, penalty="l2",
                              max_iter=2000, tol=1e-3, random_state=random_state)),
    ])
    models["knn"] = KNeighborsClassifier(n_neighbors=25, weights="distance", p=2, n_jobs=-1)
    models["gnb"] = GaussianNB()

    # LGBM（常用）
    try:
        from lightgbm import LGBMClassifier
        models["lgb"] = LGBMClassifier(
            objective="multiclass",  # 或 'multiclassova'
            # num_class 在 fit 阶段由 y 推断；如需固定可传
            n_estimators=500,
            learning_rate=0.05,
            class_weight="balanced",
            random_state=random_state,
            verbosity=-1,
        )
    except Exception:
        pass

    if include_heavy:
        # XGBoost（可选）
        try:
            import xgboost as xgb
            models["xgb"] = xgb.XGBClassifier(
                objective="multi:softprob",
                n_estimators=800, learning_rate=0.05,
                max_depth=6, min_child_weight=2,
                subsample=0.8, colsample_bytree=0.8,
                reg_lambda=1.0, reg_alpha=0.0,
                tree_method="hist", n_jobs=-1,
                random_state=random_state, eval_metric="mlogloss",
                verbosity=0,
            )
        except Exception:
            pass

        # CatBoost（可选）
        try:
            from catboost import CatBoostClassifier
            models["cat"] = CatBoostClassifier(
                loss_function="MultiClass",
                depth=6, learning_rate=0.05, iterations=1000,
                l2_leaf_reg=3.0, bagging_temperature=1.0,
                random_seed=random_state, verbose=0,
            )
        except Exception:
            pass

        # MLP
        from sklearn.neural_network import MLPClassifier
        models["mlp"] = MLPClassifier(
            hidden_layer_sizes=(256, 128),
            activation="relu",
            alpha=1e-4, learning_rate_init=1e-3,
            batch_size=256, max_iter=500,
            early_stopping=True, n_iter_no_change=20,
            random_state=random_state,
        )

        # TabPFN（可选）
        if tabpfn_path is not None:
            try:
                from tabpfn import TabPFNClassifier
                models["tabpfn"] = TabPFNClassifier(
                    model_path=tabpfn_path,
                    device=tabpfn_device,
                    ignore_pretraining_limits=True)
            except Exception:
                # 忽略缺失
                pass

        
    if use_calibrated:
        # 仅为对照：给部分模型加一个校准副本（sigmoid）
        from sklearn.calibration import CalibratedClassifierCV
        def cal(name: str, base: BaseEstimator) -> Optional[BaseEstimator]:
            try:
                return CalibratedClassifierCV(base, method="sigmoid", cv=5)
            except Exception:
                return None

        add_list = {}
        for name in list(models.keys()):
            c = cal(name, models[name])
            if c is not None:
                add_list[f"{name}_cal"] = c
        models.update(add_list)

    return models
