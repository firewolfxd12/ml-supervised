import re
import pandas as pd
from typing import Dict, List, Tuple, Optional
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

def winsorize_iqr(s: pd.Series) -> pd.Series:
    if not pd.api.types.is_numeric_dtype(s):
        return s
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return s.clip(lower=lo, upper=hi)

DEFAULT_DROP_ALWAYS = [
    "price_currency",
    "name",
]

DEFAULT_DROP_TO_AVOID_SHORTCUTS = [
    "recent_positive_pct",
    "overall_english_reviews_count",
    "recent_reviews_count",
]

def build_drop_list(use_metacritic: bool = True) -> List[str]:
    drops = DEFAULT_DROP_ALWAYS + DEFAULT_DROP_TO_AVOID_SHORTCUTS
    if not use_metacritic:
        drops.append("metacritic_score")
    return drops

def split_csv_tokens(text: str) -> List[str]:
    if pd.isna(text): return []
    toks = re.split(r"[;,]\s*", str(text).strip().lower())
    return [t for t in toks if t]

def top_tokens(series: pd.Series, k: int = 20) -> List[str]:
    counts: Dict[str, int] = {}
    for val in series.fillna(""):
        for tok in split_csv_tokens(val):
            counts[tok] = counts.get(tok, 0) + 1
    return [t for t, _ in sorted(counts.items(), key=lambda x: x[1], reverse=True)[:k]]

def add_multilabel_flags(df: pd.DataFrame, col: str, vocab: List[str], prefix: Optional[str] = None):
    pfx = prefix or col
    for tok in vocab:
        df[f"{pfx}__has_{tok.replace(' ', '_')}"] = df[col].fillna("").apply(
            lambda x: int(tok in split_csv_tokens(x))
        )

def frequency_encode(df: pd.DataFrame, col: str) -> pd.Series:
    vc = df[col].value_counts(dropna=False)
    return df[col].map(vc).astype(float).fillna(0.0)

def prepare_dataset(
    df: pd.DataFrame,
    target: str = "overall_english_positive_pct",
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42,
    topk_genres: int = 20,
    topk_features: int = 20,
    use_metacritic: bool = True,
) -> Tuple[ColumnTransformer, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, Dict]:
    assert target in df.columns, f"target '{target}' не найден"
    data = df.dropna(subset=[target]).copy()

    drop_cols = [c for c in build_drop_list(use_metacritic=use_metacritic) if c in data.columns]
    data = data.drop(columns=drop_cols, errors="ignore")

    text_like = ["name", "developer", "publisher", "genres", "features"]
    for c in [col for col in text_like if col in data.columns]:
        data[f"{c}__len"] = data[c].astype(str).str.len()
        data[f"{c}__words"] = data[c].astype(str).str.split().apply(len)

    if "genres" in df.columns:
        vocab_g = top_tokens(df["genres"], k=topk_genres)
        add_multilabel_flags(data, "genres", vocab_g, prefix="genres")
    if "features" in df.columns:
        vocab_f = top_tokens(df["features"], k=topk_features)
        add_multilabel_flags(data, "features", vocab_f, prefix="features")

    for hi_col in ["developer", "publisher"]:
        if hi_col in data.columns:
            data[f"{hi_col}__freq"] = frequency_encode(data, hi_col)

    for miss_col in ["metacritic_score", "age_rating_age"]:
        if miss_col in data.columns:
            data[f"{miss_col}__isna"] = data[miss_col].isna().astype(int)

    numeric_cols_all = [c for c in data.columns if pd.api.types.is_numeric_dtype(data[c])]
    for c in numeric_cols_all:
        if c == target:
            continue
        data[c] = winsorize_iqr(data[c])

    y = data[target]
    X = data.drop(columns=[target])

    cat_cols_low = [c for c in X.columns
                    if (not pd.api.types.is_numeric_dtype(X[c])) and (X[c].nunique() <= 30)]
    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    drop_high_obj = [c for c in X.columns if (X[c].dtype == object and c not in cat_cols_low)]
    if drop_high_obj:
        X = X.drop(columns=drop_high_obj)
        cat_cols_low = [c for c in X.columns if (not pd.api.types.is_numeric_dtype(X[c])) and (X[c].nunique() <= 30)]
        num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols_low),
        ],
        remainder="drop"
    )

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=(test_size + val_size), random_state=random_state
    )
    rel_val = val_size / (test_size + val_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=(1 - rel_val), random_state=random_state
    )

    info = dict(
        dropped=drop_cols + drop_high_obj,
        numeric=num_cols,
        categorical_low=cat_cols_low,
        target=target,
        top_genres=(top_tokens(df["genres"], k=topk_genres) if "genres" in df.columns else []),
        top_features=(top_tokens(df["features"], k=topk_features) if "features" in df.columns else []),
    )
    return preprocessor, X_train, X_val, X_test, y_train, y_val, y_test, info
