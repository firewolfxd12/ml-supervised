import os
from typing import Dict, List, Tuple
import pandas as pd
import matplotlib.pyplot as plt

FIG_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs", "figures")

def load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df

def split_feature_types(df: pd.DataFrame, target: str) -> Dict[str, List[str]]:
    feats = [c for c in df.columns if c != target]
    num_cols = [c for c in feats if pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in feats if (not pd.api.types.is_numeric_dtype(df[c])) and (df[c].nunique() < max(50, int(0.1*len(df))))]
    text_cols = [c for c in feats if (not pd.api.types.is_numeric_dtype(df[c])) and (c not in cat_cols)]
    return {"numeric": num_cols, "categorical": cat_cols, "text": text_cols}

def basic_tables(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    schema = df.dtypes.astype(str).to_frame("dtype")
    missing = df.isna().sum().to_frame("missing")
    try:
        desc = df.describe(include="all").T
    except Exception:
        desc = pd.DataFrame()
    return schema, missing, desc

def plot_numeric_hists(df: pd.DataFrame, columns: List[str], n_max: int = 6, prefix: str = "num_hist"):
    os.makedirs(FIG_DIR, exist_ok=True)
    for col in columns[:n_max]:
        plt.figure()
        plt.hist(df[col].dropna(), bins=30)
        plt.title(f"Distribution: {col}")
        plt.xlabel(col); plt.ylabel("Count")
        out = os.path.join(FIG_DIR, f"{prefix}_{col}.png")
        plt.tight_layout()
        plt.savefig(out, dpi=140)
        plt.close()

def plot_corr_heatmap(df: pd.DataFrame, numeric_cols: List[str], target: str, filename: str = "corr_heatmap.png"):
    if len(numeric_cols) < 2:
        return
    os.makedirs(FIG_DIR, exist_ok=True)
    cols = numeric_cols + ([target] if target in numeric_cols else [])
    corr = df[cols].corr(numeric_only=True)
    plt.figure(figsize=(8,6))
    plt.imshow(corr, interpolation='nearest')
    plt.title("Correlation heatmap (numeric)")
    plt.xticks(range(corr.shape[1]), corr.columns, rotation=90)
    plt.yticks(range(corr.shape[0]), corr.index)
    plt.colorbar()
    plt.tight_layout()
    out = os.path.join(FIG_DIR, filename)
    plt.savefig(out, dpi=140)
    plt.close()

def topk_categories(df: pd.DataFrame, col: str, k: int = 15) -> pd.Series:
    return df[col].value_counts(dropna=False).head(k)

def plot_top_categories(df: pd.DataFrame, cat_cols: List[str], k: int = 15, prefix: str = "cat_top"):
    os.makedirs(FIG_DIR, exist_ok=True)
    for col in cat_cols:
        vc = df[col].value_counts().head(k)
        plt.figure(figsize=(8,4))
        vc.plot(kind="bar")
        plt.title(f"Top-{k} categories: {col}")
        plt.xlabel(col); plt.ylabel("Count")
        plt.tight_layout()
        out = os.path.join(FIG_DIR, f"{prefix}_{col}.png")
        plt.savefig(out, dpi=140)
        plt.close()

def plot_scatter_vs_target(df: pd.DataFrame, numeric_cols: List[str], target: str, n_max: int = 6, prefix: str = "scatter"):
    os.makedirs(FIG_DIR, exist_ok=True)
    cols = [c for c in numeric_cols if c != target][:n_max]
    for col in cols:
        plt.figure()
        plt.scatter(df[col], df[target], s=12, alpha=0.6)
        plt.xlabel(col); plt.ylabel(target)
        plt.title(f"{col} vs {target}")
        out = os.path.join(FIG_DIR, f"{prefix}_{col}_vs_{target}.png")
        plt.tight_layout()
        plt.savefig(out, dpi=140)
        plt.close()

def winsorize_iqr(series: pd.Series) -> pd.Series:
    if not pd.api.types.is_numeric_dtype(series):
        return series
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    lo, hi = q1 - 1.5*iqr, q3 + 1.5*iqr
    return series.clip(lower=lo, upper=hi)

def quick_clean(df: pd.DataFrame, target: str, text_cols: List[str]) -> pd.DataFrame:
    df = df.dropna(subset=[target]).copy()
    for c in text_cols:
        df[f"{c}__len"] = df[c].astype(str).str.len()
        df[f"{c}__words"] = df[c].astype(str).str.split().apply(len)
    for c in df.columns:
        if c == target:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            df[c] = winsorize_iqr(df[c])
    return df
