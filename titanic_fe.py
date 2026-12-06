"""Titanic Feature Engineering 비교 실험 파이프라인.

사용법:  python titanic_fe.py train.csv
Kaggle Titanic train.csv를 같은 폴더에 두고 실행하면
results/ 폴더에 그림(png)과 성능표(csv)가 저장된다.
"""
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (MinMaxScaler, OneHotEncoder, OrdinalEncoder,
                                   RobustScaler, StandardScaler)

warnings.filterwarnings("ignore")
SEED = 42
OUT = Path("results")
OUT.mkdir(exist_ok=True)

# ------------------------------------------------------------------
# STEP 01. 데이터 준비
# ------------------------------------------------------------------
path = sys.argv[1] if len(sys.argv) > 1 else "train.csv"
df = pd.read_csv(path)
print("shape:", df.shape)
print(df.dtypes)
TARGET = "Survived"

# ------------------------------------------------------------------
# STEP 02. EDA
# ------------------------------------------------------------------
miss = (df.isna().mean() * 100).sort_values(ascending=False)
print("\n[결측치 비율 %]\n", miss[miss > 0].round(1))
print("\n[타겟 분포]\n", df[TARGET].value_counts(normalize=True).round(3))

num_cols_raw = ["Age", "SibSp", "Parch", "Fare"]

fig, ax = plt.subplots(1, 4, figsize=(16, 3.5))
for a, c in zip(ax, num_cols_raw):
    sns.histplot(df[c].dropna(), kde=True, ax=a)
    a.set_title(f"Histogram: {c}")
plt.tight_layout(); plt.savefig(OUT / "eda_hist.png", dpi=150); plt.close()

fig, ax = plt.subplots(1, 4, figsize=(16, 3.5))
for a, c in zip(ax, num_cols_raw):
    sns.boxplot(x=df[TARGET], y=df[c], ax=a)
    a.set_title(f"Boxplot: {c} by Survived")
plt.tight_layout(); plt.savefig(OUT / "eda_box.png", dpi=150); plt.close()

# IQR 기준 이상치 개수
for c in ["Age", "Fare"]:
    q1, q3 = df[c].quantile([.25, .75]); iqr = q3 - q1
    n = ((df[c] < q1 - 1.5 * iqr) | (df[c] > q3 + 1.5 * iqr)).sum()
    print(f"IQR 이상치 {c}: {n}개")

plt.figure(figsize=(6, 5))
sns.heatmap(df[["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]].corr(),
            annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.tight_layout(); plt.savefig(OUT / "eda_heatmap.png", dpi=150); plt.close()

fig, ax = plt.subplots(1, 4, figsize=(16, 3.5))
sns.countplot(x=TARGET, data=df, ax=ax[0]); ax[0].set_title("Target")
for a, c in zip(ax[1:], ["Sex", "Pclass", "Embarked"]):
    sns.barplot(x=c, y=TARGET, data=df, ax=a)
    a.set_title(f"Survival rate by {c}")
plt.tight_layout(); plt.savefig(OUT / "eda_count_bar.png", dpi=150); plt.close()


# ------------------------------------------------------------------
# STEP 03-4. 파생 변수
# ------------------------------------------------------------------
def add_features(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["FamilySize"] = d["SibSp"] + d["Parch"] + 1
    d["IsAlone"] = (d["FamilySize"] == 1).astype(int)
    d["FarePerPerson"] = d["Fare"] / d["FamilySize"]
    d["Title"] = d["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
    common = ["Mr", "Mrs", "Miss", "Master"]
    d["Title"] = d["Title"].where(d["Title"].isin(common), "Rare")
    d["AgeGroup"] = pd.cut(d["Age"], [0, 12, 18, 35, 60, 120],
                           labels=["Child", "Teen", "Young", "Adult", "Senior"]
                           ).astype(object)
    return d


df_fe = add_features(df)
y = df[TARGET]

BASE_NUM = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
BASE_CAT = ["Sex", "Embarked"]
FE_NUM = BASE_NUM + ["FamilySize", "IsAlone", "FarePerPerson"]
FE_CAT = BASE_CAT + ["Title", "AgeGroup"]

SCALERS = {"none": "passthrough", "standard": StandardScaler(),
           "minmax": MinMaxScaler(), "robust": RobustScaler()}
IMPUTERS = {"mean": "mean", "median": "median", "most_frequent": "most_frequent"}


def build(impute, encoding, scaler, select, model, num, cat):
    """전처리 + (선택) 변수선택 + 모델을 하나의 Pipeline으로 구성.
    모든 변환은 fold 안에서 fit 되므로 데이터 누수가 없다."""
    num_pipe = Pipeline([("imp", SimpleImputer(strategy=impute)),
                         ("sc", SCALERS[scaler])])
    if encoding == "onehot":
        enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    else:
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    cat_pipe = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                         ("enc", enc)])
    pre = ColumnTransformer([("num", num_pipe, num), ("cat", cat_pipe, cat)])
    steps = [("pre", pre)]
    if select:
        steps.append(("sel", SelectFromModel(
            RandomForestClassifier(200, random_state=SEED), threshold="median")))
    steps.append(("clf", model))
    return Pipeline(steps)


MODELS = {
    "LogReg": lambda: LogisticRegression(max_iter=2000),
    "RandomForest": lambda: RandomForestClassifier(300, random_state=SEED),
}
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
SCORING = ["accuracy", "precision", "recall", "f1", "roc_auc"]


def evaluate(name, pipe, X, yy):
    r = cross_validate(pipe, X, yy, cv=cv, scoring=SCORING,
                       return_train_score=True)
    row = {"실험": name}
    for s in SCORING:
        row[s] = r[f"test_{s}"].mean()
    row["train_acc"] = r["train_accuracy"].mean()
    row["overfit_gap"] = row["train_acc"] - row["accuracy"]
    return row


# ------------------------------------------------------------------
# STEP 05. 실험 (과제의 Base / Exp-1~3)
# ------------------------------------------------------------------
rows = []
for mname, mk in MODELS.items():
    # Base: 전처리 없음 -> 수치형만 사용, 결측 행 제거
    b = df[BASE_NUM + [TARGET]].dropna()
    base_pipe = Pipeline([("clf", mk())])
    r = evaluate("Base", base_pipe, b[BASE_NUM], b[TARGET]); r["모델"] = mname
    rows.append(r)

    exps = {
        "Exp-1": ("mean", "onehot", "standard", False),
        "Exp-2": ("median", "label", "minmax", True),
        "Exp-3": ("most_frequent", "onehot", "robust", True),
    }
    for en, (imp, enc, sc, sel) in exps.items():
        p = build(imp, enc, sc, sel, mk(), BASE_NUM, BASE_CAT)
        r = evaluate(en, p, df[BASE_NUM + BASE_CAT], y); r["모델"] = mname
        rows.append(r)

main = pd.DataFrame(rows)[["모델", "실험", "accuracy", "precision", "recall",
                           "f1", "roc_auc", "train_acc", "overfit_gap"]]
main.to_csv(OUT / "main_experiments.csv", index=False)
print("\n[메인 실험]\n", main.round(4).to_string(index=False))

# ------------------------------------------------------------------
# 세부 비교 (한 번에 한 요소만 바꿔서 영향 분리)
# ------------------------------------------------------------------
detail = []
Xb = df[BASE_NUM + BASE_CAT]
for mname, mk in MODELS.items():
    for imp in IMPUTERS:                       # 결측치 처리 비교
        r = evaluate(f"impute={imp}",
                     build(imp, "onehot", "standard", False, mk(), BASE_NUM, BASE_CAT),
                     Xb, y); r["모델"] = mname; r["그룹"] = "impute"; detail.append(r)
    for enc in ["onehot", "label"]:            # 인코딩 비교
        r = evaluate(f"encoding={enc}",
                     build("median", enc, "standard", False, mk(), BASE_NUM, BASE_CAT),
                     Xb, y); r["모델"] = mname; r["그룹"] = "encoding"; detail.append(r)
    for sc in SCALERS:                         # 스케일링 비교
        r = evaluate(f"scaler={sc}",
                     build("median", "onehot", sc, False, mk(), BASE_NUM, BASE_CAT),
                     Xb, y); r["모델"] = mname; r["그룹"] = "scaler"; detail.append(r)
    for fe in [False, True]:                   # 파생 변수 효과
        num, cat, X = (FE_NUM, FE_CAT, df_fe[FE_NUM + FE_CAT]) if fe else \
                      (BASE_NUM, BASE_CAT, Xb)
        r = evaluate(f"feature_eng={fe}",
                     build("median", "onehot", "standard", False, mk(), num, cat),
                     X, y); r["모델"] = mname; r["그룹"] = "feature_eng"; detail.append(r)
    for sel in [False, True]:                  # 변수 선택 효과 (파생 변수 포함)
        r = evaluate(f"selection={sel}",
                     build("median", "onehot", "standard", sel, mk(), FE_NUM, FE_CAT),
                     df_fe[FE_NUM + FE_CAT], y)
        r["모델"] = mname; r["그룹"] = "selection"; detail.append(r)

det = pd.DataFrame(detail)[["그룹", "모델", "실험", "accuracy", "f1", "roc_auc",
                            "train_acc", "overfit_gap"]]
det.to_csv(OUT / "detail_experiments.csv", index=False)
print("\n[세부 비교]\n", det.round(4).to_string(index=False))

# ------------------------------------------------------------------
# STEP 04. Feature Importance (상위 N개)
# ------------------------------------------------------------------
pipe = build("median", "onehot", "standard", False,
             RandomForestClassifier(500, random_state=SEED), FE_NUM, FE_CAT)
pipe.fit(df_fe[FE_NUM + FE_CAT], y)
names = pipe.named_steps["pre"].get_feature_names_out()
imp = pd.Series(pipe.named_steps["clf"].feature_importances_, index=names
                ).sort_values(ascending=False)
print("\n[RF 중요도 상위 10]\n", imp.head(10).round(4))
plt.figure(figsize=(7, 5))
imp.head(10)[::-1].plot.barh()
plt.title("Random Forest Feature Importance (Top 10)")
plt.tight_layout(); plt.savefig(OUT / "feature_importance.png", dpi=150); plt.close()

# Top-N 변수 개수별 성능 (제거 전/후 비교)
topn = []
Xf = pre_X = pipe.named_steps["pre"].transform(df_fe[FE_NUM + FE_CAT])
order = [list(names).index(n) for n in imp.index]
for n in [3, 5, 8, 12, len(names)]:
    idx = order[:n]
    for mname, mk in MODELS.items():
        r = cross_validate(mk(), Xf[:, idx], y, cv=cv, scoring=["accuracy", "roc_auc"])
        topn.append({"모델": mname, "top_N": n,
                     "accuracy": r["test_accuracy"].mean(),
                     "roc_auc": r["test_roc_auc"].mean()})
topn = pd.DataFrame(topn)
topn.to_csv(OUT / "topn.csv", index=False)
print("\n[Top-N 성능]\n", topn.round(4).to_string(index=False))
# 주의: 이 Top-N 비교는 전체 데이터로 중요도를 계산했으므로 약간 낙관적일 수 있다.
# 엄밀한 비교는 위 'selection' 실험(Pipeline 안에서 선택)을 쓸 것.
print("\n완료. results/ 폴더 확인.")
