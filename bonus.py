"""가산점 실험: GridSearchCV, Feature Importance 비교 시각화, SHAP.

사용법:  python bonus.py train.csv
SHAP은 `pip install shap` 후 실행하면 함께 그려진다 (없으면 건너뜀).
결과는 results/ 폴더에 저장된다.
"""
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_validate, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
SEED = 42
OUT = Path("results")
OUT.mkdir(exist_ok=True)

df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "train.csv")
y = df["Survived"]

# titanic_fe.py와 같은 파생 변수
d = df.copy()
d["FamilySize"] = d["SibSp"] + d["Parch"] + 1
d["IsAlone"] = (d["FamilySize"] == 1).astype(int)
d["FarePerPerson"] = d["Fare"] / d["FamilySize"]
d["Title"] = d["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
d["Title"] = d["Title"].where(d["Title"].isin(["Mr", "Mrs", "Miss", "Master"]), "Rare")
d["AgeGroup"] = pd.cut(d["Age"], [0, 12, 18, 35, 60, 120],
                       labels=["Child", "Teen", "Young", "Adult", "Senior"]).astype(object)
NUM = ["Pclass", "Age", "SibSp", "Parch", "Fare", "FamilySize", "IsAlone", "FarePerPerson"]
CAT = ["Sex", "Embarked", "Title", "AgeGroup"]
X = d[NUM + CAT]


def make_pre():
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), NUM),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("enc", OneHotEncoder(handle_unknown="ignore",
                                                sparse_output=False))]), CAT)])


# ------------------------------------------------------------------
# 1. GridSearchCV (Nested CV: 바깥 5-fold로 튜닝 결과를 정직하게 평가)
# ------------------------------------------------------------------
inner = StratifiedKFold(5, shuffle=True, random_state=SEED)
outer = StratifiedKFold(5, shuffle=True, random_state=SEED + 1)
searches = {
    "RandomForest": (RandomForestClassifier(200, random_state=SEED),
                     {"clf__max_depth": [4, 6, 8, None],
                      "clf__min_samples_leaf": [1, 3, 5]}),
    "LogReg": (LogisticRegression(max_iter=2000),
               {"clf__C": [0.01, 0.1, 1, 10]}),
}
rows = []
for name, (model, grid) in searches.items():
    pipe = Pipeline([("pre", make_pre()), ("clf", model)])
    gs = GridSearchCV(pipe, grid, cv=inner, scoring="accuracy", n_jobs=-1)
    # 튜닝 전 (기본 하이퍼파라미터)
    base = cross_validate(pipe, X, y, cv=outer, scoring=["accuracy", "f1", "roc_auc"],
                          return_train_score=True)
    # 튜닝 후 (각 outer fold 안에서 GridSearchCV 수행)
    tuned = cross_validate(gs, X, y, cv=outer, scoring=["accuracy", "f1", "roc_auc"],
                           return_train_score=True)
    for label, r in [("기본값", base), ("GridSearchCV", tuned)]:
        rows.append({"모델": name, "설정": label,
                     "accuracy": r["test_accuracy"].mean(),
                     "f1": r["test_f1"].mean(),
                     "roc_auc": r["test_roc_auc"].mean(),
                     "train_acc": r["train_accuracy"].mean(),
                     "overfit_gap": r["train_accuracy"].mean() - r["test_accuracy"].mean()})
    gs.fit(X, y)
    print(f"[{name}] 전체 데이터 기준 최적 파라미터: {gs.best_params_}")

grid_df = pd.DataFrame(rows)
grid_df.to_csv(OUT / "gridsearch.csv", index=False)
print("\n[GridSearchCV 전/후]\n", grid_df.round(4).to_string(index=False))

# ------------------------------------------------------------------
# 2. Feature Importance 시각화 고도화
#    RF 불순도 기반 중요도 vs Permutation Importance(검증 데이터) 비교
# ------------------------------------------------------------------
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y,
                                          random_state=SEED)
gs_rf = GridSearchCV(Pipeline([("pre", make_pre()),
                              ("clf", RandomForestClassifier(200, random_state=SEED))]),
                     searches["RandomForest"][1], cv=inner, n_jobs=-1).fit(X_tr, y_tr)
best_rf = gs_rf.best_estimator_
print(f"\n튜닝된 RF holdout 정확도: {best_rf.score(X_te, y_te):.4f}")

names = best_rf.named_steps["pre"].get_feature_names_out()
names = [n.split("__", 1)[1] for n in names]
mdi = pd.Series(best_rf.named_steps["clf"].feature_importances_, index=names)

# Permutation importance는 원본 컬럼 단위로 계산 (One-Hot 열을 묶어서 봄)
perm = permutation_importance(best_rf, X_te, y_te, n_repeats=20,
                              random_state=SEED, scoring="accuracy")
perm_s = pd.Series(perm.importances_mean, index=X.columns).sort_values()
perm_sd = pd.Series(perm.importances_std, index=X.columns).reindex(perm_s.index)

fig, ax = plt.subplots(1, 2, figsize=(13, 5))
top = mdi.sort_values().tail(12)
ax[0].barh(top.index, top.values, color="#4C72B0")
ax[0].set_title("RF impurity importance (one-hot columns, Top 12)")
ax[0].set_xlabel("Mean decrease in impurity")
ax[1].barh(perm_s.index, perm_s.values, xerr=perm_sd.values, color="#DD8452",
           error_kw={"elinewidth": 1})
ax[1].axvline(0, color="gray", lw=0.8)
ax[1].set_title("Permutation importance (holdout, original features)")
ax[1].set_xlabel("Accuracy drop (mean ± std, 20 repeats)")
plt.tight_layout()
plt.savefig(OUT / "importance_compare.png", dpi=150)
plt.close()
print("\n[Permutation Importance]\n", perm_s[::-1].round(4))

# ------------------------------------------------------------------
# 3. SHAP (설치되어 있을 때만)
# ------------------------------------------------------------------
try:
    import shap
    Xt = pd.DataFrame(best_rf.named_steps["pre"].transform(X_te), columns=names)
    explainer = shap.TreeExplainer(best_rf.named_steps["clf"])
    sv = explainer(Xt)
    vals = sv.values[:, :, 1] if sv.values.ndim == 3 else sv.values  # 생존(1) 클래스
    shap.summary_plot(vals, Xt, show=False, max_display=12)
    plt.title("SHAP summary (class: Survived=1)")
    plt.tight_layout()
    plt.savefig(OUT / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()
    shap_mean = pd.Series(np.abs(vals).mean(0), index=names).sort_values(ascending=False)
    print("\n[SHAP 평균 |값| 상위 10]\n", shap_mean.head(10).round(4))
except ImportError:
    print("\nshap 미설치: pip install shap 후 다시 실행하면 SHAP 그림이 생성됩니다.")

print("\n완료. results/ 폴더 확인.")
