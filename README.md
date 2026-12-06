# Titanic Feature Engineering 비교 실험

전처리 방법(결측치, 인코딩, 스케일링, 파생 변수, 변수 선택)에 따라 생존 예측 성능이 어떻게 달라지는지 비교했습니다.

## 실행
1. [Kaggle](https://www.kaggle.com/competitions/titanic/data)에서 `train.csv` 다운로드
2. `pip install pandas numpy matplotlib seaborn scikit-learn`
3. `python titanic_fe.py train.csv` → 결과는 `results/` 폴더에 저장

## 가산점 실험
`pip install shap` 후 `python bonus.py train.csv` → GridSearchCV 전/후 비교, Permutation Importance 비교 그림, SHAP 그림
