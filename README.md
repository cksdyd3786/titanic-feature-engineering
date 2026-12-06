# Titanic Feature Engineering 비교 실험

Kaggle Titanic 데이터로 결측치 처리, 범주형 인코딩, 스케일링, 파생 변수, 변수 선택 전략에 따른
성능 차이를 비교한 머신러닝 파이프라인입니다.

## 실행 방법
1. Kaggle에서 `train.csv` 다운로드: https://www.kaggle.com/competitions/titanic/data
2. 라이브러리 설치: `pip install pandas numpy matplotlib seaborn scikit-learn`
3. 실행: `python titanic_fe.py train.csv`
4. 결과는 `results/` 폴더에 저장됩니다 (EDA 그림, 변수 중요도 그림, 성능표 csv).

## 구성
- EDA: 결측치 비율, IQR 이상치, Histogram / Boxplot / Heatmap / Countplot·Barplot
- 파생 변수: FamilySize, IsAlone, FarePerPerson, Title, AgeGroup
- 실험: Base, Exp-1~3 (결측치 처리 × 인코딩 × 스케일링 × 변수 선택), 요소별 세부 비교
- 모델: Logistic Regression, Random Forest (Stratified 5-Fold CV)
- 전처리와 변수 선택은 모두 sklearn Pipeline 안에서 수행해 데이터 누수를 막았습니다.

`train.csv`는 Kaggle 대회 규정에 따라 저장소에 포함하지 않았습니다.
