"""
스트레스 지수 예측 해커톤 2조 - 공통 전처리 모듈

데이콘 Data Leakage 규칙을 지키도록 만들었습니다.
- 통계값(최빈값 등)과 범주 목록은 train에서만 계산하고 test에는 적용만 합니다.
- test 데이터는 학습이나 fit에 절대 쓰지 않습니다.

사용 예시
    from src.preprocess import load_data, prep_v2, to_category, CAT_COLS
    train, test, sub = load_data(DATA_PATH)
    train, test = prep_v2(train, test)
    X, y, X_test = split_xy(train, test)
    X_tr, X_va, X_te = to_category(X_tr, X_va, X_te)   # fold 안에서, 학습 fold 기준
"""

import pandas as pd

TARGET = "stress_score"
ID_COL = "ID"

CAT_COLS = [
    "gender",                  # 성별
    "activity",                # 활동량
    "smoke_status",            # 흡연 상태
    "medical_history",         # 본인 병력
    "family_medical_history",  # 가족 병력
    "sleep_pattern",           # 수면 패턴
    "edu_level",               # 최종 학력
]

NUM_COLS = [
    "age",                       # 나이
    "height",                    # 키
    "weight",                    # 몸무게
    "cholesterol",               # 콜레스테롤
    "systolic_blood_pressure",   # 수축기 혈압
    "diastolic_blood_pressure",  # 이완기 혈압
    "glucose",                   # 혈당
    "bone_density",              # 골밀도
    "mean_working",              # 평균 근무시간
]


def load_data(data_path):
    """원본 train, test, sample_submission을 불러옵니다."""
    train = pd.read_csv(f"{data_path}/train.csv")
    test = pd.read_csv(f"{data_path}/test.csv")
    sub = pd.read_csv(f"{data_path}/sample_submission.csv")
    return train, test, sub


def _common(df):
    """v1, v2 공통 처리 (각 행의 자기 값만 사용하므로 누수 없음)."""
    df = df.copy()
    # 평균 근무시간: 결측 = 일을 안 하는 사람 (18세 이하, 66세 이상)
    # 플래그를 먼저 만들고 0으로 채워야 함 (순서 중요)
    df["is_working"] = df["mean_working"].notna().astype(int)
    df["mean_working"] = df["mean_working"].fillna(0)
    # 본인 병력, 가족 병력: 결측 = 병력 없음
    df["medical_history"] = df["medical_history"].fillna("none")
    df["family_medical_history"] = df["family_medical_history"].fillna("none")
    return df


def prep_v1(train, test):
    """v1: 학력 결측을 train 최빈값으로 채우고 결측 여부(edu_missing) 표시. CV MAE 0.1967"""
    edu_mode = train["edu_level"].mode()[0]  # train에서만 계산
    out = []
    for df in (train, test):
        df = _common(df)
        df["edu_missing"] = df["edu_level"].isna().astype(int)
        df["edu_level"] = df["edu_level"].fillna(edu_mode)
        out.append(df)
    return out[0], out[1]


def prep_v2(train, test):
    """v2 (기본): 학력 결측을 'unknown'으로 채움. CV MAE 0.1909"""
    out = []
    for df in (train, test):
        df = _common(df)
        df["edu_level"] = df["edu_level"].fillna("unknown")
        out.append(df)
    return out[0], out[1]


def split_xy(train, test):
    """학습용 X, 정답 y, 예측용 X_test로 나눕니다. ID와 정답은 X에서 제외합니다."""
    X = train.drop(columns=[ID_COL, TARGET])
    y = train[TARGET]
    X_test = test.drop(columns=[ID_COL])
    return X, y, X_test


def to_category(X_fit, *others, cat_cols=CAT_COLS):
    """범주형 컬럼을 category 타입으로 바꿉니다 (LightGBM 등 트리 모델용).
    범주 목록은 첫 번째 인자(X_fit, 학습 데이터)에서만 만들고 나머지에는 그대로 적용합니다.
    학습 데이터에 없던 값은 NaN이 됩니다.

    예) X_tr, X_va, X_te = to_category(X_tr, X_va, X_te)
    """
    cats = {c: sorted(X_fit[c].unique()) for c in cat_cols if c in X_fit.columns}
    out = []
    for df in (X_fit, *others):
        df = df.copy()
        for col, values in cats.items():
            df[col] = pd.Categorical(df[col], categories=values)
        out.append(df)
    return tuple(out)
