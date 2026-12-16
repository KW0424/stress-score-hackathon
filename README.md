# 스트레스 지수 예측 해커톤

AI 헬스케어 8기 파이널 프로젝트 해커톤 2조

## 프로젝트 개요
- 주제: 신체 정보, 수면 패턴, 활동량 데이터로 개인의 스트레스 점수(stress_score) 예측
- 문제 유형: 회귀(Regression)
- 평가 지표: MAE (Mean Absolute Error)
- 데이터: train 3,000건 / test 3,000건 / feature 17개
- 기간: 2026.12.16 ~ 2026.12.24

## 팀원
| 이름 | 역할 |
|---|---|
| 이규원 (팀장) | 전처리, 공통 CV, 앙상블, 최종 제출 |
| 서준식 | EDA, 피처 엔지니어링 |
| 홍지민 | GBDT 모델링, 튜닝 |
| 양현 | 다른 모델 비교, PPT |

## 폴더 구조
- data/ : 대회 데이터 (깃에 올리지 않음, 각자 데이콘에서 받아서 넣기)
- notebooks/이름/ : 개인 실험 노트북
- src/ : 공통 코드 (전처리, CV)
- oof/ : 모델별 OOF·test 예측 저장
- submissions/ : 제출 파일

## 팀 규칙
- CV: KFold(n_splits=5, shuffle=True, random_state=42) 통일
- 판단 기준은 CV MAE, 리더보드는 참고
- main에 직접 push 금지 → 브랜치에서 작업 후 PR
- 노트북은 notebooks/본인이름/ 폴더에만 만들고, 남의 노트북은 수정하지 않기
- 실험할 때마다 실험 로그 기록 (날짜, 이름, 바꾼 내용, CV MAE, LB 점수)

## 작업 방법
1. git checkout main → git pull origin main (최신 내용 받기)
2. git checkout -b feature/이름-작업내용 (내 브랜치 만들기)
3. 작업 후 git add . → git commit -m "메시지" → git push origin 브랜치이름
4. GitHub에서 Pull Request 만들기 → 팀원 확인 후 머지