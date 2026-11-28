# MovieLens 100K 영화 추천: Item-based CF, k-means, Apriori

SCE331 Data Mining 팀 프로젝트 · 15조

| 팀원 | 학번 | 담당 |
|---|---|---|
| 이성호 | 202220698 | Item-based CF |
| 고우현 | 202020788 | k-means, Git repository 구성·취합·관리 |
| 양기찬 | 202220782 | Apriori |

보고서 작성·보완·통합·최종화는 팀 공동 작업이다.

- 보고서: [Team15_Report.pdf](Team15_Report.pdf)
- 저장소: https://github.com/kowoohyeon/datamining_team15

## Overview

MovieLens 100K의 사용자 평점으로 Top-10 영화 추천과 평점 예측을 수행한다. Item-based CF, k-means, Apriori를 공식 5-fold 분할과 공통 채점 코드로 비교한다.

| 방법 | 역할 | 선택 파라미터 |
|---|---|---|
| Item-based CF | 영화 간 centered cosine 유사도로 평점 예측·추천 | 이웃 수 k=20 |
| k-means | 19차원 장르 선호 벡터로 사용자를 그룹화해 추천·예측 | K=2 |
| Apriori | 4점 이상 준 영화의 연관 규칙으로 추천 | min_support=0.03, min_confidence=0.5 |

Baseline은 인기도 Top-10, 전체 평균 예측, 영화 평균 예측이다.

## Repository layout

```text
.
├─ README.md
├─ requirements.txt
├─ Team15_Report.pdf
├─ common_eval.py
├─ notebooks/
│  ├─ 00_data_overview.ipynb
│  ├─ 01_cf.ipynb
│  ├─ 02_kmeans.ipynb
│  ├─ 03_apriori.ipynb
│  └─ 04_evaluate.ipynb
├─ outputs/
│  ├─ data_overview/
│  ├─ cf/
│  ├─ kmeans/
│  └─ apriori/
├─ results/
└─ eval_out/
```

- `outputs/`: 각 notebook이 생성한 추천·예측 CSV, 분석 표·그림, 실행 환경 기록.
- `results/`: 공통 채점에 입력하는 세 알고리즘 및 baseline CSV.
- `eval_out/`: 최종 비교·cold start 표와 그림, CF 추천 분석 표.
- `.gitignore`: 원본 데이터·압축파일과 Python/Jupyter 캐시 제외.
- `.gitattributes`: Git의 자동 줄바꿈 변환을 막아 결과 파일의 원본 바이트를 유지.

## Environment

Google Colab CPU 런타임에서 실행한다. Python/library 설정은 `requirements.txt`, k-means의 실제 실행 버전·설정·입출력 hash는 `outputs/kmeans/run_manifest.json`을 따른다.

```text
Python 3.13.18
numpy 2.4.6
pandas 2.2.3
scikit-learn 1.6.1
mlxtend 0.23.4
matplotlib 3.10.0
```

난수 seed는 42이다. 파트별 환경 기록은 각 `outputs/` 하위 폴더에 보관한다.

## Data sources and preprocessing

- 제공자: GroupLens Research, University of Minnesota.
- 데이터: [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/), 1998년 배포. 사용자 943명, 영화 1,682편, 평점 100,000개.
- 공식 다운로드: https://files.grouplens.org/datasets/movielens/ml-100k.zip
- 이용 조건: [데이터 README](https://files.grouplens.org/datasets/movielens/ml-100k/README)를 따른다. 과제 지침에 따라 원본 데이터와 ZIP은 저장소에 포함하지 않는다.
- 획득: 각 notebook이 공식 파일을 다운로드·해제한다. 팀 보고서 접근일은 2026-11-21이며 k-means의 실제 획득 시각은 실행 manifest에 기록한다.
- 입력: 공식 `u1`~`u5.base/test`, 영화·장르 metadata. 데이터 개요에서는 전체 평점과 사용자 metadata의 집계 통계도 사용한다.
- 전처리: 원본 ID를 유지하고 공식 분할을 그대로 쓴다. 장르 벡터·군집·평균·인기도는 현재 train으로만 계산한다.
- CF는 영화 평균 중심화, k-means는 장르 평균에서 사용자 평균을 뺀 벡터(미평가 장르 0), Apriori는 평점 4 이상인 영화의 basket을 사용한다.

공통 validation은 `u1.base`를 읽은 직후 다음 두 줄로 만든다.

```python
valid = train.groupby("user").sample(frac=0.1, random_state=42)
sub_train = train.drop(valid.index)
```

CF·Apriori는 validation 지표로, k-means는 sub-train의 SSE·silhouette으로 파라미터를 선택한다. 선택 후 각 fold의 전체 train으로 재학습한다.

## How to reproduce

1. GitHub에서 **Code → Download ZIP**으로 저장소 ZIP을 받는다.
2. 새 Colab 런타임에 저장소 ZIP을 업로드하고 다음 준비 셀을 실행한다.

```python
from zipfile import ZipFile
with ZipFile("/content/datamining_team15-main.zip") as archive:
    archive.extractall("/content")
%cd /content/datamining_team15-main
%pip install -r requirements.txt
```

설치 후 런타임 재시작이 필요하면 재시작하고 작업 폴더로 이동한다. Drive에 저장소를 둔 경우 Drive를 연결한 뒤 해당 저장소 루트로 이동한다.

3. 아래 순서로 notebook을 전체 실행한다. 01~03은 서로 독립적으로 실행할 수 있다.

| 순서 | Notebook | 생성 파일 |
|---|---|---|
| 1 | `notebooks/00_data_overview.ipynb` | `outputs/data_overview/` 통계·분포 |
| 2 | `notebooks/01_cf.ipynb` | `outputs/cf/`, 채점 CSV를 `results/`로 복사 |
| 3 | `notebooks/02_kmeans.ipynb` | `outputs/kmeans/`, 채점 CSV를 `results/`로 복사 |
| 4 | `notebooks/03_apriori.ipynb` | `outputs/apriori/`, 채점 CSV를 `results/`로 복사 |
| 5 | `notebooks/04_evaluate.ipynb` | baseline CSV, `eval_out/` 최종 표·그림과 CF 분석 |

공통 채점은 저장소 루트에서 명령으로도 실행할 수 있다.

```sh
python common_eval.py --data ml-100k --results results --out eval_out
```

CF 추가 분석 표 `tab_cf_rec_analysis.csv`는 evaluate notebook의 해당 셀에서 생성한다. `fig_pipeline_ko.png`는 팀이 제공한 pipeline 그림이다.

## Evaluation and results

- 사용자마다 train 기평가 영화를 제외한 Top-10을 생성하고 부족하면 train 인기도 순으로 채운다.
- 추천 정답은 test 평점 4 이상이며 정답이 있는 사용자에서 Precision@10·Recall@10·NDCG@10을 평균한다.
- 평점 예측은 test 전체 쌍에서 RMSE·MAE를 계산한다. 개인 algorithm notebook은 최종 test 지표를 계산하지 않는다.
- 지표는 fold별 계산 후 5-fold 평균±표준편차로 정리한다. Cold start 분석은 train 평점 수에 따른 세 그룹 비교이다.

| 방법 | Precision@10 | NDCG@10 | RMSE | MAE |
|---|---|---|---|---|
| 인기도 | 0.157±0.037 | 0.198±0.033 | N/A | N/A |
| 전체 평균 | N/A | N/A | 1.126±0.017 | 0.945±0.015 |
| 영화 평균 | N/A | N/A | 1.025±0.007 | 0.817±0.007 |
| Item-based CF | 0.002±0.004 | 0.002±0.002 | 0.970±0.010 | 0.765±0.008 |
| k-means | 0.059±0.014 | 0.063±0.012 | 1.034±0.008 | 0.824±0.008 |
| Apriori | 0.222±0.050 | 0.287±0.044 | N/A | N/A |

전체 지표는 `eval_out/tab_final_report.csv`를 참조한다. 평점 예측은 CF, Top-10 추천은 Apriori가 가장 좋았다. k-means의 silhouette은 0.088로 낮았고, 추천 성능도 인기도보다 낮았다. CF 추천의 65~85%가 train 평점이 모두 5점인 영화였다는 분석은 보고서 5.2절과 `tab_cf_rec_analysis.csv`를 따른다.

## References and external code

- F. M. Harper and J. A. Konstan, “The MovieLens datasets: History and context,” ACM TiiS, 5(4), 2015, doi:10.1145/2827872.
- S. Lee, SCE331 Data Mining lecture slides: DM_03 Association Rules, DM_05 Clustering, DM_09 Recommender Systems. k-means 강의 근거는 DM_05 PDF 34~46쪽이다.
- [scikit-learn KMeans](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html), [silhouette_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html).
- [mlxtend frequent_patterns](https://rasbt.github.io/mlxtend/user_guide/frequent_patterns/), NumPy·pandas·Matplotlib 공식 문서.
- 각 추천기와 공통 채점 코드는 AI 도움을 받아 팀이 작성했다. 외부 repository에서 복사한 코드는 없다. 전체 인용은 보고서 References에 있다.

## AI-use disclosure

모델 이름은 팀원이 제공한 표기이며 정확한 배포 ID·빌드는 별도 확인하지 않았다. AI를 사실이나 방법의 학술 근거로 인용하지 않는다.

| 사용자 | 도구·제공자·모델 / 기간 | 작업·영향 파일 | 검증·수정 |
|---|---|---|---|
| 이성호 / CF | OpenAI ChatGPT, GPT-6 / 2026-11-14~21 | CF 구현·점검 코드·초안, `01_cf.ipynb`, 보고서 3.1·5.2 | 공유 보고서에 Colab 실행·CSV PASS·보고서 수치 대조를 기록했다. |
| 고우현 / k-means | OpenAI Codex, GPT-6.1 SOL / 2026-11-19~22, 28~29 | 명세 분석, k-means 설계·코드·개인 초안·발표 준비 보조, `02_kmeans.ipynb`, `outputs/kmeans/`, 본인 보고서·AI 공개 | 고우현은 Colab 실행·결과 보관과 15개 기본 학습 문답에 참여했다. Codex는 원자료·입출력 hash·저장 CSV·가상 경계 사례를 검사했다. 11월 28일 실행 파일의 9개 코드 셀과 결과 복사·5-fold PASS를 확인했고 29일에는 상단 AI 표기를 정리했다. |
| 양기찬 / Apriori | Anthropic Claude, Claude Opus 5.5 / 2026-11-14~21 | Apriori 초안·선택 규칙·interest 비교·서지, `03_apriori.ipynb`, 보고서 3.3·5.4 | 공유 보고서에 Colab 전체 실행·assert·수치·서지 대조를 기록했다. |
| 공통 | Anthropic Claude, Claude Fable 5.2·Claude Opus 5.5 / 2026-11-14~22 | 공통 기준·채점·통합 초안, `common_eval.py`, `04_evaluate.ipynb`, 보고서·README | 공유 보고서에 채점 재실행·초안/CSV 대조·담당 section 검토를 기록했다. |
| 고우현 / Git 관리 | OpenAI Codex, GPT-6.1 SOL / 2026-11-22, 28~29 | 파일 취합·경로·CSV 복사 셀·README, 본인 기여/AI 반영, 조장 수정본 재반영·불필요한 내부 기록 정리 | 원본·대상 hash, 코드/출력 보존, CSV 복사와 기존 공통 평가 결과를 대조했다. 조장 공유본과 저장소 파일을 대조하고 29일에는 코드 구문·실행 경로를 확인했다. |

AI 사용의 상세 실행 기록과 원본 백업은 로컬 작업 기록으로 보관한다. 실제 수행한 검증과 사람의 실행·검토를 구분하며 제출 책임은 팀에 있다.
