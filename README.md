# MovieLens 100K 영화 추천: Item-based CF, k-means, Apriori의 비교

SCE331 Data Mining 팀 프로젝트 (주제 1-A Movie Recommendation)

- **팀:** 15
- **팀원:** 이성호 (202220698) – 파트 A Item-based CF / 고우현 (202020788) – 파트 B k-means / 양기찬 (202220782) – 파트 C Apriori
- **보고서:** `Team15_Report.pdf` (제출 commit: `[전체 commit hash]`)

저장소: [https://github.com/kowoohyeon/datamining_team15](https://github.com/kowoohyeon/datamining_team15)

2026-12-04(KST)에 공유 Drive의 [`Z_final_submission/Team15_Report_fixed2.docx`](https://drive.google.com/file/d/1nFJ__eZ4vzyhuqrSMvcyFjmD_OShzOUV/view)를 기준으로 README의 평가 설명·결과·기여·AI 사용 내역을 맞췄다. 저장소의 `Team15_Report.pdf`는 2026-11-28 공유 DOCX에서 내보낸 기존 파일이며, 이번 README 수정에서 교체하지 않았다. fixed2 표지의 제출 commit은 아직 `[전체 commit hash 40자리]`로 남아 있다.

fixed2는 모든 notebook의 Colab CPU 실행과 담당자별 검증을 기록한다. 고우현은 2026-11-28 새 Colab 창에서 k-means를 다시 실행했고, Codex는 제공된 notebook·outputs·results에서 9개 코드 셀의 순차 실행·오류 없음·5-fold PASS를 확인했다. 고우현과 Codex가 나머지 네 notebook을 전체 재실행한 것으로 기록하지 않는다. 경로 정비로 실험 방법·파라미터를 바꾸지 않았다.

## Overview

MovieLens 100K(사용자 943명, 영화 1,682편, 평점 100,000개)로 사용자별 Top-10 영화 추천과 평점 예측을 수행하고, 수업에서 배운 세 알고리즘을 같은 5-fold 분할과 같은 채점 코드로 비교한다.

| 알고리즘 | 수업 근거 | 하는 일 | 파라미터 (선택값) |
| :---- | :---- | :---- | :---- |
| Item-based CF | 추천 시스템 (DM\_09-Recom1) | 영화 간 centered cosine 유사도 → 이웃 k편의 가중평균으로 평점 예측 → 예측 평점 순 Top-10 | 이웃 수 k \= 20 |
| k-means | Clustering (DM\_05) | 19차원 장르 선호 벡터로 사용자를 K개 그룹으로 묶음 → 그룹 평균 평점 순 Top-10, 그룹 평균으로 평점 예측 | 군집 수 K \= 2 |
| Apriori | Frequent Itemsets & Association Rules (DM\_03) | 장바구니 \= 사용자가 4점 이상 준 영화 → 규칙 X → Y → confidence 순 Top-10 (평점 예측 없음) | min\_support \= 0.03, min\_confidence \= 0.5 |

Baseline은 인기도 Top-10, 전체 평균 예측, 영화 평균 예측이다.

각자 알고리즘 구현·실험·분석과 본인 파트 초안을 맡았다. 추가로 이성호는 영상 취합·편집, 고우현은 k-means 재실행 검증·GitHub 구성·팀 파일 취합·README 정비, 양기찬은 공통 기준·데이터 개요·공통 채점 실행·1·2·4장 초안·보고서 통합·README 초안을 주로 맡았다. 기준·결론은 팀이 논의했고 보고서는 세 명이 함께 검토했다.

## Repository layout

```
.
├─ .gitignore
├─ .gitattributes              # 원본 바이트·SHA256 보존
├─ README.md
├─ requirements.txt
├─ Team15_Report.pdf
├─ common_eval.py              # 공통 채점 모듈 (baseline 생성, 형식 검사, 지표, cold start, 그림)
├─ notebooks/
│  ├─ 00_data_overview.ipynb   # 데이터 획득, 기술통계, 분포 그림 (보고서 2장)
│  ├─ 01_cf.ipynb              # 파트 A: Item-based CF
│  ├─ 02_kmeans.ipynb          # 파트 B: k-means
│  ├─ 03_apriori.ipynb         # 파트 C: Apriori
│  └─ 04_evaluate.ipynb        # 공통 채점: 세 알고리즘 + baseline 3개, 최종 표·그림
├─ outputs/
│  ├─ data_overview/           # fig_data_*.png, tab_data_*.csv
│  ├─ cf/                      # recs_cf.csv, preds_cf.csv, fig_cf_k.png, tab_cf_*.csv
│  ├─ kmeans/                  # recs_kmeans.csv, preds_kmeans.csv, fig_kmeans_*.png, tab_kmeans_*.csv, run_manifest.json
│  └─ apriori/                 # recs_apriori.csv, fig_apriori_support.png, tab_apriori_*.csv
├─ results/                    # 채점 입력: recs_*.csv, preds_*.csv (세 파트 + baseline)
└─ eval_out/                   # 채점 결과: tab_final_*.csv, tab_coldstart.csv, fig_final_*.png, fig_coldstart.png
```

`.gitattributes`는 Git의 줄바꿈 자동 변환을 막아 보관된 원본 파일의 SHA256을 유지한다.

과제 지침에 따라 원본 데이터 파일(`ml-100k/`, `ml-100k.zip`)은 repository에 포함하지 않는다 (`.gitignore`).

## Environment

- Google Colab 기본 런타임 (CPU), Python 3.13.18
- 라이브러리 버전은 `requirements.txt`에 고정했다: numpy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1, mlxtend 0.23.4, matplotlib 3.10.0
- 다른 환경에서 실행할 때: `pip install -r requirements.txt`
- 모든 난수(validation 추출, k-means 초기화)의 seed는 42이다.


위 환경은 fixed2 4.4절의 실행 환경이다. CF notebook의 버전 출력은 위 환경과 같지만, 보관된 `outputs/cf/tab_cf_environment.csv`는 Python 3.13.5·NumPy 2.3.5·Matplotlib 3.10.8의 별도 실행을 기록한다. 이번 README 수정은 해당 원본 실행 기록을 변경하지 않는다.

## Data

- **출처:** GroupLens Research, University of Minnesota, "MovieLens 100K Dataset" — [https\://grouplens.org/datasets/movielens/100k/](https://grouplens.org/datasets/movielens/100k/)
- **내려받은 파일:** [https\://files.grouplens.org/datasets/movielens/ml-100k.zip](https://files.grouplens.org/datasets/movielens/ml-100k.zip) (접근일 2026-11-21)
- **획득 방법:** notebook의 데이터 획득 셀에서 공식 ZIP을 내려받는다. 저장소 준비와 실행 환경 설치는 아래 Colab 절차를 따른다.

```sh
wget -q https://files.grouplens.org/datasets/movielens/ml-100k.zip
unzip -q -o ml-100k.zip
```

- **사용 파일:** `u1.base`–`u5.base`(train), `u1.test`–`u5.test`(test), `u.data`, `u.item`, `u.user`, `u.genre`
- **인용:** F. M. Harper and J. A. Konstan, "The MovieLens datasets: History and context," ACM TiiS, vol. 5, no. 4, art. 19, 2015\.

## Preprocessing (요약)

- 평점 파일의 결측치·중복 평점·범위 밖 평점·정보 파일에 없는 ID는 모두 0건이다. `u.item`의 video release date 전체 결측·개봉일 결측 1편은 모델 입력에 쓰지 않고, unknown 장르 2편은 그대로 두어 별도 대체하지 않았다.
- 분할은 제공된 5-fold 파일을 그대로 쓴다. 각 fold의 최종 학습과 변환은 해당 train만 쓴다. 파라미터 선택에 쓴 `u1.base`와 fold 2–5 test의 겹침은 아래 Evaluation에 구분한다.
- 공통 validation: `u1.base`를 가공 없이 읽은 직후 아래 두 줄로 만든다 (8,003개, 942명).

```py
valid = train.groupby("user").sample(frac=0.1, random_state=42)
sub_train = train.drop(valid.index)
```

- 알고리즘별 변환: CF \= 영화 평균으로 중심화한 평점 행렬, k-means \= 장르 선호 벡터(장르 평균 − 사용자 평균, 미평가 장르 0), Apriori \= 4점 이상 준 영화의 장바구니.

## How to reproduce

### Colab에서 저장소 전체 준비

GitHub에 로그인한 상태에서 이 비공개 저장소의 **Code → Download ZIP**으로 현재 버전을 내려받는다. 저장소 ZIP만 사용하고 원본 MovieLens 데이터 ZIP과 구분한다.

11월 28일 k-means 실행은 저장소 ZIP을 Colab 왼쪽 파일 패널의 `/content/`에 업로드한 뒤 아래 준비 셀을 실행했다. 준비는 별도 notebook/셀에서 수행하며, 저장소의 k-means 분석 notebook에는 ZIP 해제·설치 셀을 포함하지 않는다.

```python
from zipfile import ZipFile
with ZipFile("/content/datamining_team15-main.zip") as archive:
    archive.extractall("/content")
%cd /content/datamining_team15-main
%pip install -r requirements.txt
```

아래는 Drive 폴더를 사용하는 준비 방법이다. 위 방법으로 준비했다면 이 Drive 연결·해제 단계는 생략한다.

Google Drive의 내 드라이브에 저장소 ZIP을 업로드하고, Colab 준비용 셀에서 아래 코드를 실행해 한 번 해제한다. 기본 branch가 main인 ZIP 이름과 경로를 사용한다.

```python
from google.colab import drive
drive.mount('/content/drive')
from pathlib import Path
from zipfile import ZipFile
workspace = Path('/content/drive/MyDrive')
with ZipFile(workspace / 'datamining_team15-main.zip') as archive:
    archive.extractall(workspace)
```

Drive 방법을 선택한 경우 각 notebook의 새 Colab 런타임에서 **모두 실행 전** 아래 준비 셀을 실행한다. 위 ZIP 해제는 최초 한 번만 수행하고, 이후 같은 Drive 폴더를 재사용한다.

```python
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/datamining_team15-main
%pip install -r requirements.txt
```

설치가 이미 import한 library를 바꿨다면 런타임을 다시 시작하고, Drive 연결·작업 폴더 이동 후 notebook을 처음부터 실행한다. 코드 수정 없이 기존 상태가 섞이지 않은 런타임으로 실행한다. 로컬 Jupyter에서는 저장소 폴더 안에서 notebook을 열면 같은 경로 설정을 사용한다.

### 실행 순서와 저장 위치

| 순서 | notebook | 저장 위치 |
| :---- | :---- | :---- |
| 1 | `notebooks/00_data_overview.ipynb` | `outputs/data_overview/` 기술통계·분포 그림 |
| 2 | `notebooks/01_cf.ipynb` | `outputs/cf/`, 마지막 셀에서 채점 CSV를 `results/`로 복사 |
| 3 | `notebooks/02_kmeans.ipynb` | `outputs/kmeans/`, 마지막 셀에서 채점 CSV를 `results/`로 복사 |
| 4 | `notebooks/03_apriori.ipynb` | `outputs/apriori/`, 마지막 셀에서 채점 CSV를 `results/`로 복사 |
| 5 | `notebooks/04_evaluate.ipynb` | `results/`로 baseline CSV를 생성하고 `eval_out/`에 최종 표·그림 저장 |

01–03은 독립적으로 실행할 수 있다. 모든 notebook은 같은 저장소 폴더를 작업 기준으로 사용한다. 각 알고리즘 notebook의 저장 CSV 검사를 통과한 뒤 공통 채점을 실행한다. 공통 채점은 다음 명령으로도 실행할 수 있다.

```sh
python common_eval.py --data ml-100k --results results --out eval_out
```

`04_evaluate.ipynb`에는 CF 추천 원인 분석 표를 생성하는 새 셀이 포함된다. `tab_cf_rec_analysis.csv` 재현에는 이 notebook의 추가 분석 셀을 실행한다. 위 명령줄 실행은 기존 공통 채점 표·그림을 생성하는 범위이다.

2026-11-28 Codex는 제공된 추가 분석 셀의 입출력 경로만 로컬 검증 폴더로 연결해 실행했고, 5개 fold 분석값이 공유 CSV와 일치함을 확인했다. 새 Colab에서 사람이 notebook 전체를 실행한 것으로 기록하지 않는다.

`outputs/data_overview/fig_pipeline_ko.png`는 공통 폴더에서 제공된 pipeline 그림이며, data_overview notebook이 생성한 그림으로 표시하지 않는다.

11월 28일 k-means의 입력 파일 13개와 기록된 출력 10개의 SHA256을 검사했다. `outputs/kmeans/`와 `results/`의 추천 38,310행·예측 100,000행은 서로 같고 이전 결과와도 바이트가 같다. K=2, 군집 표·profile·그림은 그대로이며 실행 시각과 시간 열만 갱신됐다. 기존 공통 성능 표·그림은 입력 CSV가 같으므로 이번 반영에서 다시 계산하지 않았다.

## Evaluation

- **Top-10 지표:** Precision@10, Recall@10, NDCG@10. 정답은 test에서 4점 이상 준 영화이며, 정답이 1편 이상인 사용자만 평균한다 (fold 평균 743.4명).
- **Catalog coverage:** 각 fold에서 한 번이라도 추천된 서로 다른 영화 수 / 1,682. 정답이 없는 사용자를 포함해 추천을 받은 모든 test 사용자를 대상으로 하며, 다양성 참고 지표로 해석한다.
- **평점 예측 지표:** RMSE, MAE (test의 모든 평점).
- 모든 지표는 fold별로 계산해 5개 fold의 평균 ± 표준편차로 보고한다. 해당하지 않는 지표는 N/A이다.
- **Cold start 분석:** 정답이 있는 test 사용자를 train 평점 수의 1/3·2/3 분위수로 나누어 그룹별 Precision@10을 비교한다. 완전히 새로운 사용자 실험은 아니다.

파라미터는 fold 1 train에서 선택해 5-fold에 고정한다. CF는 validation RMSE, Apriori는 validation P@10·one-SE 원칙, k-means는 sub-train silhouette(SSE는 보조)을 쓴다. `u1.base`는 fold 2–5 test의 합집합이므로 파라미터 선택과 독립인 평가는 fold 1뿐이다. fixed2 4.3절의 fold 1에서도 P@10은 Apriori > 인기도 > k-means > CF, RMSE는 CF < 영화 평균 < k-means < 전체 평균으로 순위가 같았다.

2026-11-22(KST)에 Codex가 제공된 공통 채점 모듈과 CSV로 로컬 strict 검사를 수행했다. baseline을 재생성하고 결과 CSV 8개·최종 표 CSV 4개를 비교해 1e-12 허용 오차 안에서 일치함을 확인했다. 이는 제공된 CSV의 공통 평가 재검사이며, 경로 수정본 notebook 전체를 사람이 새 Colab에서 재실행한 검증을 대신하지 않는다.

## Main results (5-fold 평균 ± 표준편차)

| 방법 | Precision@10 | Recall@10 | NDCG@10 | RMSE | MAE | Coverage |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| 인기도 Top-10 (baseline) | 0.157 ± 0.037 | 0.136 ± 0.011 | 0.198 ± 0.033 | N/A | N/A | 0.035 ± 0.005 |
| 전체 평균 예측 (baseline) | N/A | N/A | N/A | 1.126 ± 0.017 | 0.945 ± 0.015 | N/A |
| 영화 평균 예측 (baseline) | N/A | N/A | N/A | 1.025 ± 0.007 | 0.817 ± 0.007 | N/A |
| Item-based CF | 0.002 ± 0.004 | 0.001 ± 0.001 | 0.002 ± 0.002 | **0.970 ± 0.010** | **0.765 ± 0.008** | 0.214 ± 0.038 |
| k-means | 0.059 ± 0.014 | 0.037 ± 0.004 | 0.063 ± 0.012 | 1.034 ± 0.008 | 0.824 ± 0.008 | 0.026 ± 0.003 |
| Apriori | **0.222 ± 0.050** | **0.178 ± 0.015** | **0.287 ± 0.044** | N/A | N/A | 0.058 ± 0.004 |

- 평점 예측은 Item-based CF가, Top-10 추천은 Apriori가 가장 좋았다. Apriori만 인기도 baseline을 다섯 fold 모두에서 넘었다.
- 위 표는 fixed2 표 3과 같으며, fold 2–5가 파라미터 선택 데이터와 겹친다는 한계를 함께 적용한다. k-means는 silhouette 0.088로 그룹 분리가 약하고 Coverage도 0.026으로 좁았다. Apriori의 인기 편향은 이 데이터에서 정확도에 유리했으며, 평점이 적은 그룹에서는 인기도와의 P@10 차이가 0.015로 줄었다.
- 최신 보고서 5.2절과 `eval_out/tab_cf_rec_analysis.csv`는 CF 추천의 약 65–85%가 train 평점이 모두 5점이어서 중심화 벡터가 0이고, 유사도 이웃 없이 영화 평균 5점으로 예측된 영화임을 설명한다. 단순히 평점 수가 적다는 설명에서 원인을 더 구체화했다.
- 표와 그림: `eval_out/tab_final_report.csv`, `eval_out/fig_final_ranking.png`, `eval_out/fig_final_rmse.png`, `eval_out/fig_coldstart.png`

## References and external code

- 데이터: GroupLens MovieLens 100K \[위 Data 절\], Harper & Konstan (2015)
- 수업 슬라이드: S. Lee, SCE331 Data Mining (DM\_03 Association Rules, DM\_05 Clustering, DM\_09 Recommender Systems), Ajou University, 2026
- 라이브러리: scikit-learn `KMeans`, `silhouette_score` (k-means), mlxtend `apriori`, `association_rules` (Apriori; S. Raschka, JOSS 2018), NumPy, pandas, Matplotlib
- Item-based CF의 유사도·예측·추천, k-means의 장르 벡터·그룹 추천, Apriori의 추천기와 선택 규칙, 공통 채점 코드는 팀이 작성했다(AI 도움, 아래 참고). 외부 repository에서 복사한 코드는 없다.
- 전체 참고문헌은 보고서의 References에 있다.

## AI-use statement

아래 내역은 fixed2의 AI-use disclosure를 저장소 경로에 맞춰 옮긴 것이다. 보고서에서 한 행으로 묶은 고우현의 작업은 기존 README처럼 k-means와 저장소 구성으로 나누었다. 모델명은 사용자·보고서 표기이며 정확한 배포 ID·빌드를 독립적으로 확인한 것으로 해석하지 않는다.

| 사용자 | 도구·모델, 기간 | 도움받은 작업 | 영향 받은 파일·섹션 | 검증·수정 방법 |
| :---- | :---- | :---- | :---- | :---- |
| 파트 A (이성호) | OpenAI ChatGPT (사용자 표기 GPT-6), 2026-11-14–28 | centered cosine·평점 예측·결측 평점 처리 개념 설명, 평점 행렬·유사도·추천 함수 초안, k 실험·CSV 검증 코드, 낮은 Top-10 원인 검토, 보고서 서술·교정 | `notebooks/01_cf.ipynb`, `recs_cf.csv`, `preds_cf.csv`, 보고서 3.1·5.2 | 보고서에 따라 강의자료·계산 원리 대조, Colab k별 RMSE 비교·5-fold 실행, 예측 누락·추천 중복·본 영화 포함 검사, 추천 영화 평가 수 확인, 실행 기록·CSV와 보고서 수치 대조를 수행했다. |
| 파트 B (고우현) | OpenAI Codex (사용자 표기 GPT-6.1 SOL), 2026-11-19–22, 2026-11-14–12-04 (보고서 표기) | 명세 분석, k-means 설계·코드·개인 초안 작성, 출처·실행물 검토, 코드 이해를 위한 문답, Colab 실행 준비·검증 지원 | `notebooks/02_kmeans.ipynb`, `outputs/kmeans/`, `results/recs_kmeans.csv`, `results/preds_kmeans.csv`, 보고서 3.2·5.3·본인 기여·AI 공개 | 고우현이 Colab에서 실행·결과 보관을 했고 11월 28일 새 Colab 창에서 재실행했다. Codex가 실행 출력·입출력 hash·CSV 중복본 일치·기존 공통 채점 결과를 검사했다. 나머지 네 notebook의 전체 재실행은 하지 않았다. |
| 파트 C (양기찬) | Anthropic Claude (사용자 표기 Claude Opus 5.5), 2026-11-14–28 | Apriori·데이터 개요 코드 초안, min_support 선택 규칙·interest 비교 실험 제안, Apriori·서론·데이터·실험 설계 초안·수정, 참고문헌 서지 작성 | `notebooks/03_apriori.ipynb`, `notebooks/00_data_overview.ipynb`, 보고서 1·2·3.3·4·5.4 | 보고서에 따라 파라미터 후보·최종값을 직접 정하고, Colab 전체 실행·assert 통과·출력 수치와 초안을 대조했으며 서지정보를 원출처로 확인했다. |
| 공통 | Anthropic Claude (사용자 표기 Claude Fable 5.2), 2026-11-14–12-04 | 팀이 정한 평가 기준에 따른 공통 채점 코드 작성, CF 원인 분석 셀, 보고서 통합·축약·검토 의견 반영, README | `common_eval.py`, `notebooks/04_evaluate.ipynb`, 보고서 전체(통합), README | 보고서에 따라 지표 정의를 수업 자료와 대조하고, Colab에서 세 결과의 형식 검사·보고서 수치와 출력 파일 일치를 확인했다. validation 겹침·CF 실패 원인·RMSE 수식 등의 의견은 코드·저장 결과를 확인한 뒤 팀이 수정 여부를 결정했다. |
| 저장소 구성 (고우현) | OpenAI Codex (사용자 표기 GPT-6.1 SOL), 2026-11-14–12-04 | 공유 파일 취합·버전 기록, 경로 정비, CSV 복사 셀, README·작업 목록 정비, 공통 채점 로컬 재검사, Drive 최신본·CF 분석 셀 대조, k-means 재실행 파일 반영, 보고서 본인 기여·AI 공개 정비 | `notebooks/` 설정·복사 셀, README, k-means 실행물·검증 기록, 보고서 본인 기여·AI 공개 | Codex가 실행 출력·입출력 hash·CSV 중복본 일치와 기존 공통 채점 결과를 검사했다. 고우현의 k-means Colab 재실행과 나머지 네 notebook을 구분하며, 보고서 작성·검토는 팀 공동 작업으로 기록한다. |

고우현의 Colab 실행과 Codex의 파일 검사를 구분하고, 다른 팀원의 검증은 보고서의 담당자 기록을 따른다. k-means 실행 확인을 다른 notebook의 본인 재실행이나 전체 코드 숙달로 확대하지 않는다. 보고서 검토는 팀 공동 작업이다.

AI가 제시한 사실·참고문헌은 원출처로 확인하며 AI 출력을 근거로 인용하지 않는다. 제출 책임은 팀에 있다. 2026-12-04 README 대조·수정도 고우현의 저장소 관리에 대한 OpenAI Codex 지원에 포함한다.
