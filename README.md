# MovieLens 100K 영화 추천: Item-based CF, k-means, Apriori의 비교

SCE331 Data Mining 팀 프로젝트 (주제 1-A Movie Recommendation)

- **팀:** 15
- **팀원:** 이성호 (202220698) – 파트 A Item-based CF / 고우현 (202020788) – 파트 B k-means / 양기찬 (202220782) – 파트 C Apriori
- **보고서:** `Team15_Report.pdf` (제출 commit: `[전체 commit hash]`)

저장소: [https://github.com/kowoohyeon/datamining_team15](https://github.com/kowoohyeon/datamining_team15)

2026-11-28(KST)에 공유 Drive 업데이트와 고우현의 실행 파일을 반영했다. 최신 공유 `merged/Team15_Report.docx`에서 고우현 기여·보고서 공동 작업 표기·파트 B AI 행·저장소 구성 AI 행을 수정하고 클라우드 재다운로드로 반영을 확인했다. `Team15_Report.pdf`는 수정된 공유 DOCX를 Google 문서에서 내보낸 9쪽 PDF이다. 다른 본문·그림·참고문헌과 다른 팀원의 AI 행은 보존했다. 최종 hash·발표 분담 표기·팀 전체 서식 최종 검토는 남아 있다. `Z_final_submission/`은 앞선 수집 시점에 비어 있었다.

2026-11-28 고우현이 제공한 k-means 실행 notebook·outputs·results를 대조하여 설정부터 CSV 복사까지 9개 코드 셀의 순차 실행, 오류 없음, 5-fold PASS를 확인했다. 고우현은 새 Colab 창에서 안내대로 실행했다고 답했다. 백엔드 초기화 여부는 파일만으로 독립 확인하지 않는다. 나머지 네 notebook의 경로 변경본 전체 실행·사람의 검토는 아직 확인되지 않았다. 파일 이동과 경로 수정은 실험 방법·파라미터 변경을 포함하지 않는다. 원본 출처·hash·변경 범위는 `eval_out/repository_import_manifest.json`에 기록한다.

## Overview

MovieLens 100K(사용자 943명, 영화 1,682편, 평점 100,000개)로 사용자별 Top-10 영화 추천과 평점 예측을 수행하고, 수업에서 배운 세 알고리즘을 같은 5-fold 분할과 같은 채점 코드로 비교한다.

| 알고리즘 | 수업 근거 | 하는 일 | 파라미터 (선택값) |
| :---- | :---- | :---- | :---- |
| Item-based CF | 추천 시스템 (DM\_09-Recom1) | 영화 간 centered cosine 유사도 → 이웃 k편의 가중평균으로 평점 예측 → 예측 평점 순 Top-10 | 이웃 수 k \= 20 |
| k-means | Clustering (DM\_05) | 19차원 장르 선호 벡터로 사용자를 K개 그룹으로 묶음 → 그룹 평균 평점 순 Top-10, 그룹 평균으로 평점 예측 | 군집 수 K \= 2 |
| Apriori | Frequent Itemsets & Association Rules (DM\_03) | 장바구니 \= 사용자가 4점 이상 준 영화 → 규칙 X → Y → confidence 순 Top-10 (평점 예측 없음) | min\_support \= 0.03, min\_confidence \= 0.5 |

Baseline은 인기도 Top-10, 전체 평균 예측, 영화 평균 예측이다.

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


보관된 실행 환경의 주의점: CF notebook의 버전 출력은 위 통합 환경과 같지만, `outputs/cf/requirements_cf.txt`와 `outputs/cf/tab_cf_environment.csv`는 Python 3.13.5·NumPy 2.3.5·Matplotlib 3.10.8의 별도 실행을 기록한다. 해당 원본 파일을 임의로 고쳐 쓰지 않았다. 최종 재실행 뒤 실제 환경 기록과 보고서를 맞춰야 한다.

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

- 결측치, 중복 평점, 범위 밖 평점이 없어 cleaning은 하지 않았다.
- 분할은 제공된 5-fold 파일을 그대로 쓴다. 학습과 모든 변환은 각 fold의 train으로만 한다.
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

재실행 전 저장된 결과와 원본 hash는 `eval_out/repository_import_manifest.json`의 수집 기록으로 대조한다. `outputs/data_overview/fig_pipeline_ko.png`는 공통 폴더에서 제공된 pipeline 그림이며, data_overview notebook이 생성한 그림으로 표시하지 않는다.

11월 28일 k-means의 입력 파일 13개와 기록된 출력 10개의 SHA256을 검사했다. `outputs/kmeans/`와 `results/`의 추천 38,310행·예측 100,000행은 서로 같고 이전 결과와도 바이트가 같다. K=2, 군집 표·profile·그림은 그대로이며 실행 시각과 시간 열만 갱신됐다. 기존 공통 성능 표·그림은 입력 CSV가 같으므로 이번 반영에서 다시 계산하지 않았다. 실행 검증 범위는 `eval_out/kmeans_colab_verification_20261128.json`을 따른다.

## Evaluation

- **Top-10 지표:** Precision@10, Recall@10, NDCG@10. 정답은 test에서 4점 이상 준 영화이며, 정답이 1편 이상인 사용자만 평균한다.
- **평점 예측 지표:** RMSE, MAE (test의 모든 평점).
- 모든 지표는 fold별로 계산해 5개 fold의 평균 ± 표준편차로 보고한다. 해당하지 않는 지표는 N/A이다.
- **Cold start 분석:** test 사용자를 train 평점 수로 3등분해 그룹별 Precision@10을 비교한다.

2026-11-22(KST)에 Codex가 제공된 공통 채점 모듈과 CSV로 로컬 strict 검사를 수행했다. baseline을 재생성하고 결과 CSV 8개·최종 표 CSV 4개를 비교해 1e-12 허용 오차 안에서 일치함을 확인했다. 이는 제공된 CSV의 공통 평가 재검사이며, 경로 수정본 notebook 전체를 사람이 새 Colab에서 재실행한 검증을 대신하지 않는다.

## Main results (5-fold 평균 ± 표준편차)

| 방법 | Precision@10 | Recall@10 | NDCG@10 | RMSE | MAE |
| :---- | :---- | :---- | :---- | :---- | :---- |
| 인기도 Top-10 (baseline) | 0.157 ± 0.037 | 0.136 ± 0.011 | 0.198 ± 0.033 | N/A | N/A |
| 전체 평균 예측 (baseline) | N/A | N/A | N/A | 1.126 ± 0.017 | 0.945 ± 0.015 |
| 영화 평균 예측 (baseline) | N/A | N/A | N/A | 1.025 ± 0.007 | 0.817 ± 0.007 |
| Item-based CF | 0.002 ± 0.004 | 0.001 ± 0.001 | 0.002 ± 0.002 | **0.970 ± 0.010** | **0.765 ± 0.008** |
| k-means | 0.059 ± 0.014 | 0.037 ± 0.004 | 0.063 ± 0.012 | 1.034 ± 0.008 | 0.824 ± 0.008 |
| Apriori | **0.222 ± 0.050** | **0.178 ± 0.015** | **0.287 ± 0.044** | N/A | N/A |

- 평점 예측은 Item-based CF가, Top-10 추천은 Apriori가 가장 좋았다. Apriori만 인기도 baseline을 다섯 fold 모두에서 넘었다.
- 최신 보고서 5.2절과 `eval_out/tab_cf_rec_analysis.csv`는 CF 추천의 약 65–85%가 train 평점이 모두 5점이어서 중심화 벡터가 0이고, 유사도 이웃 없이 영화 평균 5점으로 예측된 영화임을 설명한다. 단순히 평점 수가 적다는 설명에서 원인을 더 구체화했다.
- 표와 그림: `eval_out/tab_final_report.csv`, `eval_out/fig_final_ranking.png`, `eval_out/fig_final_rmse.png`, `eval_out/fig_coldstart.png`

## References and external code

- 데이터: GroupLens MovieLens 100K \[위 Data 절\], Harper & Konstan (2015)
- 수업 슬라이드: S. Lee, SCE331 Data Mining (DM\_03 Association Rules, DM\_05 Clustering, DM\_09 Recommender Systems), Ajou University, 2026
- 라이브러리: scikit-learn `KMeans`, `silhouette_score` (k-means), mlxtend `apriori`, `association_rules` (Apriori; S. Raschka, JOSS 2018), NumPy, pandas, Matplotlib
- Item-based CF의 유사도·예측·추천, k-means의 장르 벡터·그룹 추천, Apriori의 추천기와 선택 규칙, 공통 채점 코드는 팀이 작성했다(AI 도움, 아래 참고). 외부 repository에서 복사한 코드는 없다.
- 전체 참고문헌은 보고서의 References에 있다.

## AI-use statement

아래 파트 A·C·공통 내역은 공유 통합 보고서에 기재된 도구·기간·작업을 옮긴 것이다. 모델의 정확한 배포 ID·빌드를 독립적으로 확인한 것으로 해석하지 않는다.

| 사용자 | 도구·모델, 기간 | 도움받은 작업 | 영향 받은 파일·섹션 | 검증·수정 방법 |
| :---- | :---- | :---- | :---- | :---- |
| 파트 A (이성호) | OpenAI ChatGPT (사용자 표기 GPT-6), 2026-11-14–21 | 요구사항 정리, CF 구현 초안, 점검 코드, 보고서 초안·교정 | `notebooks/01_cf.ipynb`, 보고서 3.1·5.2 | 공유 보고서는 Colab 실행·CSV PASS·보고서 수치 대조를 기록한다. |
| 파트 B (고우현) | OpenAI Codex (모델 표기 GPT-6.1 SOL, 사용자 제공 정보; 정확한 배포 ID·빌드 미확인), 2026-11-19–22 및 28 | 명세 분석, k-means 설계·코드·개인 보고서·README 작성, 출처·실행물 검토, 코드 학습 문답, 11월 28일 Colab 준비·실행물 검증 지원, 본인 기여·AI 공개 갱신 | `notebooks/02_kmeans.ipynb`, `outputs/kmeans/`, `results/recs_kmeans.csv`, `results/preds_kmeans.csv`, 개인 초안, 보고서 본인 파트·AI 공개 | 고우현은 Colab 실행·결과 보관과 15개 실제 문답에 참여했고, 11월 28일 새 Colab 창에서 안내대로 실행했다고 답했다. Codex는 9개 코드 셀의 실행 출력, 원자료·입출력 hash·CSV 및 기존 가상 경계 사례를 검사했다. 백엔드 초기화의 독립 확인·전체 코드 숙달·독립 작성을 주장하지 않는다. |
| 파트 C (양기찬) | Anthropic Claude (사용자 표기 Claude Opus 5.5), 2026-11-14–21 | Apriori 초안, 선택 규칙·interest 실험 제안, 초안 수정, 참고문헌 서지 | `notebooks/03_apriori.ipynb`, 보고서 3.3·5.4 | 공유 보고서는 Colab 전체 실행·assert·출력 수치·서지 확인을 기록한다. |
| 공통 | Anthropic Claude (사용자 표기 Claude Fable 5.2, Claude Opus 5.5), 2026-11-14–22 | 주제·알고리즘 검토, 작업 가이드, 공통 채점 코드, 보고서 통합·README | `common_eval.py`, `notebooks/04_evaluate.ipynb`, 보고서·README | 공유 보고서는 채점 독립 재실행과 초안·CSV 수치 대조 및 팀원 검토를 기록한다. |
| 저장소 구성 (고우현) | OpenAI Codex (사용자 제공 모델 표기 GPT-6.1 SOL; 정확한 배포 ID·빌드 미확인), 2026-11-22 및 28 | 공유 파일 취합·버전 기록, 경로 정비, CSV 복사 셀, README·작업 목록 정비, 공통 채점 로컬 재검사, 11월 28일 Drive 업데이트 대조·DOCX의 PDF 내보내기·CF 분석 셀 대조·k-means 재실행 파일 반영·보고서 본인 기여/AI 공개 정비 | `notebooks/` 설정 셀·복사 셀·안내, README, 공동 보고서 DOCX 수정본의 본인 기여·AI 공개, 파일 배치, import manifest, `eval_out/kmeans_colab_verification_20261128.json` | Codex가 원본·대상 hash, notebook 형식·9개 기존 코드 셀과 새 출력 보존, CSV 중복본 일치와 기존 공통 채점 결과를 검사했다. k-means만 이번 사람 실행 파일을 확인했고 나머지 네 notebook의 사람 전체 재실행은 미확인이다. 보고서 최종화는 팀 공동 작업으로 남는다. |

현재 PDF는 2026-11-28에 고우현의 기여·AI 공개를 반영한 공유 DOCX에서 내보낸 것이다. 저장소 구성의 AI 사용과 사람/Codex의 검증 구분은 README와 맞췄다. 최종 commit hash·발표 분담과 팀 전체 최종 서식 확인은 남아 있다. k-means의 이번 실행 확인을 다른 팀 notebook의 재실행이나 팀 보고서 최종 승인으로 확대하지 않는다. AI 출력을 사실의 근거로 인용하지 않으며 제출 책임은 팀에 있다.

2026-11-28 Google Drive 데스크톱 동기화 파일에 준비한 네 곳의 수정을 반영했다. 같은 파일 ID의 클라우드 DOCX를 다시 내려받아 수정본과 SHA256이 일치함을 확인했고, 9쪽 PDF의 기여 문구·AI 표·GitHub 절이 잘리지 않는지 확인했다. 본인 기여/AI 공개 항목 B-2는 완료이며, 팀 전체 AI 확인·서식 최종화 T-5는 부분 완료로 유지한다.
