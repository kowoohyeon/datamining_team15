# MovieLens 100K 영화 추천 — Team 15

팀 프로젝트 저장소의 폴더와 파일 틀을 준비한다. 현재 notebook 5개, common_eval.py와 requirements.txt는 자리표시용이며 실제 코드·실험 결과·환경 명세는 아직 포함하지 않는다.

## Repository layout

```text
.
├─ README.md
├─ requirements.txt
├─ Team15_Report.pdf          # 최종 보고서 PDF를 추후 배치한다(현재 미포함).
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

빈 폴더의 .gitkeep은 Git에 폴더를 보관하기 위한 자리표시 파일이다. eval_out/은 results/와 나란한 최상위 폴더이다.

## Data

MovieLens 100K 원본은 https://grouplens.org/datasets/movielens/100k/ 에서 접근한다. 원본 데이터와 ml-100k.zip은 저장소에 포함하지 않는다. 데이터 이용 조건은 제공자의 원문을 따른다. 다운로드·전처리 절차는 실제 notebook을 받은 뒤 명시한다.

## Environment and reproduction

실제 실행된 팀 notebook, 검증한 library 버전, 실행 순서·경로, seed, 주요 결과·표·그림 재현 절차는 팀 파일을 받은 뒤 작성한다. 현재 준비본을 재현 검증이 완료된 제출물로 취급하지 않는다.

## Team and references

팀원별 이름·학번·실제 기여, 참고자료와 외부 코드의 출처·license를 최종 자료에 맞춰 작성한다.

## AI-use disclosure

2026-11-22(KST)에 고우현은 OpenAI의 Codex를 사용하여 저장소 구조와 자리표시 파일을 준비한다. 사용자가 제공한 모델 표기는 GPT-6.1 SOL이며 정확한 배포 ID·빌드는 별도로 확인하지 못한다. 영향 파일은 README.md, .gitignore, requirements.txt, common_eval.py 및 notebooks/의 자리표시용 notebook 5개이다. Codex는 요청한 경로와 생성 파일 목록, notebook JSON 구조 및 원본 데이터 미포함 여부를 점검한다. 실제 팀 코드의 실행·통합 실험·사람의 최종 재현 검증은 이번 구조 준비 작업에서 수행하지 않는다. 실제 팀 파일을 통합할 때 각 파트의 AI 사용 내역과 보고서 통합·공통 채점의 AI 사용 내역을 보고서와 일치하게 추가한다.
