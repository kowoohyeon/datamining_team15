"""
common_eval.py  -  SCE331 프로젝트 (MovieLens 100K 영화 추천) 공통 평가 스크립트

세 파트(Item-based CF, k-means, Apriori)가 똑같이 쓰는 파일이다.
  1) 데이터 로딩 / validation 분리 / 결과 CSV 저장 함수  -> 각 파트 notebook 에서 import 해서 쓴다
  2) baseline 생성 (인기도 Top-10, 전체 평균, 영화 평균)
  3) 채점: Precision@10, Recall@10, NDCG@10, RMSE, MAE (5-fold 평균 ± 표준편차)
  4) cold start 분석: train 평점 개수 구간별 Precision@10
  5) 결과 파일 형식 검사

[Colab 에서 쓰는 법]
    import common_eval as ce
    train, test = ce.load_fold("ml-100k", 1)            # fold 1
    ...                                                  # 각자 알고리즘
    ce.save_recs(recs_df, "outputs/recs_cf.csv")         # 열: fold,user,rank,item
    ce.save_preds(preds_df, "outputs/preds_cf.csv")      # 열: fold,user,item,pred
    ce.quick_check("ml-100k", "outputs")                 # 내 결과만 바로 채점

[마지막에 한 번에 채점]
    !python common_eval.py --data ml-100k --results results --out eval_out
    (results 폴더에 세 파트의 recs_*.csv / preds_*.csv 를 모아 둔다)

공통 정의
  - 분할: u{f}.base (train) / u{f}.test (test), f = 1..5
  - 정답(relevant): test 에서 평점 >= 4 인 영화
  - 추천: test 에 나오는 모든 사용자에게 정확히 10편, train 에서 본 영화 제외
  - 추천 지표는 test 에 정답이 1개 이상 있는 사용자만 평균한다
사용 라이브러리: pandas, numpy, matplotlib. 다른 곳의 코드를 가져다 쓰지 않았다.
이 파일은 AI(Claude)의 도움으로 작성했다. 보고서와 README 의 AI-use disclosure 에 적는다.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

SEED = 42
TOP_N = 10
LIKE_THRESHOLD = 4          # 평점 >= 4 를 '좋아함'으로 본다
N_FOLDS = 5
GENRES = ["unknown", "Action", "Adventure", "Animation", "Children", "Comedy", "Crime",
          "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery",
          "Romance", "Sci-Fi", "Thriller", "War", "Western"]


# ----------------------------------------------------------------------------
# 1. 데이터 로딩
# ----------------------------------------------------------------------------
def _read_ratings(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", header=None,
                     names=["user", "item", "rating", "timestamp"])
    return df[["user", "item", "rating"]]


def load_fold(data_dir: str, fold: int):
    """fold(1~5)의 (train, test) DataFrame 을 돌려준다. 열: user, item, rating"""
    train = _read_ratings(os.path.join(data_dir, f"u{fold}.base"))
    test = _read_ratings(os.path.join(data_dir, f"u{fold}.test"))
    return train, test


def load_all_ratings(data_dir: str) -> pd.DataFrame:
    """전체 평점(u.data). 데이터 설명/분포 그림용. 열: user, item, rating"""
    return _read_ratings(os.path.join(data_dir, "u.data"))


def load_items(data_dir: str) -> pd.DataFrame:
    """영화 정보(u.item). 열: item, title, 장르 19개(0/1)"""
    cols = ["item", "title", "release_date", "video_release_date", "imdb_url"] + GENRES
    df = pd.read_csv(os.path.join(data_dir, "u.item"), sep="|", header=None,
                     names=cols, encoding="latin-1")
    return df[["item", "title"] + GENRES]


def make_validation(train: pd.DataFrame, frac: float = 0.1, seed: int = SEED):
    """파라미터 선택용 공통 validation. 사용자별로 평점의 frac(10%)를 seed 42로 뽑는다.
    세 파트 notebook 의 두 줄(groupby("user").sample)과 같은 분할을 돌려준다. test 는 건드리지 않는다.
    train 은 u1.base 를 가공 없이 읽은 그대로여야 같은 분할이 나온다."""
    valid = train.groupby("user").sample(frac=frac, random_state=seed)
    sub_train = train.drop(valid.index)
    return sub_train.reset_index(drop=True), valid.reset_index(drop=True)


# ----------------------------------------------------------------------------
# 2. 추천을 만들 때 쓰는 도우미
# ----------------------------------------------------------------------------
def popular_items(train: pd.DataFrame) -> list:
    """train 평점 개수가 많은 순서의 영화 id 목록 (동률이면 id 가 작은 순)."""
    counts = train.groupby("item").size()
    order = sorted(counts.index, key=lambda i: (-counts[i], i))
    return list(order)


def seen_items(train: pd.DataFrame) -> dict:
    """{user: 그 사용자가 train 에서 평가한 영화 집합}"""
    return train.groupby("user")["item"].apply(set).to_dict()


def fill_top_n(candidates, seen: set, popular: list, n: int = TOP_N):
    """후보 목록(점수 높은 순)에서 본 영화/중복을 빼고 n 편을 만든다.
    모자라면 인기도 순으로 채운다. (추천 목록, 채워진 개수) 를 돌려준다."""
    out, used = [], set(seen)
    for i in candidates:
        if i not in used:
            out.append(i)
            used.add(i)
            if len(out) == n:
                return out, 0
    n_fill = 0
    for i in popular:
        if i not in used:
            out.append(i)
            used.add(i)
            n_fill += 1
            if len(out) == n:
                break
    return out, n_fill


def recs_to_frame(fold: int, user_to_items: dict) -> pd.DataFrame:
    """{user: [영화 10편]} -> 표준 형식 DataFrame(fold,user,rank,item)"""
    rows = [(fold, u, r + 1, i) for u, items in user_to_items.items()
            for r, i in enumerate(items)]
    return pd.DataFrame(rows, columns=["fold", "user", "rank", "item"])


def save_recs(df: pd.DataFrame, path: str):
    """추천 결과 저장. 필수 열: fold,user,rank,item (그 외 열은 그대로 둔다. 예: source)"""
    need = ["fold", "user", "rank", "item"]
    _require_columns(df, need, path)
    extra = [c for c in df.columns if c not in need]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    df[need + extra].sort_values(["fold", "user", "rank"]).to_csv(path, index=False, encoding="utf-8")
    print(f"saved {path} ({len(df)} rows)")


def save_preds(df: pd.DataFrame, path: str):
    """평점 예측 결과 저장. 필수 열: fold,user,item,pred"""
    need = ["fold", "user", "item", "pred"]
    _require_columns(df, need, path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    df[need].sort_values(["fold", "user", "item"]).to_csv(path, index=False, encoding="utf-8")
    print(f"saved {path} ({len(df)} rows)")


def _require_columns(df, need, name):
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: 열이 없다 {missing}. 필요한 열: {need}")


# ----------------------------------------------------------------------------
# 3. baseline
# ----------------------------------------------------------------------------
def make_baselines(data_dir: str, out_dir: str, folds=range(1, N_FOLDS + 1)):
    """baseline 3개를 표준 CSV 로 저장한다.
       recs_popularity.csv  : train 평점 개수가 많은 영화 Top-10 (본 영화 제외)
       preds_globalmean.csv : 모든 예측 = train 전체 평균
       preds_itemmean.csv   : 예측 = 그 영화의 train 평균 (없으면 전체 평균)
    """
    recs, p_global, p_item = [], [], []
    for f in folds:
        train, test = load_fold(data_dir, f)
        pop = popular_items(train)
        seen = seen_items(train)
        user_recs = {u: fill_top_n([], seen.get(u, set()), pop)[0]
                     for u in sorted(test["user"].unique())}
        recs.append(recs_to_frame(f, user_recs))

        mu = train["rating"].mean()
        item_mean = train.groupby("item")["rating"].mean()
        t = test[["user", "item"]].copy()
        t.insert(0, "fold", f)
        g = t.copy()
        g["pred"] = mu
        p_global.append(g)
        m = t.copy()
        m["pred"] = m["item"].map(item_mean).fillna(mu)
        p_item.append(m)
    save_recs(pd.concat(recs), os.path.join(out_dir, "recs_popularity.csv"))
    save_preds(pd.concat(p_global), os.path.join(out_dir, "preds_globalmean.csv"))
    save_preds(pd.concat(p_item), os.path.join(out_dir, "preds_itemmean.csv"))


# ----------------------------------------------------------------------------
# 4. 형식 검사
# ----------------------------------------------------------------------------
def check_recs(recs: pd.DataFrame, data_dir: str, name: str = "recs") -> list:
    """추천 파일이 규칙을 지키는지 검사한다. 문제 목록(문자열)을 돌려준다. 비어 있으면 통과."""
    problems = []
    try:
        _require_columns(recs, ["fold", "user", "rank", "item"], name)
    except ValueError as e:
        return [str(e)]
    n_items = None
    item_path = os.path.join(data_dir, "u.item")
    if os.path.exists(item_path):
        n_items = set(load_items(data_dir)["item"])
    for f in sorted(recs["fold"].unique()):
        if f not in range(1, N_FOLDS + 1):
            problems.append(f"{name}: fold 값이 이상하다 ({f})")
            continue
        train, test = load_fold(data_dir, f)
        r = recs[recs["fold"] == f]
        test_users = set(test["user"].unique())
        rec_users = set(r["user"].unique())
        if test_users - rec_users:
            problems.append(f"{name} fold {f}: 추천이 없는 test 사용자 {len(test_users - rec_users)}명")
        if rec_users - test_users:
            problems.append(f"{name} fold {f}: test 에 없는 사용자 {len(rec_users - test_users)}명 (무시됨)")
        per_user = r.groupby("user").size()
        bad = (per_user != TOP_N).sum()
        if bad:
            problems.append(f"{name} fold {f}: 추천이 정확히 {TOP_N}편이 아닌 사용자 {bad}명")
        if r.duplicated(["user", "item"]).any():
            problems.append(f"{name} fold {f}: 같은 사용자에게 같은 영화를 두 번 추천함")
        if r.duplicated(["user", "rank"]).any() or not r["rank"].between(1, TOP_N).all():
            problems.append(f"{name} fold {f}: rank 는 사용자마다 1~{TOP_N} 이 한 번씩 있어야 한다")
        leak = r.merge(train[["user", "item"]], on=["user", "item"])
        if len(leak):
            problems.append(f"{name} fold {f}: train 에서 이미 본 영화를 추천함 ({len(leak)}건)")
        if n_items is not None and not set(r["item"]).issubset(n_items):
            problems.append(f"{name} fold {f}: 존재하지 않는 영화 id 가 있다")
    missing_folds = set(range(1, N_FOLDS + 1)) - set(recs["fold"].unique())
    if missing_folds:
        problems.append(f"{name}: 빠진 fold {sorted(missing_folds)}")
    return problems


def check_preds(preds: pd.DataFrame, data_dir: str, name: str = "preds") -> list:
    problems = []
    try:
        _require_columns(preds, ["fold", "user", "item", "pred"], name)
    except ValueError as e:
        return [str(e)]
    if preds["pred"].isna().any():
        problems.append(f"{name}: 예측값이 비어 있는 행 {int(preds['pred'].isna().sum())}개")
    if not preds["pred"].dropna().between(1, 5).all():
        problems.append(f"{name}: 예측값이 1~5 범위를 벗어난 행이 있다 (clip 필요)")
    for f in sorted(preds["fold"].unique()):
        if f not in range(1, N_FOLDS + 1):
            problems.append(f"{name}: fold 값이 이상하다 ({f})")
            continue
        _, test = load_fold(data_dir, f)
        p = preds[preds["fold"] == f]
        if p.duplicated(["user", "item"]).any():
            problems.append(f"{name} fold {f}: (user,item) 중복 행이 있다")
        merged = test.merge(p, on=["user", "item"], how="left")
        miss = int(merged["pred"].isna().sum())
        if miss:
            problems.append(f"{name} fold {f}: test 행 중 예측이 없는 행 {miss}개")
    missing_folds = set(range(1, N_FOLDS + 1)) - set(preds["fold"].unique())
    if missing_folds:
        problems.append(f"{name}: 빠진 fold {sorted(missing_folds)}")
    return problems


# ----------------------------------------------------------------------------
# 5. 지표
# ----------------------------------------------------------------------------
def ranking_metrics_per_user(recs_fold: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """한 fold 의 사용자별 Precision@10, Recall@10, NDCG@10.
    test 에 정답(평점>=4)이 없는 사용자는 결과에서 빠진다."""
    relevant = (test[test["rating"] >= LIKE_THRESHOLD]
                .groupby("user")["item"].apply(set).to_dict())
    discounts = 1.0 / np.log2(np.arange(2, TOP_N + 2))       # rank 1..10
    rec_lists = (recs_fold.sort_values(["user", "rank"])
                 .groupby("user")["item"].apply(list).to_dict())
    rows = []
    for u, rel in relevant.items():
        items = rec_lists.get(u, [])[:TOP_N]
        hits = np.array([1.0 if i in rel else 0.0 for i in items])
        hits = np.pad(hits, (0, TOP_N - len(hits)))
        n_hit = hits.sum()
        dcg = float((hits * discounts).sum())
        idcg = float(discounts[:min(len(rel), TOP_N)].sum())
        rows.append((u, n_hit / TOP_N, n_hit / len(rel), dcg / idcg))
    return pd.DataFrame(rows, columns=["user", "precision", "recall", "ndcg"])


def rating_metrics(preds_fold: pd.DataFrame, test: pd.DataFrame):
    """한 fold 의 (RMSE, MAE). test 의 모든 행에 대해 계산한다."""
    m = test.merge(preds_fold[["user", "item", "pred"]], on=["user", "item"], how="inner")
    err = m["pred"].to_numpy(dtype=float) - m["rating"].to_numpy(dtype=float)
    return float(np.sqrt(np.mean(err ** 2))), float(np.mean(np.abs(err)))


def activity_groups(train: pd.DataFrame, test_users) -> pd.Series:
    """cold start 분석용. test 사용자를 train 평점 개수 기준 3등분한다 (few / medium / many)."""
    counts = train.groupby("user").size().reindex(list(test_users)).fillna(0)
    q1, q2 = counts.quantile([1 / 3, 2 / 3])
    return counts.apply(lambda c: "few" if c <= q1 else ("medium" if c <= q2 else "many"))


def evaluate_method(data_dir: str, recs: pd.DataFrame | None, preds: pd.DataFrame | None,
                    n_total_items: int | None = None):
    """한 방법의 fold 별 지표 표와 cold start 표를 돌려준다."""
    fold_rows, group_rows = [], []
    for f in range(1, N_FOLDS + 1):
        train, test = load_fold(data_dir, f)
        row = {"fold": f}
        if recs is not None and (recs["fold"] == f).any():
            r = recs[(recs["fold"] == f) & (recs["user"].isin(test["user"].unique()))]
            pu = ranking_metrics_per_user(r, test)
            row.update(precision=pu["precision"].mean(), recall=pu["recall"].mean(),
                       ndcg=pu["ndcg"].mean(), n_users=len(pu))
            if n_total_items:
                row["coverage"] = r["item"].nunique() / n_total_items
            if "source" in r.columns:
                row["rule_share"] = float((r["source"] == "rule").mean())
                row["rule_user_share"] = float(
                    r.assign(is_rule=r["source"] == "rule").groupby("user")["is_rule"].any().mean())
            grp = activity_groups(train, pu["user"])
            g = pu.assign(group=pu["user"].map(grp)).groupby("group")[["precision", "recall", "ndcg"]].mean()
            for name, vals in g.iterrows():
                group_rows.append({"fold": f, "group": name, **vals.to_dict()})
        if preds is not None and (preds["fold"] == f).any():
            rmse, mae = rating_metrics(preds[preds["fold"] == f], test)
            row.update(rmse=rmse, mae=mae)
        if len(row) > 1:
            fold_rows.append(row)
    return pd.DataFrame(fold_rows), pd.DataFrame(group_rows)


def _mean_std(df: pd.DataFrame, cols) -> dict:
    out = {}
    for c in cols:
        if c in df.columns and df[c].notna().any():
            out[f"{c}_mean"] = df[c].mean()
            out[f"{c}_std"] = df[c].std(ddof=1) if df[c].notna().sum() > 1 else 0.0
    return out


# ----------------------------------------------------------------------------
# 6. 전체 채점
# ----------------------------------------------------------------------------
METRICS = ["precision", "recall", "ndcg", "rmse", "mae", "coverage", "rule_share", "rule_user_share"]
BASELINES = ["popularity", "globalmean", "itemmean"]


def evaluate_all(data_dir: str, results_dir: str, out_dir: str | None = None,
                 strict: bool = True, make_plots: bool = True):
    """results_dir 의 모든 recs_*.csv / preds_*.csv 를 채점한다.
    out_dir 을 주면 표(csv)와 그림(png)을 저장한다. (요약 표, fold 별 표, cold start 표)를 돌려준다."""
    methods = {}
    for path in sorted(glob.glob(os.path.join(results_dir, "**", "recs_*.csv"), recursive=True)):
        name = os.path.basename(path)[len("recs_"):-len(".csv")]
        methods.setdefault(name, {})["recs"] = path
    for path in sorted(glob.glob(os.path.join(results_dir, "**", "preds_*.csv"), recursive=True)):
        name = os.path.basename(path)[len("preds_"):-len(".csv")]
        methods.setdefault(name, {})["preds"] = path
    if not methods:
        raise FileNotFoundError(f"{results_dir} 에 recs_*.csv / preds_*.csv 가 없다")

    n_total_items = None
    if os.path.exists(os.path.join(data_dir, "u.item")):
        n_total_items = len(load_items(data_dir))

    all_problems, summary, per_fold, cold = [], [], [], []
    for name, files in methods.items():
        recs = pd.read_csv(files["recs"]) if "recs" in files else None
        preds = pd.read_csv(files["preds"]) if "preds" in files else None
        problems = []
        if recs is not None:
            problems += check_recs(recs, data_dir, f"recs_{name}")
        if preds is not None:
            problems += check_preds(preds, data_dir, f"preds_{name}")
        hard = [p for p in problems if "무시됨" not in p]
        for p in problems:
            print("  [형식 문제]", p)
        all_problems += hard
        if hard and strict:
            continue
        folds, groups = evaluate_method(data_dir, recs, preds, n_total_items)
        folds.insert(0, "method", name)
        per_fold.append(folds)
        if len(groups):
            groups.insert(0, "method", name)
            cold.append(groups)
        row = {"method": name, "type": "baseline" if name in BASELINES else "algorithm",
               "n_folds": len(folds)}
        row.update(_mean_std(folds, METRICS))
        if "n_users" in folds.columns:
            row["n_users_mean"] = folds["n_users"].mean()
        summary.append(row)

    if all_problems and strict:
        print("\n형식 문제가 있는 파일은 채점에서 제외했다. 고친 뒤 다시 실행한다. "
              "(그래도 채점하려면 --no-strict)")
    if not summary:
        raise RuntimeError("채점할 수 있는 파일이 없다")

    summary = pd.DataFrame(summary).sort_values(["type", "method"], ascending=[False, True])
    per_fold = pd.concat(per_fold, ignore_index=True)
    cold = pd.concat(cold, ignore_index=True) if cold else pd.DataFrame()
    cold_summary = pd.DataFrame()
    if len(cold):
        cold_summary = (cold.groupby(["method", "group"])[["precision", "recall", "ndcg"]]
                        .agg(["mean", "std"]))
        cold_summary.columns = [f"{a}_{b}" for a, b in cold_summary.columns]
        cold_summary = cold_summary.reset_index()

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    show = [c for c in ["method", "precision_mean", "recall_mean", "ndcg_mean", "rmse_mean",
                        "mae_mean", "coverage_mean"] if c in summary.columns]
    print("\n=== 5-fold 평균 ===")
    print(summary[show].round(4).to_string(index=False))

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        summary.round(4).to_csv(os.path.join(out_dir, "tab_final_summary.csv"), index=False)
        per_fold.round(4).to_csv(os.path.join(out_dir, "tab_final_per_fold.csv"), index=False)
        _report_table(summary).to_csv(os.path.join(out_dir, "tab_final_report.csv"), index=False)
        if len(cold_summary):
            cold_summary.round(4).to_csv(os.path.join(out_dir, "tab_coldstart.csv"), index=False)
        if make_plots:
            _plot_all(summary, cold_summary, out_dir)
        print(f"\n표와 그림을 {out_dir}/ 에 저장했다")
    return summary, per_fold, cold_summary


def _report_table(summary: pd.DataFrame) -> pd.DataFrame:
    """보고서에 바로 넣을 수 있는 '평균 ± 표준편차' 표."""
    labels = {"precision": "Precision@10", "recall": "Recall@10", "ndcg": "NDCG@10",
              "rmse": "RMSE", "mae": "MAE", "coverage": "Catalog coverage"}
    out = pd.DataFrame({"Method": summary["method"]})
    for key, label in labels.items():
        if f"{key}_mean" in summary.columns:
            out[label] = [("-" if pd.isna(m) else f"{m:.3f} ± {s:.3f}")
                          for m, s in zip(summary[f"{key}_mean"], summary[f"{key}_std"])]
    return out


def _plot_all(summary: pd.DataFrame, cold_summary: pd.DataFrame, out_dir: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rk = summary.dropna(subset=["precision_mean"]) if "precision_mean" in summary.columns else pd.DataFrame()
    if len(rk):
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
        for ax, (key, label) in zip(axes, [("precision", "Precision@10"), ("recall", "Recall@10"),
                                           ("ndcg", "NDCG@10")]):
            ax.bar(rk["method"], rk[f"{key}_mean"], yerr=rk[f"{key}_std"], capsize=4,
                   color=["#9aa0a6" if t == "baseline" else "#3b6fb6" for t in rk["type"]])
            ax.set_title(label)
            ax.set_ylabel(label)
            ax.tick_params(axis="x", rotation=20)
        fig.suptitle("Top-10 recommendation quality (5-fold mean, error bar = std; gray = baseline)")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig_final_ranking.png"), dpi=200)
        plt.close(fig)

    rt = summary.dropna(subset=["rmse_mean"]) if "rmse_mean" in summary.columns else pd.DataFrame()
    if len(rt):
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        ax.bar(rt["method"], rt["rmse_mean"], yerr=rt["rmse_std"], capsize=4,
               color=["#9aa0a6" if t == "baseline" else "#3b6fb6" for t in rt["type"]])
        ax.set_ylabel("RMSE (lower is better)")
        ax.set_title("Rating prediction error (5-fold mean)")
        ax.set_ylim(bottom=max(0, rt["rmse_mean"].min() - 0.15))
        ax.tick_params(axis="x", rotation=20)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig_final_rmse.png"), dpi=200)
        plt.close(fig)

    if len(cold_summary):
        groups = ["few", "medium", "many"]
        names = list(cold_summary["method"].unique())
        width = 0.8 / len(names)
        fig, ax = plt.subplots(figsize=(7, 3.8))
        for k, name in enumerate(names):
            d = cold_summary[cold_summary["method"] == name].set_index("group").reindex(groups)
            ax.bar(np.arange(3) + k * width, d["precision_mean"], width, yerr=d["precision_std"],
                   capsize=3, label=name)
        ax.set_xticks(np.arange(3) + width * (len(names) - 1) / 2)
        ax.set_xticklabels(["few ratings", "medium", "many ratings"])
        ax.set_xlabel("User group by number of training ratings (terciles)")
        ax.set_ylabel("Precision@10")
        ax.set_title("Cold-start analysis: Precision@10 by user activity")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig_coldstart.png"), dpi=200)
        plt.close(fig)


def quick_check(data_dir: str, results_dir: str):
    """작업 중에 내 결과만 빠르게 채점해 본다 (파일 저장 없음)."""
    return evaluate_all(data_dir, results_dir, out_dir=None, strict=False, make_plots=False)[0]


# ----------------------------------------------------------------------------
# 7. 명령줄 실행
# ----------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="SCE331 공통 평가 스크립트")
    ap.add_argument("--data", required=True, help="ml-100k 폴더 경로")
    ap.add_argument("--results", required=True, help="recs_*.csv / preds_*.csv 가 있는 폴더")
    ap.add_argument("--out", default="eval_out", help="표와 그림을 저장할 폴더")
    ap.add_argument("--no-baselines", action="store_true", help="baseline 을 새로 만들지 않는다")
    ap.add_argument("--no-strict", action="store_true", help="형식 문제가 있어도 채점한다")
    args = ap.parse_args(argv)

    if not args.no_baselines:
        make_baselines(args.data, args.results)
    evaluate_all(args.data, args.results, args.out, strict=not args.no_strict)


if __name__ == "__main__":
    sys.exit(main())
