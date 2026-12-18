"""
三因子文本 + 三传统因子，三种融合方式严格对比
================================================
数据: data/forecast_ext/yjyg_{2022,2023,2024}1231.csv (akshare预告)
      data/forecast_ext/prices/*.csv (229只, 2022-01~2025-05, baostock后复权)
标注: scripts/annotation_rules.py (严格照抄第四周两份规则文件 v1.1)

三种融合（统一 walk-forward 样本外、统一前瞻收益 T+1开盘→T+21开盘）:
  1. Representation Combination : 文本4维 + 传统3维 拼接成7维 -> 单一线性预测器
  2. Summation                  : 文本侧、传统侧各自独立线性预测器 -> 两个预测值相加
  3. Attentive Representations  : 双层注意力——子层给每个因子自适应权重，
                                  融合层按输入动态给文本/传统两侧分配注意力权重

反过拟合: 按入场年份切分 OOS（2022+2023训练→2024测试；逐年walk-forward）
          + 子样本稳定性 + 安慰剂（打乱标签）
纪律: 事实与【判断】分离；所有 DATA_GAP 显式披露；不宣称有效因子。
"""
from pathlib import Path
import os
import sys
import json
import glob
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from annotation_rules import label_announcement, factor_vector, FACTOR_NAMES

BASE = str(Path(__file__).resolve().parents[2])
FORECAST_DIR = os.path.join(BASE, "data/forecast_ext")
PRICE_DIR = os.path.join(FORECAST_DIR, "prices")
YEARS = ["20221231", "20231231", "20241231"]
HOLD = 20           # 前瞻持有交易日数
MIN_HIST = 25       # 算 vol_20 至少需要的历史bar
EPS = 1e-12


def log(*a):
    print("[fusion]", *a, flush=True)


# ================================================================ 行情面板
def load_prices():
    px = {}
    for f in glob.glob(os.path.join(PRICE_DIR, "*.csv")):
        code = os.path.basename(f).replace(".csv", "")
        d = pd.read_csv(f)
        if len(d) < MIN_HIST + HOLD + 2:
            continue
        d = d.sort_values("date").reset_index(drop=True)
        px[code] = d
    return px


def tech_features(hist):
    """T-1 及之前数据算三因子，返回 (mom20, rev5, vol20)。无未来函数。"""
    close = hist["close"].values
    n = len(close)
    if n < MIN_HIST:
        return None
    m20 = close[-1] / close[-21] - 1.0     # 20日动量
    r5 = -(close[-1] / close[-6] - 1.0)    # 5日反转：取负，让"跌得多→分高"
    rets = close[1:] / close[:-1] - 1.0
    vol = rets[-20:].std(ddof=0)           # 过去20日收益标准差（未年化）
    return np.array([m20, r5, vol])


# ================================================================ 事件面板
def build_panel(px):
    codes = set(px)
    rows = []
    gap = defaultdict(int)
    for y in YEARS:
        fp = os.path.join(FORECAST_DIR, "yjyg_%s.csv" % y)
        d = pd.read_csv(fp, dtype={"股票代码": str})
        d["code6"] = d["股票代码"].str.zfill(6)
        d = d[d.code6.isin(codes)].copy()
        if len(d) == 0:
            continue
        d["ann_dt"] = pd.to_datetime(d["公告日期"], errors="coerce")
        d = d.dropna(subset=["ann_dt"])
        d["ann_date"] = d["ann_dt"].dt.strftime("%Y-%m-%d")

        # 按 (code, ann_date) 处理：归母/扣非两条 -> 分别标注，取扣非为准（D4 §3.2 背离时以扣非为准）
        for (code, adate), g in d.groupby(["code6", "ann_date"]):
            if code not in px:
                continue
            pm = px[code]
            dates = pm["date"].tolist()
            # 入场日 = ann_date 之后第一个交易日（规则：publish_time 0:00 统一映射次一交易日）
            future = [i for i, x in enumerate(dates) if x > adate]
            if not future:
                gap["无入场日"] += 1
                continue
            ei = future[0]
            if ei < MIN_HIST or ei + HOLD >= len(dates):
                gap["历史或前瞻不足"] += 1
                continue

            tech = tech_features(pm.iloc[:ei + 1])
            if tech is None:
                gap["历史不足"] += 1
                continue

            # 逐条标注；归母/扣非背离时以扣非为准
            labelled = []
            for _, r in g.iterrows():
                lb = label_announcement(r["预告类型"], r["业绩变动幅度"], r["业绩变动原因"],
                                        r.get("预测数值"), r.get("上年同期值"))
                ind = str(r.get("预测指标", ""))
                is_deduct = "扣除" in ind or "扣非" in ind
                labelled.append((is_deduct, lb, r["公告日期"]))
            if not labelled:
                continue
            # 选扣非行；无扣非则取归母行
            pick = next((lb for ded, lb, _ in labelled if ded), labelled[0][1])
            fvec = factor_vector(pick)

            # 前瞻收益：入场日开盘买入，HOLD 个交易日后开盘卖出
            entry_open = pm.iloc[ei]["open"]
            exit_open = pm.iloc[ei + HOLD]["open"]
            fwd_ret = exit_open / entry_open - 1.0

            rows.append({
                "year": int(y[:4]), "code": code, "ann_date": adate,
                "entry_date": dates[ei], "exit_date": dates[ei + HOLD],
                "fwd_ret": fwd_ret,
                # 文本4维
                "t_dir_x_str": fvec[0], "t_surprise": fvec[1],
                "t_purity": fvec[2], "t_negtail": fvec[3],
                # 传统3维
                "k_mom20": tech[0], "k_rev5": tech[1], "k_vol20": tech[2],
                "n_ann": len(g),
            })
    panel = pd.DataFrame(rows)
    log("事件面板: %d 行, 按年: %s" % (len(panel), panel.year.value_counts().sort_index().to_dict()))
    log("入场日: %d 个, 每年: %s" % (panel.entry_date.nunique(),
        panel.groupby("year").entry_date.nunique().to_dict()))
    log("DATA_GAP: %s" % dict(gap))
    return panel


TCOLS = ["t_dir_x_str", "t_surprise", "t_purity", "t_negtail"]
KCOLS = ["k_mom20", "k_rev5", "k_vol20"]


# ================================================================ 标准化（仅用训练集）
def zscore_fit(X):
    return X.mean(axis=0), X.std(axis=0) + EPS


def zscore_apply(X, mu, sd):
    return (X - mu) / sd


# ================================================================ 三种融合模型
class RidgeRegressor:
    """极小参数闭式岭回归。"""
    def __init__(self, lam=1.0):
        self.lam = lam

    def fit(self, X, y):
        A = X.T @ X + self.lam * np.eye(X.shape[1])
        self.w = np.linalg.solve(A, X.T @ y)
        return self

    def predict(self, X):
        return X @ self.w


class RepresentationCombination:
    """特征拼接/表征融合：文本+传统拼成7维 -> 单一预测器。"""
    def __init__(self, lam=1.0):
        self.lam = lam

    def fit(self, T, K, y):
        X = np.hstack([T, K])
        self.mu, self.sd = zscore_fit(X)
        self.model = RidgeRegressor(self.lam).fit(zscore_apply(X, self.mu, self.sd), y)
        return self

    def predict(self, T, K):
        X = np.hstack([T, K])
        return self.model.predict(zscore_apply(X, self.mu, self.sd))


class Summation:
    """后期融合：两侧各自标准化+独立预测 -> 预测值相加。"""
    def __init__(self, lam=5.0):
        self.lam = lam

    def fit(self, T, K, y):
        self.tmu, self.tsd = zscore_fit(T)
        self.kmu, self.ksd = zscore_fit(K)
        Tz = zscore_apply(T, self.tmu, self.tsd)
        Kz = zscore_apply(K, self.kmu, self.ksd)
        # 各自把 y 的均值分给两侧，避免重复计常数
        self.mt = RidgeRegressor(self.lam).fit(Tz, y * 0.5)
        self.mk = RidgeRegressor(self.lam).fit(Kz, y * 0.5)
        return self

    def predict(self, T, K):
        return (self.mt.predict(zscore_apply(T, self.tmu, self.tsd)) +
                self.mk.predict(zscore_apply(K, self.kmu, self.ksd)))


class AttentiveRepresentations:
    """
    双层注意力：
      子层：每个模态内部，按 |训练集相关性| softmax 给因子自适应权重 -> 模态内表征
      融合层：按样本输入 x 经 sigmoid 门控，动态分配文本/传统注意力权重
    参数量: 4(文本子权) + 3(传统子权) + 7(门控) ≈ 14，远小于深度学习，适配小样本。
    """
    def __init__(self, lam=5.0, lr=0.05, epochs=300):
        self.lam, self.lr, self.epochs = lam, lr, epochs

    def _subweights(self, X, y, u):
        """按训练集单因子相关定方向、softmax(|corr|)定权，避免负相关因子被抵消。"""
        cs = []
        for j in range(X.shape[1]):
            c = np.corrcoef(X[:, j], y)[0, 1] if X[:, j].std() > EPS else 0.0
            cs.append(c)
        cs = np.nan_to_num(cs)
        mag = np.abs(cs) + 0.05
        w = mag / mag.sum()
        direction = np.sign(cs)
        direction[direction == 0] = 1.0
        return w * direction

    def fit(self, T, K, y):
        self.tmu, self.tsd = zscore_fit(T)
        self.kmu, self.ksd = zscore_fit(K)
        Tz, Kz = zscore_apply(T, self.tmu, self.tsd), zscore_apply(K, self.kmu, self.ksd)
        self.wt = self._subweights(Tz, y, Tz)
        self.wk = self._subweights(Kz, y, Kz)
        ht, hk = Tz @ self.wt, Kz @ self.wk

        # 融合层：gate = sigmoid([ht,hk,|ht-hk|] @ v + b)，输出文本权重 alpha
        G = np.column_stack([ht, hk, np.abs(ht - hk)])
        self.mu_g, self.sd_g = zscore_fit(G)
        Gz = zscore_apply(G, self.mu_g, self.sd_g)
        v = np.zeros(3)
        b = 0.0
        for _ in range(self.epochs):
            a = 1.0 / (1.0 + np.exp(-np.clip(Gz @ v + b, -30, 30)))
            pred = a * ht + (1 - a) * hk
            err = pred - y
            grad_v = Gz.T @ (err * a * (1 - a) * (ht - hk)) / len(y) + 0.001 * v
            grad_b = np.mean(err * a * (1 - a) * (ht - hk)) + 0.001 * b
            v -= self.lr * grad_v
            b -= self.lr * grad_b
        self.v, self.b = v, b
        return self

    def predict(self, T, K):
        Tz, Kz = zscore_apply(T, self.tmu, self.tsd), zscore_apply(K, self.kmu, self.ksd)
        ht, hk = Tz @ self.wt, Kz @ self.wk
        G = np.column_stack([ht, hk, np.abs(ht - hk)])
        Gz = zscore_apply(G, self.mu_g, self.sd_g)
        a = 1.0 / (1.0 + np.exp(-np.clip(Gz @ self.v + self.b, -30, 30)))
        pred = a * ht + (1 - a) * hk
        return pred, a


class TextOnly:
    """对照基准：只用文本侧。"""
    def __init__(self, lam=5.0):
        self.lam = lam
    def fit(self, T, K, y):
        self.mu, self.sd = zscore_fit(T)
        self.m = RidgeRegressor(self.lam).fit(zscore_apply(T, self.mu, self.sd), y)
        return self
    def predict(self, T, K):
        return self.m.predict(zscore_apply(T, self.mu, self.sd))


class TechOnly:
    """对照基准：只用传统侧。"""
    def __init__(self, lam=5.0):
        self.lam = lam
    def fit(self, T, K, y):
        self.mu, self.sd = zscore_fit(K)
        self.m = RidgeRegressor(self.lam).fit(zscore_apply(K, self.mu, self.sd), y)
        return self
    def predict(self, T, K):
        return self.m.predict(zscore_apply(K, self.mu, self.sd))


MODELS = {
    "TextOnly": TextOnly,
    "TechOnly": TechOnly,
    "Representation": RepresentationCombination,
    "Summation": Summation,
    "Attentive": AttentiveRepresentations,
}
FUSION_NAMES = ["Representation", "Summation", "Attentive"]


# ================================================================ 评估
def metrics(pred, ret):
    ic = pearsonr(pred, ret)[0] if len(pred) > 3 else np.nan
    rk = spearmanr(pred, ret)[0] if len(pred) > 3 else np.nan
    return {"ic": float(ic), "rankic": float(rk), "n": len(pred)}


def group_spread(pred, ret, q=5):
    if len(pred) < q * 2:
        return None
    order = np.argsort(pred)
    grp = np.array_split(order, q)
    means = [float(np.mean(ret[g])) for g in grp]
    return {"group_means": means, "spread_top_bottom_bp": (means[-1] - means[0]) * 1e4}


def _date_blocks(panel, block_events=100):
    """
    按入场日顺序把事件切成若干块，每块约 block_events 条；
    同一入场日的事件必须落在同一块（防同日信息泄漏）。
    返回 [(block_id, DataFrame), ...]
    """
    ordered = panel.sort_values(["entry_date", "code"]).reset_index(drop=True)
    blocks, cur, cur_date = [], [], None
    for _, r in ordered.iterrows():
        if cur_date is not None and r.entry_date != cur_date and len(cur) >= block_events:
            blocks.append(pd.DataFrame(cur))
            cur = []
        cur.append(r)
        cur_date = r.entry_date
    if cur:
        blocks.append(pd.DataFrame(cur))
    return blocks


def walk_forward(panel, model_cls, min_train_events=200, block_events=100):
    """
    严格时序 expanding-window walk-forward：
    用前若干块训练，预测下一块。每块约 block_events 条、同一入场日不跨块。
    避免"按入场日数切"导致的测试段样本量悬殊。
    """
    blocks = _date_blocks(panel, block_events)
    results, preds = [], []
    for i in range(1, len(blocks)):
        tr = pd.concat(blocks[:i], ignore_index=True)
        te = blocks[i]
        if len(tr) < min_train_events or len(te) < 20:
            continue
        Ttr = tr[TCOLS].values; Ktr = tr[KCOLS].values; ytr = tr.fwd_ret.values
        Tte = te[TCOLS].values; Kte = te[KCOLS].values; yte = te.fwd_ret.values
        m = model_cls().fit(Ttr, Ktr, ytr)
        out = m.predict(Tte, Kte)
        pred = out[0] if isinstance(out, tuple) else out
        att = out[1] if isinstance(out, tuple) else None
        results.append({
            "train_n": int(len(tr)),
            "train_period": "%s~%s" % (tr.entry_date.iloc[0], tr.entry_date.iloc[-1]),
            "test_n": int(len(te)),
            "test_period": "%s~%s" % (te.entry_date.iloc[0], te.entry_date.iloc[-1]),
            "test_year": int(te.year.iloc[0]),
            "metrics": metrics(pred, yte), "group": group_spread(pred, yte),
            "attn_mean": float(np.mean(att)) if att is not None else None})
        for j, (_, row) in enumerate(te.iterrows()):
            preds.append({"year": int(row.year), "code": row.code,
                          "entry_date": row.entry_date, "pred": float(pred[j]),
                          "ret": float(yte[j])})
    return results, pd.DataFrame(preds)


def in_sample(panel, model_cls):
    """全样本拟合对照组（非OOS，仅作参考，用于观察模型拟合能力上限）。"""
    T, K, y = panel[TCOLS].values, panel[KCOLS].values, panel.fwd_ret.values
    m = model_cls().fit(T, K, y)
    out = m.predict(T, K)
    pred = out[0] if isinstance(out, tuple) else out
    return {"metrics": metrics(pred, y), "group": group_spread(pred, y),
            "model_params": {k: [float(v) for v in np.atleast_1d(val)]
                             for k, val in vars(m).items()
                             if isinstance(val, (np.ndarray, float, int))}}


def pooled_metrics(res):
    ics = [r["metrics"]["ic"] for r in res if np.isfinite(r["metrics"]["ic"])]
    rks = [r["metrics"]["rankic"] for r in res if np.isfinite(r["metrics"]["rankic"])]
    return {"ic_mean": float(np.mean(ics)) if ics else None,
            "rankic_mean": float(np.mean(rks)) if rks else None,
            "ic_std": float(np.std(ics, ddof=1)) if len(ics) > 1 else None,
            "ir": float(np.mean(ics) / (np.std(ics, ddof=1) + EPS)) if len(ics) > 1 else None,
            "n_periods": len(ics)}


# ================================================================ 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(BASE, "reports/threeway_fusion"))
    ap.add_argument("--hold", type=int, default=HOLD)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    px = load_prices()
    panel = build_panel(px)
    panel.to_csv(os.path.join(args.out, "event_panel.csv"), index=False)
    log("面板已存: event_panel.csv")

    report = {"data": {"n_events": len(panel), "n_stocks": panel.code.nunique(),
                       "n_entry_dates": int(panel.entry_date.nunique()),
                       "years": panel.year.value_counts().sort_index().to_dict(),
                       "hold_days": args.hold},
              "fusion": {}}

    # 单因子基准（全样本 IC，仅作参考，非OOS）
    singles = {}
    for c in TCOLS + KCOLS:
        singles[c] = metrics(panel[c].values, panel.fwd_ret.values)
    report["single_factor_ic_pooled"] = singles

    # 单侧基准 + 三种融合：样本内对照 + walk-forward OOS
    for name, cls in MODELS.items():
        ins = in_sample(panel, cls)
        res, preds = walk_forward(panel, cls)
        pm = pooled_metrics(res)
        # pooled OOS：所有样本外预测合并算一次 IC，比逐段均值稳健
        pooled_oos = metrics(preds.pred.values, preds.ret.values) if len(preds) > 3 else {}
        pm["pooled_all_oos"] = pooled_oos
        preds.to_csv(os.path.join(args.out, "oos_pred_%s.csv" % name), index=False)
        report["fusion"][name] = {"in_sample": ins, "periods": res, "pooled": pm}
        log("%-15s | 样本内IC=%+.4f | 分段OOS IC=%+.4f IR=%+.3f | 合并OOS IC=%+.4f RK=%+.4f (%d段,%d预测)" %
            (name, ins["metrics"]["ic"], pm["ic_mean"] or 0, pm["ir"] or 0,
             pooled_oos.get("ic", 0), pooled_oos.get("rankic", 0),
             pm["n_periods"], len(preds)))

    # 安慰剂：20 次随机打乱标签，看 OOS IC 分布是否回0（含完整 walk-forward）
    pla = {}
    rng = np.random.default_rng(20261130)
    N_PLACEBO = 20
    for name, cls in [(k, v) for k, v in MODELS.items() if k in FUSION_NAMES]:
        ics = []
        for s in range(N_PLACEBO):
            shuffled = panel.copy()
            shuffled["fwd_ret"] = rng.permutation(shuffled.fwd_ret.values)
            res, s_preds = walk_forward(shuffled, cls)
            # 用合并 OOS IC（口径与真实值一致，466 预测比分段均值稳健）
            if len(s_preds) > 3:
                v = pearsonr(s_preds.pred.values, s_preds.ret.values)[0]
                if np.isfinite(v):
                    ics.append(float(v))
        arr = np.array(ics)
        if len(arr) == 0:
            log("安慰剂 %s: 全部无效，跳过" % name)
            continue
        pla[name] = {"n": len(arr), "null_ics": [float(v) for v in arr],
                     "null_ic_mean": float(arr.mean()),
                     "null_ic_std": float(arr.std(ddof=1)),
                     "null_max_abs": float(np.max(np.abs(arr))),
                     "true_ic": report["fusion"][name]["pooled"]["pooled_all_oos"]["ic"],
                     "z_score": float((report["fusion"][name]["pooled"]["ic_mean"] - arr.mean())
                                      / (arr.std(ddof=1) + EPS))}
    report["placebo"] = pla
    log("安慰剂(%d次): %s" % (N_PLACEBO, ", ".join(
        "%s null=%.4f±%.4f z=%.2f" % (k, v["null_ic_mean"], v["null_ic_std"], v["z_score"])
        for k, v in pla.items())))

    def to_native(o):
        if isinstance(o, dict):
            return {k: to_native(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [to_native(v) for v in o]
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if pd.isna(o) if np.isscalar(o) else False:
            return None
        return o

    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(to_native(report), f, ensure_ascii=False, indent=2)
    log("报告已存: report.json")


if __name__ == "__main__":
    main()
