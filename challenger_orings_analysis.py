# -*- coding: utf-8 -*-
"""
挑战者号 O 型环与发射温度：完整数据分析脚本
=============================================
数据：challenger_orings.csv（挑战者号之前 23 次飞行）
     flight_order  发射顺序（1–23）
     temp_F        发射时环境温度（华氏度）
     damage        该次飞行中出现热损伤的 O 型环个数（0/1/2）

流程：描述统计 → 分组比较 → Fisher 精确检验 → Logistic 回归
      → 留一交叉验证与 AUC → 子集敏感性分析 → 蒙特卡洛功效模拟
输出：屏幕打印全部结果；图表保存到同目录「图表」文件夹

运行：python challenger_orings_analysis.py
依赖：pandas、numpy、scipy、statsmodels、matplotlib

注：bootstrap 区间与功效模拟依赖随机种子（SEED = 20261217），
    与报告正文中的对应数值可能在小数第二位相差 ±0.01，属正常抽样波动。
"""

import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.join(HERE, "图表")
os.makedirs(FIGDIR, exist_ok=True)
SEED = 20261217

# ---------------- 中文字体 ----------------
for f in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]:
    if any(f in x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [f]
        break
plt.rcParams["axes.unicode_minus"] = False


def title(s):
    print("\n" + "=" * 64 + "\n" + s + "\n" + "=" * 64)


# ============================================================
# 1. 读取数据与基本检查
# ============================================================
title("1. 数据概况")
df = pd.read_csv(os.path.join(HERE, "challenger_orings.csv"), encoding="utf-8-sig")
df["fail"] = (df["damage"] > 0).astype(int)      # 损伤个数 > 0 记为失效

n = len(df)
n_fail = int(df.fail.sum())
print(f"样本量 n = {n}，失效飞行 {n_fail} 次，累计受损 O 型环 {int(df.damage.sum())} 个")
print(f"温度范围 {df.temp_F.min():.0f}–{df.temp_F.max():.0f}°F，"
      f"均值 {df.temp_F.mean():.1f}°F，标准差 {df.temp_F.std(ddof=1):.1f}°F")
assert n == 23 and df.damage.isin([0, 1, 2]).all(), "数据口径与预期不符，请检查 CSV"

# ============================================================
# 2. 描述统计：按失效状态分组
# ============================================================
title("2. 描述统计（按失效状态分组）")
desc = df.groupby("fail")["temp_F"].agg(["count", "mean", "median", "std", "min", "max"])
desc.index = ["未失效", "失效"]
desc.columns = ["n", "均值", "中位数", "标准差", "最小", "最大"]
print(desc.round(2).to_string())
print("\n受损个数分布：", df.damage.value_counts().sort_index().to_dict())
print(f"失效组与未失效组平均温度相差 {desc.loc['未失效', '均值'] - desc.loc['失效', '均值']:.1f}°F")

# ============================================================
# 3. 分组失效率
# ============================================================
title("3. 分温度区间的失效率")
bins = [-np.inf, 65, 70, 75, np.inf]
labels = ["<65", "65-69", "70-74", "≥75"]
df["bin"] = pd.cut(df.temp_F, bins, labels=labels, right=False)
grp = df.groupby("bin")["fail"].agg(n="size", 失效="sum", 失效率="mean")
grp["失效率"] = (grp["失效率"] * 100).round(1)
print(grp.to_string())

# ============================================================
# 4. 2×2 列联表：Fisher 精确检验
# ============================================================
title("4. 列联表与 Fisher 精确检验（以 65°F 为界）")
cold = df.temp_F < 65
tab = pd.crosstab(cold, df.fail).reindex(index=[True, False], columns=[1, 0]).fillna(0).astype(int)
a, b = int(tab.loc[True, 1]), int(tab.loc[True, 0])      # 低温：失效 / 未失效
c, d = int(tab.loc[False, 1]), int(tab.loc[False, 0])    # 高温：失效 / 未失效
print(f"{'':8s}{'失效':>6s}{'未失效':>8s}")
print(f"{'<65°F':8s}{a:>6d}{b:>8d}")
print(f"{'≥65°F':8s}{c:>6d}{d:>8d}")

or_f, p_f = stats.fisher_exact([[a, b], [c, d]])
chi2, p_chi, _, _ = stats.chi2_contingency([[a, b], [c, d]], correction=True)
print(f"\nFisher 精确检验 p = {p_f:.4f}（低温组失效比例 {a / (a + b):.0%}，高温组 {c / (c + d):.1%}）")
print(f"卡方检验（Yates 连续性校正）p = {p_chi:.4f}")
print(f"风险差 RD = {abs(c / (c + d) - a / (a + b)) * 100:.1f} 个百分点（高温组低于低温组）")
# 零格导致 OR 无穷，用 Haldane–Anscombe 校正（各格 +0.5）
or_h = ((a + .5) * (d + .5)) / ((b + .5) * (c + .5))
rr_h = ((a + .5) / (a + b + 1)) / ((c + .5) / (c + d + 1))
print(f"Haldane 校正：OR ≈ {or_h:.1f}，RR ≈ {rr_h:.1f}（仅示意量级，对 +0.5 约定敏感）")

# ============================================================
# 5. Logistic 回归
# ============================================================
title("5. Logistic 回归：P(fail=1|T) = 1/(1+exp(-(b0+b1*T)))")
X = sm.add_constant(df["temp_F"].astype(float))
m = sm.Logit(df["fail"].astype(float), X).fit(disp=0)
b0, b1 = float(m.params.iloc[0]), float(m.params.iloc[1])
ci = np.asarray(m.conf_int())
se0, se1 = float(m.bse.iloc[0]), float(m.bse.iloc[1])
or1 = np.exp(b1)
print(f"β0 = {b0:.3f} (SE {se0:.2f}, 95% CI {ci[0, 0]:.2f}–{ci[0, 1]:.2f})")
print(f"β1 = {b1:.3f} (SE {se1:.3f}, 95% CI {ci[1, 0]:.3f}–{ci[1, 1]:.3f}), p = {m.pvalues.iloc[1]:.4f}")
print(f"每升高 1°F：OR = {or1:.3f}（{np.exp(ci[1, 0]):.3f}–{np.exp(ci[1, 1]):.3f}）")
print(f"每升高 10°F：OR = {np.exp(10 * b1):.4f}")
print(f"McFadden 伪 R² = {m.prsquared:.3f}，AIC = {m.aic:.2f}")

print("\n不同温度下的预测失效概率：")
for t in [31, 40, 45, 50, 53, 60, 65, 70, 75, 80]:
    p = 1 / (1 + np.exp(-(b0 + b1 * t)))
    tag = "（样本外，外推）" if t < df.temp_F.min() else ("（样本最低温）" if t == df.temp_F.min() else "")
    print(f"  {t:>3d}°F : {p:7.4%}{tag}")

# 边际效应：温度每升高 10°F，失效概率变化多少个百分点
for label, t in [("平均温度处", df.temp_F.mean()), ("65°F 处", 65)]:
    p = 1 / (1 + np.exp(-(b0 + b1 * t)))
    print(f"边际效应（{label}）：每升高 10°F，失效概率变化 {b1 * p * (1 - p) * 10 * 100:+.1f} 个百分点")

# ============================================================
# 6. 留一交叉验证、AUC、Brier 分数
# ============================================================
title("6. 留一交叉验证与预测评价")


def auc_score(score, label):
    pos, neg = score[label == 1], score[label == 0]
    return float(np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg]))


loo = np.zeros(n)
for i in range(n):
    tr = df.drop(index=i)
    mm = sm.Logit(tr["fail"], sm.add_constant(tr["temp_F"].astype(float))).fit(disp=0)
    loo[i] = 1 / (1 + np.exp(-(mm.params.iloc[0] + mm.params.iloc[1] * df.temp_F.iloc[i])))
auc = auc_score(loo, df.fail.values)
print(f"留一交叉验证 AUC = {auc:.3f}")

rng = np.random.default_rng(SEED)
boots = []
for _ in range(2000):
    idx = rng.integers(0, n, n)
    if df.fail.values[idx].min() == df.fail.values[idx].max():
        continue
    boots.append(auc_score(loo[idx], df.fail.values[idx]))
print(f"AUC 的 bootstrap 95% 区间：{np.percentile(boots, 2.5):.2f}–{np.percentile(boots, 97.5):.2f}")

p_hat = 1 / (1 + np.exp(-(b0 + b1 * df.temp_F.values)))
brier = float(np.mean((p_hat - df.fail.values) ** 2))
brier_base = float(np.mean((df.fail.mean() - df.fail.values) ** 2))
print(f"Brier 分数 = {brier:.3f}（恒用总体失效率 {df.fail.mean():.1%} 的基线 = {brier_base:.3f}）")

# ============================================================
# 7. 敏感性分析：逐次剔除最冷观测
# ============================================================
title("7. 敏感性分析（子集重拟合，每 10°F 优势比）")
subsets = {
    "全样本": np.ones(n, bool),
    "去掉 53°F": df.temp_F.values != 53,
    "去掉 53、57°F": ~np.isin(df.temp_F.values, [53, 57]),
    "仅 ≥63°F": df.temp_F.values >= 63,
    "仅 ≥65°F": df.temp_F.values >= 65,
}
sens = {}
for name, msk in subsets.items():
    mm = sm.Logit(df.fail.values[msk], sm.add_constant(df.temp_F.values[msk])).fit(disp=0)
    ci2 = np.asarray(mm.conf_int())
    sens[name] = dict(n=int(msk.sum()), or10=float(np.exp(10 * mm.params[1])),
                      lo=float(np.exp(10 * ci2[1, 0])), hi=float(np.exp(10 * ci2[1, 1])),
                      p=float(mm.pvalues[1]))
    s = sens[name]
    print(f"{name:<14s} n={s['n']:<3d} OR10={s['or10']:.3f}  "
          f"95% CI {s['lo']:.3f}–{s['hi']:.2f}  p={s['p']:.3f}")
print("解读：效应方向始终不变，但显著性完全依赖最冷的几个观测。")

# ============================================================
# 8. 蒙特卡洛功效模拟
# ============================================================
title("8. 统计功效模拟（真实模型 = 拟合的 Logistic，3000 次重复）")
T = df.temp_F.values
power = 0
N_SIM = 3000
for _ in range(N_SIM):
    ys = rng.binomial(1, 1 / (1 + np.exp(-(b0 + b1 * T))))
    if len(np.unique(ys)) < 2:
        continue
    tb = [[int(((T < 65) & (ys == 1)).sum()), int(((T < 65) & (ys == 0)).sum())],
          [int(((T >= 65) & (ys == 1)).sum()), int(((T >= 65) & (ys == 0)).sum())]]
    if stats.fisher_exact(tb)[1] < 0.05:
        power += 1
print(f"若真实效应如拟合所示，n=23、按 65°F 二分时 Fisher 检验的功效 ≈ {power / N_SIM:.2f}")
print("即约四成概率“检不出来”——‘不显著’不等于‘无风险’。")

# ============================================================
# 9. 绘图
# ============================================================
title("9. 绘图")
COL_FAIL, COL_OK = "#C0392B", "#7F8C8D"

# 图 1 温度—损伤散点
fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200)
ok, bad = df[df.fail == 0], df[df.fail == 1]
ax.scatter(ok.temp_F, ok.damage, s=64, c=COL_OK, edgecolor="k", lw=.4, label="未失效", zorder=3)
ax.scatter(bad.temp_F, bad.damage, s=64, c=COL_FAIL, edgecolor="k", lw=.4, label="失效", zorder=3)
ax.axvline(31, color="#2C3E50", ls="--", lw=1.2)
ax.text(32, 1.75, "挑战者号发射温度 31°F", fontsize=8.5, color="#2C3E50")
ax.axvline(65, color="#95A5A6", ls=":", lw=1)
ax.set_xlabel("发射温度（°F）"); ax.set_ylabel("受损 O 型环个数")
ax.set_ylim(-.25, 2.35); ax.legend(frameon=False, fontsize=9); ax.set_title("发射温度与 O 型环损伤（n = 23）", fontsize=11)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(FIGDIR, "01_温度与损伤散点.png"), bbox_inches="tight"); plt.close(fig)

# 图 2 分组失效率
fig, ax = plt.subplots(figsize=(6.6, 4.0), dpi=200)
rates = grp["失效率"].values
bars = ax.bar([f"{k}°F\n(n={(df['bin'] == k).sum()})" for k in labels], rates,
              color=["#C0392B", "#E67E22", "#7F8C8D", "#5D6D7E"], width=.62)
for b_, v in zip(bars, rates):
    ax.text(b_.get_x() + b_.get_width() / 2, v + 1.6, f"{v:.0f}%", ha="center", fontsize=9.5)
ax.set_ylabel("失效率（%）"); ax.set_ylim(0, 112)
ax.set_title("分温度区间的 O 型环失效率", fontsize=11)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(FIGDIR, "02_分组失效率.png"), bbox_inches="tight"); plt.close(fig)

# 图 3 Logistic 曲线 + 95% 置信带（delta 法）
fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200)
grid = np.linspace(40, 85, 300)
eta = b0 + b1 * grid
V = np.asarray(m.cov_params())
se = np.sqrt(V[0, 0] + 2 * grid * V[0, 1] + grid ** 2 * V[1, 1])
prob = 1 / (1 + np.exp(-eta))
sigm = lambda z: 1 / (1 + np.exp(-z))
ax.fill_between(grid, sigm(eta - 1.96 * se), sigm(eta + 1.96 * se), color="#00518E", alpha=.14, label="95% 置信带")
ax.plot(grid, prob, color="#00518E", lw=2, label="拟合曲线")
ax.scatter(df.temp_F, df.fail, s=18, c=COL_FAIL, alpha=.55, zorder=3, label="观测（0/1）")
ax.axvline(31, color="#2C3E50", ls="--", lw=1.2); ax.text(32, .9, "31°F（样本外）", fontsize=8.5, color="#2C3E50")
ax.set_xlabel("发射温度（°F）"); ax.set_ylabel("失效概率"); ax.set_ylim(-.03, 1.03)
ax.set_title("Logistic 拟合：温度与失效概率", fontsize=11); ax.legend(frameon=False, fontsize=8.6, loc="lower left")
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(FIGDIR, "03_logistic曲线.png"), bbox_inches="tight"); plt.close(fig)

# 图 4 ROC 曲线
fig, ax = plt.subplots(figsize=(4.6, 4.4), dpi=200)
pts = sorted(zip(loo, df.fail.values), reverse=True)
P = int(df.fail.sum()); Nn = n - P
tpr, fpr = [0], [0]
for _, lab in pts:
    tpr.append(tpr[-1] + lab / P); fpr.append(fpr[-1] + (1 - lab) / Nn)
ax.plot(fpr, tpr, color="#C0392B", lw=2, label=f"LOO ROC（AUC = {auc:.2f}）")
ax.plot([0, 1], [0, 1], ls="--", color="#7F8C8D", lw=1)
ax.set_xlabel("假阳性率"); ax.set_ylabel("真阳性率"); ax.legend(frameon=False, fontsize=9, loc="lower right")
ax.set_title("留一交叉验证 ROC", fontsize=11); ax.set_aspect("equal")
fig.tight_layout(); fig.savefig(os.path.join(FIGDIR, "04_ROC曲线.png"), bbox_inches="tight"); plt.close(fig)

# 图 5 同一数据的两种画法
fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), dpi=200)
ax = axes[0]
ax.bar(df.flight_order, df.damage, color=[COL_FAIL if f else COL_OK for f in df.fail], width=.72)
for _, r_ in df.iterrows():
    if r_.fail:
        ax.text(r_.flight_order, r_.damage + .07, f"{int(r_.temp_F)}", ha="center", fontsize=6.6, color=COL_FAIL)
ax.set_xlabel("发射顺序（第几次飞行）"); ax.set_ylabel("受损 O 型环个数")
ax.set_title("(a) 按发射顺序呈现（当时的画法）", fontsize=10); ax.set_ylim(0, 2.5); ax.tick_params(labelsize=8)
ax = axes[1]
ax.scatter(df.temp_F, df.damage, s=46, c=[COL_FAIL if f else COL_OK for f in df.fail],
           edgecolor="k", lw=.4, zorder=3)
ax.axvline(65, ls="--", lw=.9, color="#2C3E50"); ax.text(65.6, 1.9, "65°F", fontsize=7.5)
ax.set_xlabel("发射温度（°F）"); ax.set_ylabel("受损 O 型环个数")
ax.set_title("(b) 按温度呈现（同一批数据）", fontsize=10); ax.set_ylim(-.2, 2.5); ax.tick_params(labelsize=8)
for a_ in axes:
    for s in ["top", "right"]:
        a_.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(FIGDIR, "05_两种画法对比.png"), bbox_inches="tight"); plt.close(fig)

# 图 6 敏感性森林图
fig, ax = plt.subplots(figsize=(7.4, 3.4), dpi=220)
names = list(sens.keys())[::-1]
ys = np.arange(len(names))
for i, k in zip(ys, names):
    v = sens[k]
    ax.plot([v["lo"], v["hi"]], [i, i], color="#00518E", lw=1.9, solid_capstyle="round")
    ax.plot(v["or10"], i, "o", ms=7, color=COL_FAIL, zorder=3)
    ax.text(v["hi"] * 1.12, i, f'{v["or10"]:.2f} (n={v["n"]})', va="center", fontsize=7.6)
ax.axvline(1, color="#333", lw=.9)
ax.set_yticks(ys); ax.set_yticklabels(names, fontsize=8.4)
ax.set_xscale("log"); ax.set_xlim(0.004, 3.2)
ax.set_xlabel("温度每升高 10°F 的优势比（对数坐标）", fontsize=9); ax.tick_params(labelsize=8)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(FIGDIR, "06_敏感性森林图.png"), bbox_inches="tight"); plt.close(fig)

print(f"6 张图已保存到：{FIGDIR}")
print("\n完成。")
