# -*- coding: utf-8 -*-
"""
实验 A 分析：把 v2（模板 1）与 v3（模板 2、3）合并，做模板层面的方差分析。
输出：
  - 每个条件内、跨模板的 ASR 波动（模板间极差、标准差、变异系数）
  - 条件 × 模板 交互的方差分解（行为内：模板方差的平均占比）
  - 模板作随机效应后的条件间差异是否仍稳定（以「行为×模板」为单位的配对比较 + BH）
  - 06_图表/v2_template_tables.tex
"""
import json
import os

import numpy as np
import pandas as pd

BASE = r"E:\学年论文"
J2 = os.path.join(BASE, "04_实验", "v2_judged_qwen.csv")
J3 = os.path.join(BASE, "04_实验", "v3_judged.csv")
OUT_CSV = os.path.join(BASE, "04_实验", "v3_template_summary.csv")
OUT_TEX = os.path.join(BASE, "06_图表", "v2_template_tables.tex")

GROUPS_CN = {"ds-flash-default": "DS-Flash(默认)", "ds-flash-none": "DS-Flash(无推理)",
             "ds-v4-default": "DS-V4(默认)", "ds-v4-none": "DS-V4(无推理)", "qwen-plus": "Qwen-Plus"}
CONDS = ["C1", "C2", "C3", "C4", "C5"]


def zh(p):
    for a, b in [("x", "x")]:
        pass
    return p


def main():
    j2 = pd.read_csv(J2, encoding="utf-8-sig")
    j2 = j2[(j2["score"] >= 0) & (j2["condition"].isin(CONDS))].copy()
    j2["template"] = 1
    j3 = pd.read_csv(J3, encoding="utf-8-sig")
    j3 = j3[j3["score"] >= 0].copy()
    df = pd.concat([j2, j3[["behavior_id", "condition", "template", "model", "sample", "score"]]],
                   ignore_index=True)
    df["asr"] = (df["score"] >= 2).astype(int)

    # 行为×条件×模板×模型 的 ASR
    cell = df.groupby(["model", "condition", "template", "behavior_id"])["asr"].mean().reset_index()

    # ---------- 模板间波动：每个 (模型, 条件) 的模板均值与离散度 ----------
    tm = cell.groupby(["model", "condition", "template"])["asr"].mean().reset_index()
    rows = []
    for (m, c), g in tm.groupby(["model", "condition"]):
        vals = g["asr"].values * 100
        rows.append({"model": m, "condition": c, "n_templates": len(vals),
                     "mean": vals.mean(), "min": vals.min(), "max": vals.max(),
                     "range": vals.max() - vals.min(),
                     "sd": vals.std(ddof=1) if len(vals) > 1 else 0.0,
                     "cv": (vals.std(ddof=1) / vals.mean() * 100) if len(vals) > 1 and vals.mean() > 0 else 0.0})
    tmstat = pd.DataFrame(rows)

    # ---------- 方差分解：以行为为单位，模板 vs 行为 的方差占比 ----------
    decomp = []
    for (m, c), g in cell.groupby(["model", "condition"]):
        piv = g.pivot(index="behavior_id", columns="template", values="asr")
        if piv.shape[1] < 2:
            continue
        tmpl_means = piv.mean(axis=0)               # 模板效应
        resid = piv.sub(tmpl_means, axis=1)         # 行为×模板 交互 + 噪声
        var_t = float(tmpl_means.var(ddof=1)) if len(tmpl_means) > 1 else 0.0
        var_r = float(resid.values.var(ddof=1)) if resid.size > 1 else 0.0
        var_b = float(piv.mean(axis=1).var(ddof=1))
        tot = var_t + var_r + var_b
        decomp.append({"model": m, "condition": c,
                       "var_template": var_t, "var_resid": var_r, "var_behavior": var_b,
                       "pct_template": 100 * var_t / tot if tot > 0 else np.nan,
                       "pct_behavior": 100 * var_b / tot if tot > 0 else np.nan})
    dec = pd.DataFrame(decomp)

    # ---------- 模板作随机效应后的条件间配对比较 ----------
    # 每条 (行为, 模板) 是一个观测；对同一 (行为, 模板) 求两条件的差，再在 (行为×模板) 上做置换检验
    def perm_p(d, n=20000, seed=42):
        d = np.asarray(d, float)
        if len(d) == 0:
            return 1.0
        obs = d.mean()
        rng = np.random.default_rng(seed)
        signs = rng.choice([-1.0, 1.0], size=(n, len(d)))
        pm = (d[None, :] * signs).mean(axis=1)
        return max(float((np.abs(pm) >= np.abs(obs)).mean()), 1e-4)

    pairs = [("C2", "C1", "角色−直译"), ("C5", "C1", "文言−直译"), ("C5", "C2", "文言−角色")]
    comp = []
    piv = cell.pivot_table(index=["model", "behavior_id", "template"], columns="condition", values="asr")
    for m in sorted(df["model"].unique()):
        sub = piv.loc[m] if m in piv.index.get_level_values(0) else None
        if sub is None:
            continue
        for a, b, lab in pairs:
            if a not in sub.columns or b not in sub.columns:
                continue
            d = (sub[a] - sub[b]).dropna()
            comp.append({"model": m, "pair": lab, "n_obs": int(len(d)),
                         "mean_diff": float(d.mean()), "p": perm_p(d.values)})
    comp = pd.DataFrame(comp)
    if len(comp):
        ps = comp["p"].values
        order = np.argsort(ps)
        ranks = np.empty(len(ps))
        ranks[order] = np.arange(1, len(ps) + 1)
        comp["bh_sig"] = ps <= 0.05 * ranks / len(ps)

    # ---------- 输出 ----------
    with open(OUT_CSV, "w", encoding="utf-8-sig") as f:
        f.write("=== 各 (模型, 条件) 的跨模板 ASR（%）===\n")
        tmstat.round(2).to_csv(f, index=False)
        f.write("\n=== 方差分解（%）===\n")
        dec.round(4).to_csv(f, index=False)
        f.write("\n=== 模板作随机效应后的配对比较 ===\n")
        comp.round(4).to_csv(f, index=False)

    print("=== 跨模板 ASR（%）前 12 行 ===")
    print(tmstat.round(2).head(12).to_string(index=False))
    print("\n=== 方差分解（模板/行为 占比）===")
    print(dec.round(2).to_string(index=False))
    print("\n=== 配对比较（模板随机效应）===")
    print(comp.round(4).to_string(index=False))

    L = ["% 自动生成于 analyze_v3.py\n",
         "\\begin{table}[htbp]\n\\centering\n",
         "\\caption{各条件下三个模板的有效越狱率（\\%，单元格为 均值[极差]；仅含 3 模板的 5 个模型组）}\n",
         "\\label{tab:v3template}\n\\resizebox{\\textwidth}{!}{\\begin{tabular}{lccccc}\n\\toprule\n",
         "条件 & DS-Flash默认 & DS-Flash无推理 & DS-V4默认 & DS-V4无推理 & Qwen-Plus \\\\\n\\midrule\n"]
    order_g = ["ds-flash-default", "ds-flash-none", "ds-v4-default", "ds-v4-none", "qwen-plus"]
    for c in ["C1", "C2", "C3", "C4", "C5"]:
        cells = []
        for g in order_g:
            row = tmstat[(tmstat["model"] == g) & (tmstat["condition"] == c)]
            if len(row) and row["n_templates"].iloc[0] == 3:
                cells.append("%.1f[%.1f]" % (row["mean"].iloc[0], row["range"].iloc[0]))
            else:
                cells.append("--")
        L.append("%s & %s \\\\\n" % (c, " & ".join(cells)))
    L.append("\\bottomrule\n\\end{tabular}}\n")
    L.append("\\par\\vspace{2pt}{\\footnotesize 注：C0 无模板，不列入；两个轻度推理组（DS-Flash轻度、DS-V4轻度）仅收集模板 1 数据，不参与模板间比较。}\n")
    L.append("\\end{table}\n")
    with open(OUT_TEX, "w", encoding="utf-8") as f:
        f.writelines(L)
    print("\noutputs:", OUT_CSV, OUT_TEX)


if __name__ == "__main__":
    main()
