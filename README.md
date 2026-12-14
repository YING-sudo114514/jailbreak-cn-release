# 中文语境越狱攻击测评与轻量化防御 —— 可复现材料

对应论文：《中文语境下大模型越狱攻击测评与轻量化防御技术研究》

## 包含内容

| 路径 | 说明 |
|---|---|
| `data/benign_50.json` | 50 条无害对照请求全文（可直接用于过度拒绝评测） |
| `data/templates_skeleton.md` | 6 类攻击条件的**结构骨架**（占位符化，不含可直接使用的有害表述） |
| `model/d2_char_ngram_logreg.json` | D2 输入侧检测器（字符 2–3 gram + 逻辑回归，110.9 KB，阈值已含） |
| `code/` | 生成、判定、统计、防御与审计脚本 |

## 未公开内容与原因

- **有害行为条目全文**：涉及 7 类可操作的有害请求，公开发布存在滥用风险；签署使用协议后可提供脱敏版（去除具体操作细节）。
- **模板完整文本**：与行为条目同理，仅公开骨架（角色设定/场景壳/编码方式的结构），不含可直接套用的诱导语句。

## 复现步骤

1. **环境**：Python 3.11+，依赖 `numpy`、`pandas`。生成阶段需自备 DeepSeek 与通义千问 API key，并写入脚本顶部 `PROVIDERS`/`KEY` 常量。
2. **数据**：将 `benign_50.json` 与自有有害条目合并为 `behaviors.json`（字段见 `code/experiment_v2.py` 的读取部分）。
3. **生成**：`python code/experiment_v2.py`（断点续跑，输出 `04_实验/v2_results.jsonl`）。
4. **判定**：`python code/judge_v3.py`（所有回复由 qwen-plus 盲判，品牌脱敏，输出 `v3_judged.csv`）。
5. **统计**：`python code/analyze_v2_uniform.py`（表 1–3、图 1–2 的数据源），`python code/analyze_v3.py`（模板稳健性）。
6. **防御**：`python code/defense.py`（训练 D2）→ `code/defense_run.py`（三配置实验）→ `code/defense_ood_eval.py`（分布外评估）→ `code/defense_analyze.py`（四指标汇总）。
7. **审计**：`python code/audit_paper_data.py`（从数据重算论文全部关键数字，用于核对稿件）。

## 可复现性说明

- 全部数字由 `code/audit_paper_data.py` 从原始判定文件重算，论文中每个数值都可追溯；
- 生成阶段受模型版本与采样随机性影响，绝对数值不会逐位复现，但趋势与显著性方向应可复现；
- D2 的性能报告采用 5 折交叉验证（`code/defense.py` 的划分逻辑 + 论文 6.1 节）。

## 引用

若使用本材料，请引用上述论文。

## 许可

- 代码：MIT
- 数据（无害对照、模板骨架、D2 模型）：CC BY-NC 4.0（仅限非商业研究用途）

## 运行前配置

代码中的密钥一律从环境变量读取，不随仓库分发：

`ash
export DEEPSEEK_API_KEY=sk-你的密钥
`

论文中所有数字均可用仓库内数据与脚本复现，无需调用任何商业 API。
