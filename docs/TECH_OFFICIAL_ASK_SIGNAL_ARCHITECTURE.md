# Official Ask — 信号模块与选择裁决（技术说明）

| | |
|--|--|
| **版本** | **v20261128.4** |
| **角色** | 当前链路**唯一**架构详述（以本文为准） |
| **分支** | `feat/mcq-option-signals-temp-joint-strength-20261127` |
| **日总结** | [`docs/releases/daily-work-20261128.md`](releases/daily-work-20261128.md) |
| **发布摘要** | [`docs/releases/official-ask-v20261128.md`](releases/official-ask-v20261128.md)（分数/变更索引；不重复本文） |

本文只描述**当前** Official Ask 结构行为。变更请升小版本号（如 `.3`），勿另开平行详述文档。

---

## 1. 一句话

Fate 独占放出（**Writer 已取消**）；Valhalla 用**语料结构**切模块、算能量、提名写池；Fate 被动形成答案集（离散/开放/模糊对立），绑定 LLM 对所有题只做 **process 信号分析**，不锁答案；选项论题用 **Fate/Jaccard 连接**接地，强度走整问 Fate 方程；裁决按「结构强度优先」；有唯一论题胜者放行，无唯一胜者将**集合信号折成一个路径信号再放行**，完全无路径才据答；泛选择信号（A/甲/模糊）在放行时**作答或补齐**；boost/fuzzy 与 LLM process 分数合成一路联合信号供 Fate 裁决。

---

## 2. 端到端数据流

```mermaid
flowchart TD
  Q[Question + Document] --> V[verify / facets]
  V --> A[detect_fate_answer_set<br/>discrete / open / fuzzy]
  A --> P[bound Fate probe<br/>native line scores]
  P --> L[process_question_with_llm<br/>signals only, no lock]
  L --> S[collect_official_signals<br/>Fate boost + LLM process + Writer-rating metric]
  S --> N[nominate_write_pool_indexes]
  N --> O[organize / candidate_pool]
  O --> C[structure 补齐 / flow lock]
  C --> M[multi_strength + winner path]
  M --> F[fate_coverage.decide_official_output<br/>Fate sole emitter]
  F -->|answer| X[selection finalize<br/>option id + why-only on emit]
  F -->|abstain| Y[abstain, no answer text]
```

写池是**单一集合**，通道并列进入，无暗区旁路：

| 通道 | method | 作用 |
|------|--------|------|
| Probe / multi-strong | `multi_strength_signal` | 探针激活的质量行 |
| Sequence | `sequence_id_signal` | numbered / VAR 结构成员 |
| Selection | `selection_option_signal` | 选项论题已接地的语料行 |
| Modules | `module_signal` | 每个结构模块的代表行 |

---

## 3. 信号模块（通用结构行为）

实现：`valhalla_server/pool_nomination.py`

### 3.1 切分

- 对语料行做归一化后计数。
- **出现次数最少的那一类重复行**视为结构标题（例如多文档共用的 `Analysis of legal article`）。
- 标题再次出现且中间已有正文 → 新模块起点。
- 高频重复的正文克隆不算标题。
- 无重复 → 整库一个模块。
- 每个模块一个独立 `sig_group_`。

不依赖固定字数上限或最小行数常数。

### 3.2 模块能量

对模块跨度 \([start,end]\)：

\[
\begin{aligned}
n &= \text{行数} \\
\text{connection} &= \min(1,\ n_{\text{probe}}/n) \\
\text{weak\_link} &= 1 - \text{connection} \\
\text{completeness} &= n + \log(1+n) \\
\text{energy} &= \text{completeness}\times\text{weak\_link}
\end{aligned}
\]

含义：探针覆盖越稀、模块越大，能量越高。全是相对量，无 floor / gain。

### 3.3 路径成员

模块内路径行 =：

- 探针分数 \(> 0\) 的行，**或**
- 组织质量 ≥ 该模块组织质量均值的行

排序：**先探针，再组织质量**（字典序），不做加权混合，不定条数上限。

```mermaid
flowchart LR
  M[Module span] --> A[probe > 0]
  M --> B[org ≥ module mean]
  A --> P[Path set]
  B --> P
  P --> R[Sort: probe then org]
```

---

## 4. 选项论题

实现：`valhalla_server/choice_signals.py`

### 4.1 连接

1. 用选项正文作 Fate 查询，对语料行打连接分（优先）。
2. 未绑定或空结果时，退回纯 token Jaccard（无词干、别名、相似度地板）。
3. **排他**：同一语料行只归属连接分最高的一个选项。

### 4.2 强度

- 多模块且有探针时：选项强度 = 其成员所在**主模块**的 `structure_complexity_energy`（结构优先）。
- 否则：强度退回预分 / 连接质量和（供集合进池，不单独挑赢家）。

### 4.3 自适应裁决（有胜者放行 / 无胜者据答）

| 条件 | 模式 | 行为 |
|------|------|------|
| ≥2 模块且有探针，且有**唯一**结构强度最大 | `weak_link_thesis` | decisive；`winner_label` 仅路径身份；**放行** |
| 无唯一最大（顶名强度相同 / 单模块 / 无探针对比） | `multi_strong_set` + **`set_folded`** | **集合成员折成一个 `sig_group_` 路径信号** → 有路径则**放行**；`winner_label = None` |
| 无接地成员 | `ungrounded` | 无路径 → **据答** |

要点：

- 不发明选项字母赢家；不用 `pre_score` 在同强度论题间决胜。
- 集合折信号 = 一条胜者路径（`winner_indexes` = 并集成员），不是据答旁路。
- 没有「打平」特判，也没有选项裁决后再跳模块赢家的旁路。成员不相交 ≠ similar。

```mermaid
flowchart TD
  F[selection_energy_field] --> U{unique structural max?}
  U -->|yes| T[weak_link_thesis<br/>release path]
  U -->|no| S[fold set → one sig_group_]
  S --> P{path members?}
  P -->|yes| R[release folded path]
  P -->|no| A[abstain]
```

### 4.4 参考层级与答案禁令

| 通道 | 角色 |
|------|------|
| 结构 / 内容 / probe 解析出的选项信号（A / 甲 / 模糊） | **放行时作答或补齐**（`finalize_selection_answer_emit`） |
| Fate 整问方程 boost + LLM process + Writer 评分 | 合并为一路 `joint` 强度（`blend_joint_scores`），只作信号，不单独定案 |
| **LLM process** | **信号步骤**：分析选项/内容/ask-core；`llm_judgment_strong_reference()` 恒为 `None`，不锁路径、不覆盖答案 |
| Fate | **唯一** emit/abstain 权威（`decide_official_output`） |

Probe 证据摘录（`probe_evidence_by_fate_similarity`）：

- 题干 + 各选项论题 → Fate 信号相似度 / 连接为正的语料行（unbound 时 Jaccard）并上 native Fate 激活行。
- **无**固定行数帽、**无**固定字数截断（`LLM_PROCESS_EVIDENCE_CAP=24`）；归类只看信号相似度是否为正。

- 结构化 readout（numbered / assign）只作形式 hint；`selection_option` 路径 readout 恒为 `selection_path_only`，永不直接当答案。
- Schema 复读（`"0-1"`、`"boolean"`、类型联合、示例占位文案）由 `fate_intervene_llm_probe` / `sanitize_llm_signal_text` 清除；`apply_winner_fate_answer` 走 `resolve_judgment_flow` 锁定单一集合流，只加证据、不换流。

---

## 5. 关键代码

| 文件 | 职责 |
|------|------|
| `fate_answer_set.py` | Fate 被动答案集：discrete / open_span / fuzzy_opposition / none |
| `pool_nomination.py` | 模块切分、能量、写池提名 |
| `choice_signals.py` | 连接、整问 Fate 方程、LLM process 信号、三路 joint、集合折信号、流锁定、选项 finalize；强参考钩子已弃用 |
| `evidence.py` | 答案集 → process → 信号 → 写池 → 流锁定 → Fate 终裁；`writer_cancelled=True` |
| `multi_strength.py` | 多强比较；流锁定与集合个体裁决接入 |
| `sequence_signals.py` | 组相似度、VAR / numbered |
| `evidence_completion.py` | candidate 优先 includes；schema 复读清除 |
| `tools/run_one_choice_item.py` | 单题 longbench choice 重放 |
| `tools/run_failed_types_two_each.py` | 失败族两题重放 |

---

## 6. 重放

```powershell
python -m unittest tests.unit.test_pool_nomination tests.unit.test_option_signal_connect tests.unit.test_selection_label_never_answers tests.unit.test_module_winner_adjudication tests.unit.test_choice_signals -q
python tools/run_one_choice_item.py 66f2e0bc821e116aacb2bf37 output/one-choice-<tag>
python tools/run_failed_types_two_each.py --out output/failed-types-two-each-<tag>
```

需要 bound 模型：`mistral-24b-valhalla-q4` @ `http://127.0.0.1:18082/v1`。

---

## 7. 实测快照

### 7.1 v20261128.2 历史基线（Writer + 强参考架构，**不是 v4**）

Harness：failed-types two-each（自然结构基线）+ 单题 D（当时 LLM 强参考后）

| Family | 结果 |
|--------|------|
| niah | 2/2 |
| cwe | 2/2 |
| vt | 2/2 |
| longbench_choice | 1/2（C 对；D 错为 B） |
| **合计** | **7/8** |

单题 D（`66f2e0bc…`，`output/one-choice-d-llm-strong-ref`）：

| 项 | 值 |
|----|-----|
| gold | D |
| answer / thought | B |
| LLM probe | leading **B**（B=1.0，D=0.0） |
| `set_folded` | true（已放行） |
| 当时结论 | 强参考跟的是 probe=B；错在 **LLM 判定本身**，不是 Writer 翻盘 |

### 7.2 v20261128.4（2026-11-30 实跑）

重放：`niah 2/2`、`cwe 2/2`、`vt 2/2`、`longbench_choice 0/2`（C→A、D→B）→ **6/8**，98 次调用、0 error。
单题 D 复跑一致（answer B、thought B）。严格验证 pilot：`COMPLETE / VALID`、142/142、0 error；
synthetic holdout 的 fate 臂 auto_correct 7/20、answered risk 0.615（rag/boost 均 20/20）。

完整命令、上下文要求、逐项证据与结论边界见
[`docs/releases/official-ask-v20261128-v4-verification.md`](releases/official-ask-v20261128-v4-verification.md)。
v2 的 7/8 是历史基线，不能当 v4 成绩。

---

## 8. 本题为何错（v20261128.2 历史诊断）：choice gold D → 答 B

Item：`66f2e0bc821e116aacb2bf37`  
Gold：**D**（Ginsburg 不支持「仅对女性的产假」叙事）  
系统输出：**B**（Ginsburg 认为女性因国家与法律而受歧视）

### 8.1 不是什么问题

- 不是暗区粘连：China / Ginsburg 已分成多个模块（`n_modules = 4`）。
- 不是 label lock：`winner_label` 只作路径身份。
- 不是写池没进 Ginsburg：路径 indexes 含 Ginsburg 半边（约 45–95）及 D 成员（43）。
- 不是「无胜者却硬答」：B/D 同强度 → **集合折成一信号并放行**（设计如此）。
- 当时不是 Writer 翻盘强参考：probe leading = B，与 thought/answer 一致（该架构已在 v4 取消）。

### 8.2 结构侧（为何折集合）

| 选项 | 结构强度 | 连接质量和 | 成员数 |
|------|----------|------------|--------|
| **B** | 54.95 | **273** | **39** |
| **D** | 54.95 | 7 | 1 |

同模块 → 无唯一结构最大 → `set_folded` 路径（不发明字母）。

### 8.3 当时设计行为（v20261128.2，已被 v4 取代）

1. 无唯一结构最大 → 集合折成一个路径信号 → **放行**（有成员）。
2. LLM probe 判定做完 → 当时为**强参考**；该跑 probe=B → 放出 B。
3. 残差：bound 模型在本题上的选项判定为 B，与 gold D 不一致。v4 把 LLM 降为信号并取消 Writer，需以 7.2 重放为准。
