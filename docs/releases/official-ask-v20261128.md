# Official Ask v20261128 — 模块写池 ⊕ 自适应选项裁决

**Branch:** `feat/mcq-option-signals-temp-joint-strength-20261127`  
**本轮实测产物:** `output/failed-types-two-each-post-strip-20261128-130501`（本地；`output/` 不入库）  
**本轮分数 (failed-types two-each):** **7/8**

| Family | Score | 结果 |
|--------|-------|------|
| niah | 2/2 | 路径 + Writer 稳定 |
| cwe | 2/2 | 结构 readout hint + Writer |
| vt | 2/2 | VAR 链组织质量 |
| longbench_choice | 1/2 | C✓；D→B（Ginsburg 侧，未到 gold D） |

> 说明：会话中曾出现过 **8/8**，但那是在人为连接参数（stems / aliases / sim floors / Fate↔connect 揉分）仍在时的成绩。清掉这些 hack、**保留模块系统设计** 后重跑为 **7/8**。旧 8/8 **不可**当作当前代码成绩。

---

## 1. 产品规则（锁定）

1. **前台** = 核对 / 纠正 / 补齐；**Fate 是唯一放出通道**。
2. 普通题与序列题共用 verify；一组信号 = 一个 `sig_group_`。
3. 质量来自引擎 / bound Fate probe；不为选项发明词法质量。
4. `winner_label` 仅在选项有 **语料成员** 后才可设；且 **永不作为官方答案**（无 label lock）。
5. **boost / fuzzy** = 输出参考；**option field** = 选择参考。
6. **hybrid** 弃用 / 不启用。
7. `apply_winner_fate_answer` = **选路径**，不是单独做答；Writer 写答案；结构 `path_hint`（numbered / assign）可纠正集合题形式。
8. Probe 分数保留；**不是**写池唯一入场闸门。
9. **强度优先于打分**：模块结构能量（weak-link × completeness）裁决路径；Fate/connect 分数是次级信号。

---

## 2. 架构总览

```mermaid
flowchart TD
  A[verify / facets] --> B[bound Fate probe<br/>native_responses]
  B --> C[thought-free collect_official_signals<br/>selection field]
  C --> D[nominate_write_pool_indexes<br/>单一写池]
  D --> D1[multi_strength_signal]
  D --> D2[sequence_id_signal]
  D --> D3[selection_option_signal]
  D --> D4[module_signal]
  D1 --> E[organize / candidate_pool<br/>priority includes · cap 20]
  D2 --> E
  D3 --> E
  D4 --> E
  E --> F[Writer thought]
  F --> G[structure 补齐<br/>+ late Writer if empty]
  G --> H[compare_multi_strength<br/>+ apply_winner_fate_answer]
  H --> I[decide_official_output / integrate<br/>Fate emit]
```

### 写池通道

| Channel | Method tag | 角色 |
|---------|------------|------|
| Probe / multi_strength | `multi_strength_signal` | 质量 / 激活 |
| Sequence structure | `sequence_id_signal` | ID / VAR / numbered |
| Selection members | `selection_option_signal` | 选项 thesis 接地语料 |
| Signal modules | `module_signal` | 重复短标题 → 模块；能量排序行进**同一**池 |

**已取消：** probe-dark `valhalla_field_signal`（暗区把 China 文末粘到 Ginsburg，等于分模块没跑）。

---

## 3. 信号模块设计（`pool_nomination.py`）

这是本版本的核心架构，**不是**连接 hack，清参时不得删除。

```mermaid
flowchart LR
  subgraph corpus["Corpus"]
    H1["Analysis of legal article"]
    C["China ART …"]
    H2["Analysis of legal article"]
    G["Ginsburg / FMLA …"]
  end
  H1 --> M1["Module 0<br/>sig_group_ China"]
  C --> M1
  H2 --> M2["Module 1<br/>sig_group_ Ginsburg"]
  G --> M2
  M1 --> P["同一写池<br/>module_signal"]
  M2 --> P
```

### 3.1 切分规则

- 重复出现的**短标题行**（≤ `HEADER_MAX_CHARS`）且距上一模块起点 ≥ `MIN_MODULE_LINES` → 新模块边界。
- 无重复标题 → 整库一个模块。
- 每个模块独立 `sig_group_`（`field_group_signal_id`）。

### 3.2 模块能量

\[
\begin{aligned}
\text{connection} &= \min(1,\ n_{\text{probe}} / n) \\
\text{weak\_link} &= 1 - \text{connection} \\
\text{completeness} &= n\cdot W_{\text{line}} + \log(1+n)\cdot W_{\log} \\
\text{energy} &= \text{completeness} \times (\text{FLOOR} + \text{weak\_link}\times\text{GAIN})
\end{aligned}
\]

设计含义：**probe 稀疏 + 模块大 → 能量高**（弱连接、高完备 → 优先被路径选中）。这解决「probe 只点亮 China、Ginsburg 整半边被饿死」的问题。

### 3.3 路径行

- 行能量 = `probe × 10 + organization_mass`（probe 优先，组织质量破平）。
- 每模块取 top `FIELD_REPS`（可由 `region_energy / 15` 自适应放大，封顶 `FIELD_REPS_CAP`）。
- **非**均匀抽样。

### 3.4 设计常量（属于模块公式，不是选项连接 hack）

| 常量 | 用途 |
|------|------|
| `HEADER_MAX_CHARS` / `MIN_MODULE_LINES` | 标题切分 |
| `WEAK_LINK_FLOOR` / `WEAK_LINK_GAIN` | 能量公式 |
| `COMPLETENESS_*` | 完备度 |
| `FIELD_REPS_*` | 路径宽度 |

---

## 4. 选项信号与自适应裁决（`choice_signals.py`）

### 4.1 连接（清掉人为 hack 后）

```mermaid
flowchart TD
  O[Option body / claim] --> F{Bound Fate?}
  F -->|yes| FC[Fate connect<br/>claim as probe query]
  F -->|no / empty| J[Plain token Jaccard<br/>no stems / aliases / floors]
  FC --> E[Exclusive members<br/>one line → one thesis]
  J --> E
  E --> G[selection_option groups]
```

**已删除（人为连接参数）：**

- stems / aliases / stop-list / bigram×0.25
- `OPTION_SIM_FLOOR` / Fate-connect floor / member cap / shortlist
- Fate↔connect 分数揉分、`FLAT_EPS`

**保留：** Fate 优先连接；unbound 时纯 Jaccard；排他成员；平坦 Fate 预分时用连接质量和替换（不混合）。

### 4.2 自适应裁决

```mermaid
flowchart TD
  S[selection_energy_field] --> M{n_modules ≥ 2<br/>且有 probe?}
  M -->|是| W[weak_link_thesis<br/>结构能量排序可 decisive]
  M -->|否| MS[multi_strong_set<br/>不 thesis 排序<br/>无 winner_label]
  W --> SIM{groups_highly_similar?}
  SIM -->|成员集不相交| OK[允许 winner path]
  SIM -->|高度相似| TIE[similar_groups · 不单挑]
  MS --> POOL[全部 grounded members 进写池]
  OK --> POOL2[winner_indexes 进路径]
```

| 模式 | 条件 | 行为 |
|------|------|------|
| `weak_link_thesis` | ≥2 模块 + probe | 强度 = 主模块 `structure_complexity_energy`；可出 `winner_label`（路径身份） |
| `multi_strong_set` | 单模块 / 无 probe 对比 | **不**按 thesis 排序；连接成员进集合；Writer / 多强比 |
| `ungrounded` | 无语料成员 | 无路径 |

`groups_highly_similar`：**成员索引集不相交 → 不判 similar**（修复 disjoint 论题被误抹）。

### 4.3 Label 永不做答

- `apply_winner_fate_answer`：仅 `numbered_frequency_readout` / `assign_chain_readout` 可作 `path_hint`。
- Selection 路径上 `path_hint` 强制清空；答案只来自 Writer。
- `winner_label` = 路径元数据，禁止复制进官方答案。

---

## 5. 本轮实测（post-strip）

**产物目录:** `output/failed-types-two-each-post-strip-20261128-130501`  
**Binding:** `mistral-24b-valhalla-q4` @ `http://127.0.0.1:18082/v1`  
**总耗时:** ~11 min

```mermaid
xychart-beta
  title "Failed-types two-each (post-strip)"
  x-axis ["choice", "niah", "cwe", "vt"]
  y-axis "correct / 2" 0 --> 2
  bar [1, 2, 2, 2]
```

| Id | Family | Gold | Answer | OK | 秒 |
|----|--------|------|--------|----|-----|
| `66ec356a…` | choice | C | C | ✓ | 153 |
| `66f2e0bc…` | choice | D | **B** | ✗ | 219 |
| `32768-niah…-0` | niah | 5479144 | 5479144 | ✓ | 62 |
| `32768-niah…-1` | niah | 5528972 | 5528972 | ✓ | 62 |
| `4096-cwe-0` | cwe | 10-word set | set match | ✓ | 11 |
| `4096-cwe-1` | cwe | 10-word set | set match | ✓ | 10 |
| `4096-vt-0` | vt | 5 vars | 5 vars | ✓ | 75 |
| `4096-vt-1` | vt | 5 vars | 5 vars | ✓ | 71 |

### Choice D 残差

- Gold **D**（Ginsburg：不支持「仅对女性的产假」叙事 / FMLA self-care）。
- 模块切分后 Ginsburg 半边进池；Writer / thought 仍落在 **B**。
- 连接侧已去掉人为抬分；残留是 **Writer 读义**，不是暗区粘连或模块切分失败。

### 跑分轨迹（同 harness）

| 阶段 | 分数 | 要点 |
|------|------|------|
| path-only 初修 | 4/8 | niah+cwe；vt/choice 弱 |
| 恢复 VAR 链 mass | 6/8 | vt 回正 |
| late Writer + 去伪赢家 | 7/8 | choice C✓；D→A |
| pool nomination（暗区） | 7/8 | D: A→B |
| 取消暗区 + 模块信号 | 7/8 | 分模块进池；D 仍 B |
| 自适应裁决 + 连接 hack（历史） | **8/8** | **不可靠**（人为参数） |
| **清连接 hack · 保留模块设计（本轮）** | **7/8** | 可靠基线 |

---

## 6. 关键文件

| Path | 角色 |
|------|------|
| `valhalla_server/pool_nomination.py` | 模块切分、能量、单写池提名 |
| `valhalla_server/choice_signals.py` | 选项连接、自适应 selection field |
| `valhalla_server/evidence.py` | 早选择 + nominator；label 永不做答 |
| `valhalla_server/evidence_completion.py` | priority includes；cap 20 |
| `valhalla_server/multi_strength.py` | 多强比较 / integrate |
| `valhalla_server/sequence_signals.py` | 组相似度；VAR 链；readout |
| `valhalla_server/fate_coverage.py` | verify 共用 nominator |
| `tools/run_failed_types_two_each.py` | 8 题重放 |
| `tools/run_one_choice_item.py` | 单题诊断 |
| `tests/unit/test_pool_nomination.py` | 模块 / 能量 |
| `tests/unit/test_option_signal_connect.py` | 连接 / 自适应裁决 |
| `tests/unit/test_selection_label_never_answers.py` | label lock 禁令 |
| `tests/unit/test_module_winner_adjudication.py` | 全局赢家契约 |

---

## 7. 重放

```powershell
python -m unittest tests.unit.test_pool_nomination tests.unit.test_option_signal_connect tests.unit.test_selection_label_never_answers tests.unit.test_module_winner_adjudication tests.unit.test_sequence_signals tests.unit.test_choice_signals -q

python tools/run_failed_types_two_each.py --out output/failed-types-two-each-<tag>
```

需要 bound 本地模型：`mistral-24b-valhalla-q4` @ `http://127.0.0.1:18082/v1`。

---

## 8. 版本备注

- 本地 `output/failed-types-two-each-*` **不提交**（`output/` gitignore）。
- 可靠基线：**7/8**（本轮 post-strip）。
- 模块系统（切分 / 能量 / 单池 / 自适应裁决）属于产品设计；选项连接 stems/floors 属于已清除的人为修改。
