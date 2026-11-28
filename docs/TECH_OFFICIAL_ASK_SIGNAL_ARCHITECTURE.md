# Official Ask — 信号模块与选择裁决（技术说明）

本文只描述**当前** Official Ask 的结构行为与实现要点，不对照历史版本。

---

## 1. 一句话

Fate 只负责放出；Valhalla 用**语料结构**切模块、算能量、提名写池；选项论题用 **Fate/Jaccard 连接**接地；裁决按「结构强度优先、分数次之」；Writer 在选中路径上作答；选项字母永不直接当作答案。

---

## 2. 端到端数据流

```mermaid
flowchart TD
  Q[Question + Document] --> V[verify / facets]
  V --> P[bound Fate probe<br/>native line scores]
  P --> S[collect_official_signals<br/>option connect + selection field]
  S --> N[nominate_write_pool_indexes]
  N --> O[organize / candidate_pool]
  O --> W[Writer thought]
  W --> C[structure 补齐]
  C --> M[multi_strength + winner path]
  M --> E[Fate emit official answer]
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

### 4.3 自适应裁决

| 条件 | 模式 | 行为 |
|------|------|------|
| ≥2 模块且有探针 | `weak_link_thesis` | 按结构强度可 decisive；`winner_label` 仅路径身份 |
| 否则 | `multi_strong_set` | 不按论题排序出赢家；接地成员进集合 |
| 无接地成员 | `ungrounded` | 无路径 |

成员索引集不相交的两组论题**不**判为 similar。

### 4.4 答案禁令

- `winner_label` / 选项字母：**永不**写入官方答案。
- 仅 numbered / assign 类结构 readout 可作形式 hint（集合题）。
- Selection 路径上答案只来自 Writer。

---

## 5. 关键代码

| 文件 | 职责 |
|------|------|
| `pool_nomination.py` | 模块切分、能量、写池提名 |
| `choice_signals.py` | 连接、selection field、自适应裁决 |
| `evidence.py` | 早选择 + nominator；label 禁令 |
| `multi_strength.py` | 多强比较与路径应用 |
| `sequence_signals.py` | 组相似度、VAR / numbered |
| `evidence_completion.py` | candidate 优先 includes |
| `tools/run_failed_types_two_each.py` | 失败族两题重放 |

---

## 6. 重放

```powershell
python -m unittest tests.unit.test_pool_nomination tests.unit.test_option_signal_connect tests.unit.test_selection_label_never_answers tests.unit.test_module_winner_adjudication -q
python tools/run_failed_types_two_each.py --out output/failed-types-two-each-<tag>
```

需要 bound 模型：`mistral-24b-valhalla-q4` @ `http://127.0.0.1:18082/v1`。

---

## 7. 当前实测快照（自然结构行为）

Harness：failed-types two-each（choice×2 + niah×2 + cwe×2 + vt×2）

| Family | 结果 |
|--------|------|
| niah | 2/2 |
| cwe | 2/2 |
| vt | 2/2 |
| longbench_choice | 1/2（C 对；D 错为 B） |
| **合计** | **7/8** |

本地产物目录：`output/failed-types-two-each-natural-arch-20261128-132020`（不入库）。

---

## 8. 本题为何错：choice gold D → 答 B

Item：`66f2e0bc821e116aacb2bf37`  
Gold：**D**（Ginsburg 不支持「仅对女性的产假」叙事）  
系统输出：**B**（Ginsburg 认为女性因国家与法律而受歧视）

### 8.1 不是什么问题

- 不是暗区粘连：China / Ginsburg 已分成多个模块（本跑 `n_modules = 4`）。
- 不是 label lock：`winner_label` 只作路径身份；官方答案来自 Writer（thought 亦为 B）。
- 不是写池没进 Ginsburg：赢家路径 indexes 落在 Ginsburg 半边（约 45–95）。

### 8.2 实际机制

实测 selection field（`weak_link_thesis`）：

| 选项 | 结构强度 | 连接质量和 | 成员数 | 主模块 weak_link |
|------|----------|------------|--------|------------------|
| **B** | 54.95 | **273** | **39** | 1.0 |
| **D** | 54.95 | 7 | 1 | 1.0 |
| A | 38.31 | 75 | 9 | ~0.90 |
| C | 38.31 | 30 | 3 | ~0.90 |

1. **B 与 D 落在同一高能量 Ginsburg 模块** → 结构强度完全相同（强度 = 主模块能量，不论题特异度）。
2. 强度打平后，排序次键是 **`pre_score` / 连接质量和** → B 的泛化「平等/歧视」表述连上大量 Ginsburg 行（39 行 / 273），D 的「产假/非仅女性」表述只连上 1 行 / 7。
3. 裁决因此 **decisive 选 B 路径**；Writer 在该路径上读出 **B**，与 probe/thought leading 一致。

```mermaid
flowchart TD
  BD["B 与 D 同属 Ginsburg 模块"] --> EQ["结构强度相等"]
  EQ --> TB["次键: connect / pre_score"]
  TB --> WIN["B 连接面远宽于 D"]
  WIN --> PATH["winner path = B 成员"]
  PATH --> W["Writer → B"]
```

### 8.3 根因一句话

**结构强度按模块算，不能区分同模块内的两个论题；退回连接质量和时，宽泛论题 B 压过精确论题 D；Writer 跟随宽泛路径。**

下一步若要修，应落在「同模块内论题如何用连接特异性分胜负」或「Writer 在多论题并存时的读义」，而不是再加绝对地板参数。
