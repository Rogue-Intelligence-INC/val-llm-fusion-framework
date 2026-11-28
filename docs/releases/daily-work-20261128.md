# 今日工作总结 — 2026-11-28

## 一句话

Official Ask 写成「Fate 选路径 + Writer 做答」；写池改为 **probe ⊕ 信号模块（取消暗区）**；选项侧加 **信号连接 + 自适应裁决**；清掉人为连接 hack 后可靠基线 **7/8**。

---

## 目标与规则

- 弃用 hybrid；Fate 唯一放出；前台核对 / 纠正 / 补齐
- `apply_winner_fate_answer`：选路径，不是单独做答；`winner_label` 永不做答
- 强度优先于打分；模块结构能量裁决；参数属于设计公式，不为刷分改连接旋钮
- 不自动 commit；按要求版本化并 push

---

## 做了什么

### 1. 取消暗区 → 信号模块

- 删 probe-dark `valhalla_field_signal`（曾把 China 文末粘 Ginsburg）
- `detect_signal_modules`：重复短标题切分 → 各得 `sig_group_`
- 能量 = completeness × (WEAK_FLOOR + weak_link×GAIN)
- 路径按行能量（probe⊕org）排序进**同一**写池

### 2. 选项信号

- 连接：Fate claim-probe 优先；unbound 纯 Jaccard
- 排他成员；平坦预分用连接质量替换（不揉分）
- 自适应：≥2 模块 → weak_link_thesis；否则 multi_strong_set（不 thesis 排序）
- `groups_highly_similar`：成员不相交不算 similar
- **清掉** stems / aliases / sim floors / Fate↔connect blend（人为 hack）

### 3. Label lock 禁令

- Selection 路径禁止 `path_hint` / `winner_label` 进官方答案
- 仅 numbered / assign 结构 readout 可纠正集合题形式

### 4. 实测

| 阶段 | 分数 | 备注 |
|------|------|------|
| 模块写池峰值 | 7/8 | D: A→B |
| 连接 hack 历史 | 8/8 | **不可靠** |
| **清 hack · 保留模块（本轮）** | **7/8** | C✓ D→B；niah/cwe/vt 满 |

产物：`output/failed-types-two-each-post-strip-20261128-130501`

---

## 设计 vs hack 对照

| 保留（设计） | 删除（hack） |
|--------------|--------------|
| 模块切分 / 能量公式 / FIELD_REPS | OPTION_SIM_FLOOR / Fate connect floor |
| 单写池 module_signal | stems / aliases / stop / bigram |
| 自适应 weak_link vs multi_strong_set | Fate↔connect 揉分 |
| SELECTION_GROUP_FLOOR | member cap 人为截断 |
| label 永不做答 | — |

---

## 文档与重放

- 详述 + 图表：`docs/releases/official-ask-v20261128.md`
- 重放：`python tools/run_failed_types_two_each.py --out output/failed-types-two-each-<tag>`
