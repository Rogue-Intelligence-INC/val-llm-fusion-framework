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
| 清 hack · 保留模块 | 7/8 | C✓ D→B |
| **旋钮→自然结构（本轮）** | **7/8** | 同分；无 floor/gain/cap |

产物：`output/failed-types-two-each-natural-arch-*`

---

## 设计 vs hack 对照

| 通用结构行为 | 已删除（hack / 旋钮） |
|--------------|----------------------|
| 最稀有重复行切模块 | `HEADER_MAX` / `MIN_MODULE` |
| `completeness × weak_link` | `WEAK_FLOOR` / `GAIN` / 双权重 |
| probe ∪ org≥均值；字典序排序 | `FIELD_REPS` / `/15` / `probe×10` |
| decisive = strength>0 + 成员 | `SELECTION_GROUP_FLOOR` |
| 单写池 + 自适应裁决 | stems / floors / Fate↔connect 揉分 |
| label 永不做答 | — |

---

## 文档与重放

- 详述 + 图表：`docs/releases/official-ask-v20261128.md`
- 重放：`python tools/run_failed_types_two_each.py --out output/failed-types-two-each-<tag>`
