# Official Ask v20261128 — 发布摘要

> **当前架构详述以 [`docs/TECH_OFFICIAL_ASK_SIGNAL_ARCHITECTURE.md`](../TECH_OFFICIAL_ASK_SIGNAL_ARCHITECTURE.md)（v20261128.4）为准。**  
> 本文只保留版本索引、分数与变更要点，避免与 TECH 双份维护。

| | |
|--|--|
| **当前小版本** | **v20261128.4** |
| **Branch** | `feat/mcq-option-signals-temp-joint-strength-20261127` |
| **日总结** | [`daily-work-20261128.md`](daily-work-20261128.md) |
| **可靠基线** | **v20261128.2 历史基线 7/8**（failed-types two-each）；v4 重放见下 |

| Family | Score | 备注 |
|--------|-------|------|
| niah | 2/2 | |
| cwe | 2/2 | |
| vt | 2/2 | |
| longbench_choice | 1/2 | C✓；D→B（当时 probe leading=B，v2 架构） |

历史会话中的 **8/8** 依赖已删除的连接 hack，**不可**当作当前成绩。

> **v4 注意**：上表是 v20261128.2（Writer + LLM 强参考）的成绩，不是 v20261128.4。
> v4 已取消 Writer emitter、LLM 只做 process 信号；2026-11-30 实跑为 **6/8**
> （niah/cwe/vt 各 2/2，choice 0/2），严格验证 pilot `COMPLETE / VALID`、142/142、0 error。
> 详见 [`official-ask-v20261128-v4-verification.md`](official-ask-v20261128-v4-verification.md)；
> 不要宣称 v4 已复现 7/8。

---

## 版本线

| 版本 | 要点 |
|------|------|
| **v20261128.4** | 泛选择选项信号（A/甲/模糊）必须作答或补齐；修 option_only 只建路径不答的 bug |
| v20261128.3 | Probe 证据按 Fate 信号相似度归类；去掉 12 行 / 360 字硬编码 |
| v20261128.2 | 集合折一信号放行（`set_folded`）；LLM probe = 强参考（**历史架构，v4 已取消**）；TECH 定为主文档 |
| v20261128.1 | 旋钮→自然结构（无 floor/gain/cap）；清连接 hack；模块写池 |
| v20261128.0 | 取消暗区；probe ⊕ 模块单写池；自适应选项场 |

---

## 产品规则（锁定，细节见 TECH）

1. 前台核对/纠正/补齐；Fate 唯一放出。  
2. 泛选择建成选项信号后，对应信号（A/甲/模糊）**作答或补齐**该题。  
3. fate boost + LLM process + writer 评分合一路联合信号；**LLM 只做信号、不锁答案**，Writer emitter 已取消，Fate 独占放出。  
4. 有唯一结构胜者 → 放行；无唯一 → 集合折成一路径信号再放行；无路径 → 据答。  
5. hybrid 弃用。

---

## 关键提交

| Commit | 说明 |
|--------|------|
| `cff72d0` | probe ⊕ 写池提名 |
| `eb2760d` | 模块写池 + 自适应选择；清 hack 后 7/8 |
| `c2c0e9a` | 纯结构能量；TECH 初稿 |
| `8a78075` | `set_folded` + LLM 强参考（历史架构，v4 已取消）；文档同步 |

---

## 重放

```powershell
python -m unittest tests.unit.test_pool_nomination tests.unit.test_option_signal_connect tests.unit.test_selection_label_never_answers tests.unit.test_module_winner_adjudication tests.unit.test_choice_signals -q
python tools/run_failed_types_two_each.py --out output/failed-types-two-each-<tag>
python tools/run_one_choice_item.py 66f2e0bc821e116aacb2bf37 output/one-choice-<tag>
```

Binding：`mistral-24b-valhalla-q4` @ `http://127.0.0.1:18082/v1`。本地 `output/` 不入库。
