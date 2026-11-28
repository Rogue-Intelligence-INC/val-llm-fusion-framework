# 今日工作总结 — 2026-11-28

**版本：** Official Ask **v20261128.2**  
**分支：** `feat/mcq-option-signals-temp-joint-strength-20261127`  
**主文档：** [`docs/TECH_OFFICIAL_ASK_SIGNAL_ARCHITECTURE.md`](../TECH_OFFICIAL_ASK_SIGNAL_ARCHITECTURE.md)（当前链路唯一详述）

---

## 一句话

Fate 选路径、Writer 作答；写池 = probe ⊕ 信号模块（无暗区）；选项连接清掉人为 hack；晚间定版：**有胜者放行 / 集合折一信号放行 / 无路径据答**；**LLM probe = 强参考**。可靠基线 **7/8**。

---

## 当天做了什么

1. **取消暗区** → 信号模块切分 + 纯结构能量进同一写池  
2. **选项连接** → Fate/Jaccard + 排他；删 stems/floors/揉分  
3. **旋钮自然化** → 无 HEADER/WEAK/FIELD/SELECTION 人为帽  
4. **晚间架构** → `set_folded` 集合折路径；`llm_judgment_strong_reference`  
5. **文档** → TECH 升为 v20261128.2 主链路；release 笔记改为摘要指针  

## 实测

| 项 | 结果 |
|----|------|
| failed-types two-each | **7/8**（C✓；D→B） |
| 单题 D `66f2e0bc` | probe leading=**B**；强参考跟 B（非 Writer 翻盘） |

## 重放

```powershell
python tools/run_failed_types_two_each.py --out output/failed-types-two-each-<tag>
python tools/run_one_choice_item.py 66f2e0bc821e116aacb2bf37 output/one-choice-<tag>
```

## 提交

- `c2c0e9a` 自然结构能量 + 架构初稿  
- `8a78075` 集合折信号 + LLM 强参考 + 文档同步  
