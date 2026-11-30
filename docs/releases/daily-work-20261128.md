# 今日工作总结 — 2026-11-28

**版本：** Official Ask **v20261128.4**  
**分支：** `feat/mcq-option-signals-temp-joint-strength-20261127`  
**主文档：** [`docs/TECH_OFFICIAL_ASK_SIGNAL_ARCHITECTURE.md`](../TECH_OFFICIAL_ASK_SIGNAL_ARCHITECTURE.md)（当前链路唯一详述）

---

## 一句话

v2 定版：Fate 选路径、Writer 作答、LLM probe = 强参考，可靠基线 **7/8**（历史）。
v4 现行：Fate 独占放出、**Writer 已取消**；Fate 被动形成答案集，绑定 LLM 对所有题只做 process 信号；选项信号放行时作答或补齐；联合强度走 Fate 方程 + LLM process + writer 评分一路。v4 重放见下。

---

## 当天做了什么

1. **取消暗区** → 信号模块切分 + 纯结构能量进同一写池  
2. **选项连接** → Fate/Jaccard + 排他；删 stems/floors/揉分  
3. **旋钮自然化** → 无 HEADER/WEAK/FIELD/SELECTION 人为帽  
4. **晚间架构（v2 历史）** → `set_folded` 集合折路径；`llm_judgment_strong_reference` 强参考  
5. **文档** → TECH 升为主链路；release 笔记改为摘要指针  
6. **v4 现行** → 答案集 + LLM process 信号；Writer 取消；流锁定；schema 复读闸门；选项放行时作答/补齐  

## 实测

| 项 | 结果 |
|----|------|
| failed-types two-each | **7/8**（C✓；D→B） |
| 单题 D `66f2e0bc`（v2 历史） | probe leading=**B**；强参考跟 B（非 Writer 翻盘，v4 已无强参考） |

## 重放

```powershell
# v4 现行（结果以 output/.../summary.json 为准，output 不入库）
python tools/run_failed_types_two_each.py --out output/failed-types-two-each-v4-20261130
python tools/run_one_choice_item.py 66f2e0bc821e116aacb2bf37 output/one-choice-v4-<tag>
# v2 历史命令：output/failed-types-two-each-*，仅作对照
```

> 7/8 是 v20261128.2 历史基线；v4 2026-11-30 实跑 **6/8**（choice 0/2，其余各 2/2），
> 严格验证 pilot `COMPLETE / VALID`、142/142、0 error。
> 详见 [`official-ask-v20261128-v4-verification.md`](official-ask-v20261128-v4-verification.md)。

## 提交

- `c2c0e9a` 自然结构能量 + 架构初稿  
- `8a78075` 集合折信号 + LLM 强参考（v2 历史）+ 文档同步  
