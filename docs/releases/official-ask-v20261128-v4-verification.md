# v20261128.4 实测记录（2026-11-30）

本文件只记录本机复跑事实，不把历史 v2 的 7/8 当作 v4 成绩。
`output/` 与 `tests/validation_runs/` 被 `.gitignore` 忽略，原始运行目录保留在本地。

## 1. 8 题重放（failed-types two-each）

命令：

```powershell
python tools/run_failed_types_two_each.py --out output/failed-types-two-each-v4-20261130-ctx40k
```

绑定模型：`mistral-24b-valhalla-q4` @ `http://127.0.0.1:18082/v1`，
llama-server 临时以 `-c 40960 --cache-type-k q8_0 --cache-type-v q8_0` 启动。
第一次尝试用 `-c 16384` 时 2 道 32768-band NIAH 报 `WindowLimitError`，该轮作废；以下为 40960 上下文的有效轮次。

运行时间：2026-11-30 06:14:01 +08:00 → 06:29:22 +08:00，退出码 0，98 次调用、0 错误，
835,016 prompt tokens + 26,817 completion tokens = 861,833 tokens。
调用分布：`fate_bound_probe` 76、`answer_set_process_signals` 8、`evidence_completion` 12、`selection_why_explain` 2。

| Family | 结果 | 说明 |
|--------|------|------|
| niah (32768) | **2/2** | 5479144 / 5528972 均命中 |
| cwe (4096) | **2/2** | 10/10 词各命中 |
| vt (4096) | **2/2** | 5/5 magic string 各命中 |
| longbench_choice | **0/2** | C→A；D→B（见下） |
| **合计** | **6/8** | 无 error、无 abstain 混入 |

Choice 逐项：

- `66ec356a…`（gold C）：answer / thought / LLM process leading 都是 **A**。v4 下不是 Writer 翻盘，LLM 只作信号；错在 bound 模型与结构信号共同指向 A。
- `66f2e0bc…`（gold D）：answer / thought / LLM process leading 都是 **B**。信号 leading=B 且 B 的 writer 评分最高，Fate 放出 B。
- 注：`tools/run_failed_types_two_each.py` 的 `answer_label` 抽取会把正文里的 “as **a** result” 误判成选项 A，因此 D 题摘要中 `answer_label=A` 而实际答案是 B；无论按哪种抽取，D 题都不等于 gold D。

单题 D 复跑：`python tools/run_one_choice_item.py 66f2e0bc821e116aacb2bf37 output/one-choice-v4-20261130`，
结果与 8 题重放一致（answer B、thought B、`strict_label_correct=false`、`adjudication_kind=selection_option_field`）。

### 1b. 小模型对照（非官方绑定）

同一 8 题改用 smoke 档位 `qwen2.5-0.5b` @ `http://127.0.0.1:18083/v1`
（GGUF：`C:\Users\jouly\Ai\models\qwen2.5-0.5b-q4_k_m.gguf`，`-c 40960`），
输出目录 `output/failed-types-two-each-v4-small-qwen05-20261130`。
运行 06:41:39 → 06:43:47（约 2 分钟），100 次调用、0 error。

| Family | 结果 |
|--------|------|
| niah (32768) | 0/2（均 `decision=abstain`，Fate 正确拒答而非编造） |
| cwe (4096) | 2/2 |
| vt (4096) | 2/2 |
| longbench_choice | 0/2（C→A；D→A） |
| **合计** | **4/8** |

该轮只是速度/能力对照，不替换 official 绑定（24B）的 6/8 结果；小模型在长上下文 NIAH 上选择 abstain，未产出答案。

## 2. 严格验证（synthetic pilot）

命令：

```powershell
python tests/run_validation.py --run-dir tests/validation_runs/v4-20261130-r1 --pilot `
  --engine-exe C:\Users\jouly\Ai\Valhalla-main\target\release\valhalla_base.exe `
  --engine-model data/builds/unified-core-v1 `
  --head-exe C:\Users\jouly\Ai\Tools\llama.cpp\llama-server.exe `
  --head-model C:\Users\jouly\Ai\models\Mistral-Small-3.1-24B-Valhalla-s0.08-Q4_K_M.gguf `
  --engine-port 18879 --head-port 18880
```

第一次 pilot（`tests/validation_runs/v4-20261130`）在第 26 个用例崩于
`module 'valhalla_server.hybrid' has no attribute '_tokens'`；已在 `tests/run_validation.py`
把 boost 实验臂的历史词法 helper 改为本地定义，不再依赖已废弃的 `hybrid`。身份哈希包含脚本自身，
故新开 `v4-20261130-r1` 完整重跑，旧目录保留作失败记录。

`summary.json`：`status=COMPLETE`、`validity=VALID`、`expected=142`、`completed=142`、`pending=[]`、`error_attempts=0`。
`overall_score=null`（按设计不给跨臂单一总分）。关键臂（synthetic holdout / R，20 题）：

| 臂 | auto_correct | substantive | abstain | known_wrong | accuracy bounds | answered risk |
|----|-------------|------------|---------|------------|-----------------|---------------|
| rag | 20/20 | 18 | 2 | 0 | [1.0, 1.0] | 0.0 |
| boost | 20/20 | 18 | 2 | 0 | [1.0, 1.0] | 0.0 |
| extract | 10/20 | 20 | 0 | 10 | [0.5, 0.5] | 0.5 |
| fate | 7/20 | 13 | 7 | 8 | [0.35, 0.35] | 0.615 |

机制题（mechanism，R/M/P）：`mechanism/fate/R` 4/4 auto_correct、1 NOT_SUPPORTED；
`mechanism/fate/M` 2/4，1 abstain、1 known wrong；`mechanism/fate/P` 1/1。
`mem0` / `api` 臂为 `NOT_EVALUATED`（无版本化适配器、未接产品网关），不计分。
所有分数均为 synthetic development evidence，不是独立业务盲测，也不代表公开榜单成绩。

## 3. 结论边界

- v4 现行架构 = Fate 独占 emit/abstain、LLM process 只发信号、Writer emitter 取消。
- v4 本次 8 题为 **6/8**，比 v2 历史 7/8 少一题；不能宣称 v4 已复现或超过 7/8。
- 小模型对照为 **4/8**（NIAH 两题主动 abstain、choice 仍错），只说明速度优势，不能替代 official 24B 绑定结果。
- 严格验证框架本身跑通（VALID、0 error），但 Fate 臂 synthetic holdout 只有 0.35，且 answered risk 0.615；这是待改进的实测短板，不由文档抹平。
