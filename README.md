# Val-LLM 拆解融合框架

**中文** | [English](README.en.md) | [日本語](README.ja.md) | [Français](README.fr.md)

`valhalla-server` —— 把任意 LLM 按层拆解、经 Fate 体系适配、与文/声/图多模态自由融合、再烘焙回权重并以结构会话服务的框架。

**定位（2026-11-14 裁定）**：Valhalla 是 **Fate 原生长时程记忆基座**——它不检索、
不生成；经验被动收敛成区块（bundle），以场强度（能量·√复杂度）抓取，由 Fate
自己的簇方程裁决"答 / 沉默"，判后学在使用时长中训练这个裁决者。它卖的是
零编造、沉默纪律与行为平稳性，不是问答准确率。它**不是**聊天记忆 API、
不是 RAG 的替代品、不参加 LoCoMo 榜单竞争（同题实测对比与边界见
`docs/VALHALLA_COMPETITIVE_COMPARISON_20261113.md`）。

**当前主链路（2026-11-30）**：默认 natural structure field + 动态分页开启；场能量只来自 Fate score，无手工同义词、固定对比 bonus、retrieval rank/anchor/answer-window 能量，LLM 补强不锁 winner/label/answer。choice 保持单次 comparative 赋值，NIAH exact-id/near-name 闸门不变。单测 **388/388**。完整英文功能介绍见 [`docs/CURRENT_CAPABILITIES_20261130.md`](docs/CURRENT_CAPABILITIES_20261130.md)。

**信号主体动态分页（2026-11-30，默认开启）**：按场重力分页加载，长行按 tokenizer 切窗，会话 sidecar 复用已赋值信号；单页语料跳过提名器。显式 `VALHALLA_DYNAMIC_SIGNAL_PAGING=0/false/no/off` 回退全量读取且不注入 `signal_paging`；winner/NIAH 闸门不变。相关变量：`VALHALLA_SIGNAL_PAGE_SIZE`（默认 12）、`VALHALLA_SIGNAL_MAX_PAGES`（默认 8）、`VALHALLA_STRUCTURE_UNIT_TOKENS`（默认 `PROMPT_TOKEN_BUDGET // 2`，夹在 256..900）。详情见 [`docs/releases/dynamic-signal-paging-20261130.md`](docs/releases/dynamic-signal-paging-20261130.md) 与 [`docs/releases/dynamic-paging-default-on-20261130.md`](docs/releases/dynamic-paging-default-on-20261130.md)。

**对话上下文模块（2026-11-30，独立旁路）**：Fate + LLM 被动检测当前话题；topic group energy 累计并衰减，反复强调升级为 core topic，多话题按 signal group 保持。`topic_context` 只喂最终回答 completion，不进 winner / judge / answer gate；按 session 持久化并随 session drop 清理；`evidence.ask()` 返回结果带 `topic_context` 供审计。

**本地解码头启动器配置（2026-11-30）**：`VALHALLA_LLAMA_NGL` 默认 `99`，`VALHALLA_LLAMA_SLEEP_IDLE_SECONDS` 默认 `-1`（禁用空闲卸载）；`GET /v1/decode-heads` 上报当前值。仅影响 modelops 本地 llama-server 启动路径，不改变官方 `model_binding`。

**实测快照（2026-11-15 本机新鲜复跑，非历史记录）**：极限 targeted 806 题
12/12、多模态 Fate-native 6/9、编造恒 0；本地版 312 轮极限核心 90/90、
陷阱 37/60、编造 0/312、窗口不变性核心跨臂逐题一致。一键复现：`reproduce.ps1 --quick`
（完整版约 15 分钟）。

**引擎同步（2026-11-15）**：本地版后续优化（碎片作用域脉冲、Fate 偏好去
重复、Stem 场 Fate 触发、Tile 时钟碎片窗口、快照去重、被动 Fate QA）已
同步部署到本服务器版本；同日统合定版再加：出口只出真（被动激活重排，
premise 毒行不再出口、只出真行）、卸载选片放宽（核心 6/8 → 8/8）。
引擎源码同步件见 [`engine/`](engine/README.md)；
新旧引擎门禁结果逐项一致（OVERALL PASS）。

按较新的 `valhalla-unified-core`（2026-07）模式部署 Valhalla。桌面端和手机端不改。

## 部署模式

- **ValhallaBase 是本体，LM 只是解码头。** 网关在本进程内解密 `valhalla_base.exe`，以 `serve` 跑在内部端口 8787（`valhalla-base-v1`），烘焙模型作为 `VALHALLA_LM_MODEL` 挂上。
- **生产参数**：`decode=hybrid`、`follow_up_decode=native_follow_up_aware`、`fate_ingress_routing=quad_cycle`、`fate_qa_feedback=true`、`VALHALLA_DYNAMIC_CORPUS_FRAGMENTS=1`。open 走 native，mcq 走 LM 头。
- **会话按租户隔离（2026-11-16）**：会话键是（租户, session_id, 模型）。租户由 API Key 决定，session_id 取请求头 `X-Session-Id` 或请求体 `session_id`（缺省 `default`）。会话存 SQLite（`data/sessions.db`），重启不丢。多 Key、配额、限流与明文缓存清理见 [`docs/SERVER_TENANCY.md`](docs/SERVER_TENANCY.md)。
- **Fate 裁决优先**：每题的 `fog_decision`（emit/abstain/defer）由引擎给出，网关必须执行——判 abstain 时返回“根据已摄入的资料无法确定。”，不再把检索文本硬发给用户；裁决记录在响应的 `valhalla.fog_decision` 里。
- **24B 混合解码头（valhalla-transformer 路线）**：Fate 放行后，可由 Mistral-24B 只根据 Valhalla 检索到的证据行生成干净答案（`valhalla_server/mistral_head.py`，llama.cpp 服务在 18080，环境变量 `VALHALLA_MISTRAL_URL` / `VALHALLA_DECODE_HEAD=mistral`）。解码头不看全语料、无权推翻 Fate 的 abstain；不可达时回退原生文本。

## 生产管线（POST /v1/pipeline）

1. 分解：一个 LM 按层深四分（Q0→Hub、Q1→Tile、Q2→Stem、Q3→Hub），`valhalla_model_fate` 多轮适配。
2. 融合：同一样本的文本/音频/图像端口在**同一个** Triad 会话里交错脉冲，不隔离、不预设路由（`valhalla_trimodal_incubate`，`valhalla-free-multimodal-fusion-v3`）。
3. 烘焙：结构写入基础模型生成新检查点，原模型不动；产物带模型卡和 `.gitattributes`（finalize 模式），命名 `*-Unified-Core-v1-test-s{strength}`。
4. 加密：引擎和权重在磁盘上都是 VALENC1（`runtime/*.enc`、`data/vault/<model>/model.safetensors.enc`），只在本进程缓存里解密，退出时清除。

## 模型处理自动化（modelops）

Valhalla 对 LM 的整条处理链已程式化为服务端作业，一次提交全自动跑完：

**校验 → 分解（按层深四分）→ Fate 适配 → 三模态融合 → Tier A 烘焙 → GGUF 转换 → 量化 → 部署解码头 → 验证（有据题+陷阱题）→ 注册**

- API：`POST /v1/modelops`，参数 `model_id`、`base_model`（HF 模型目录）、`strength`（默认 0.08）、`quant`（默认 Q4_K_M）、可选 `samples`（烘焙语料，缺省用通用样本，绝不自动用调用方测试数据）、`deploy`（默认 true）；进度查 `GET /v1/jobs/<id>`。
- 解码头注册表：`GET /v1/decode-heads`（含每个头的权重变化、Fate 适配记录、GGUF 哈希）；`POST /v1/decode-heads/<id>/deploy` 一键切换线上解码头（llama-server 由服务端托管）。
- CLI：`python -m valhalla_server modelops <head_id> --base <模型目录> [--strength 0.08] [--quant Q4_K_M] [--no-deploy]`
- 大模型走分片级烘焙（`bake_mistral`，其余分片硬链接）；小模型自动走 `bake_runner`。产物 GGUF 与 HF 目录落在基础模型同级目录，命名 `<base>-Valhalla-s<strength>`。

2026-11-13 已用此链自动重跑 Mistral-24B 全流程并通过部署后验证（job `mistral24-auto-v1`）。

## 归档

2026-11-13 全部实测与优化成果已归档：[`archive/20261113-mistral24-fullopt/`](archive/20261113-mistral24-fullopt/ARCHIVE_INDEX.md)（另有同名 zip），含报告、逐题原始数据、日志、分解/融合工件与模型哈希索引。

## 竞品与持续优化对比

详细指标对比（同题实测 / 内部协议 / 厂商自报三档口径，含持续优化能力专章）：[`docs/VALHALLA_COMPETITIVE_COMPARISON_20261113.md`](docs/VALHALLA_COMPETITIVE_COMPARISON_20261113.md)

Mistral 24B 本机实测（幻觉 / 上下文 / 主题漂移独有点裁定）：[`docs/MISTRAL24_VS_VALHALLA_UNIQUE_POINTS_20261113.md`](docs/MISTRAL24_VS_VALHALLA_UNIQUE_POINTS_20261113.md)，原始数据在 `tests/results_unique_points/`。

## 接口（http://127.0.0.1:8780）

- `GET /health`
- `GET /v1/runtime` 引擎加密状态
- `GET /v1/models` 已发布模型及链接
- `POST /v1/pipeline` 生产一个模型，返回 `job_id`；`GET /v1/jobs/<id>` 看进度
- `POST /v1/models/<id>/chat/completions` 调用（ValhallaBase 本体 + 该烘焙模型作解码头）
- `POST /v1/chat/completions` 同上，`model` 字段选模型
- `POST /v1/infer` 原始 `valhalla-base-v1` 透传到内部运行时

设 `VALHALLA_SERVER_KEY` 后，除 `/health` 外都要 `Authorization: Bearer <key>`。

```bat
启动.bat
"C:\Ai\Valhalla-main\.venv-llm\Scripts\python.exe" -m valhalla_server build unified-core-v1
```
