# 动态分页改为默认开启 / Dynamic paging default-on / 動的ページングの既定有効化

日期 / Date / 日付：2026-11-30
模式：natural structure field（默认主链路；分页现在默认开启）

---

## 中文

### 变更

1. **默认开启**：`structure_signal_field._paging_enabled()` 改为 `feature_flags.enabled("VALHALLA_DYNAMIC_SIGNAL_PAGING", default=True)`。未设置或空值时按场重力分页；显式 `0/false/no/off` 才回退全量读取、字符切窗，并且不注入 `signal_paging` 元数据。
2. **单页快路径**：当语料切窗后 `units <= VALHALLA_SIGNAL_PAGE_SIZE` 时直接加载全部 unit，跳过 nominator 与 exact-id / structure-group 连接扫描；一页本来就要全读，不必再排序。
3. **sidecar 命中快路径**：同一 query 命中 sidecar 缓存时，连 exact-id / structure-group 扫描也跳过，直接复用已赋值 unit。
4. 既有不变量不变：sidecar 按 corpus fingerprint 绑定、query hash 缓存、租户隔离、session drop 清理；未加载 unit 不进入成场与 readout；winner / label / answer 仍只由 Fate 场塌缩形成；NIAH exact-id 闸门不放宽。

### 优化收益

- 普通任务不再需要显式设 env 就能获得 token / KV 压力下降；短任务也不会因为分页引入多余提名开销。
- 这里只卸载“未加载的 signal text”，不卸载模型权重。模型占用仍需服务层处理。

### 验证

- 单测：`python -m unittest discover -s tests/unit -t . -q` → **379 tests OK**；`git diff --check` 无错误。
- 新增守卫：默认开启、`0/false/no/off` 显式回退、单页语料不调用 nominator。
- 同模型端到端（qwen2.5-0.5b，18083，`VALHALLA_SKIP_FATE_PROBE=1`，choice `66f3ad93821e116aacb2e29f` + NIAH `32768-niah_single_2-2`）：
  - **默认开启（未设 env）** `output/default-on-regression-20261130`：2/2 正确，30 calls，`error_calls=0`，prompt tokens **103,091**，最大单条 prompt 13,225。
  - **显式关闭（`VALHALLA_DYNAMIC_SIGNAL_PAGING=0`）** `output/default-off-regression-20261130`：0/2，676 calls，`error_calls=0`，prompt tokens **1,042,121**，最大单条 prompt 27,810；choice 判成 B，NIAH abstain。
  - 对照：默认开启把 prompt tokens 降到约 **1/10.1**、calls 降到约 **1/22.5**，并保持两题正确。
- 历史 10 题对照仍成立：off 4/10、2,026,940 prompt tokens；on 6/10、1,069,484 prompt tokens（约 -47%）。真超窗 off 曾出现 46,661 token 请求被 `n_ctx=32768` 拒绝，on 最大单条 12,075 token 且召回正确。
- 所有新验证输出均写入新目录，未覆盖旧结果。

---

## English

### Changes

1. **Default-on.** `structure_signal_field._paging_enabled()` now uses
   `feature_flags.enabled("VALHALLA_DYNAMIC_SIGNAL_PAGING", default=True)`.
   Unset or empty values page by field gravity; only explicit
   `0/false/no/off` falls back to the full read, char windows, and no
   `signal_paging` metadata.
2. **Single-page fast path.** When the windowed corpus has
   `units <= VALHALLA_SIGNAL_PAGE_SIZE`, all units are loaded directly; the
   nominator and the exact-id / structure-group scans are skipped because one
   page would load everything anyway.
3. **Sidecar-hit fast path.** When a query hits the sidecar cache, the
   connection scans are skipped too and the already-assigned units are reused.
4. All invariants remain: corpus-fingerprint-bound sidecars, query-hash
   caching, tenant isolation, session-drop cleanup, no unloaded unit in the
   field or readout, Fate-score-only collapse, and the unchanged NIAH gate.

### Why

- Ordinary tasks now get lower prompt / KV pressure without setting an env
  var, while short tasks avoid extra nomination overhead.
- This only unloads signal text, not model weights; model memory still needs
  a service-level decision.

### Verification

- Unit tests: `python -m unittest discover -s tests/unit -t . -q` →
  **379 tests OK**; `git diff --check` clean.
- New guards: default-on, explicit `0/false/no/off` fallback, and a
  single-page corpus that must not call the nominator.
- Same-model end-to-end (qwen2.5-0.5b on 18083,
  `VALHALLA_SKIP_FATE_PROBE=1`, choice `66f3ad93821e116aacb2e29f` + NIAH
  `32768-niah_single_2-2`):
  - **Default on (env unset)** `output/default-on-regression-20261130`:
    2/2 correct, 30 calls, `error_calls=0`, **103,091** prompt tokens,
    largest prompt 13,225.
  - **Explicit off (`VALHALLA_DYNAMIC_SIGNAL_PAGING=0`)**
    `output/default-off-regression-20261130`: 0/2, 676 calls,
    `error_calls=0`, **1,042,121** prompt tokens, largest prompt 27,810;
    choice became B and NIAH abstained.
  - Default-on uses about **1/10.1** of the prompt tokens and **1/22.5** of
    the calls while keeping both items correct.
- The earlier 10-item comparison still holds: off 4/10 with 2,026,940
  prompt tokens; on 6/10 with 1,069,484 prompt tokens (~47% lower). On the
  real over-window corpus, off attempted a 46,661-token request rejected by
  `n_ctx=32768`, while on stayed at 12,075 tokens and recalled the needle.
- All new verification output uses fresh directories; no previous result was
  overwritten.

---

## 日本語

### 変更

1. **既定で有効。** `structure_signal_field._paging_enabled()` は
   `feature_flags.enabled("VALHALLA_DYNAMIC_SIGNAL_PAGING", default=True)` に
   なりました。未設定または空の場合は場の重力でページングし、明示的な
   `0/false/no/off` のときだけ全量読み・文字ウィンドウ・`signal_paging`
   メタデータなしへ戻ります。
2. **単一ページの高速経路。** ウィンドウ分割後の unit 数が
   `VALHALLA_SIGNAL_PAGE_SIZE` 以下なら、すべて直接読み込み、nominator と
   exact-id / structure-group 走査をスキップします。1 ページで全部読むため
   並べ替えが不要です。
3. **sidecar 命中の高速経路。** 同一 query が sidecar にあれば接続走査も
   スキップし、割り当て済み unit を再利用します。
4. 不変条件はそのままです：corpus fingerprint バインド、query hash キャッシュ、
   テナント分離、session drop 削除、未読 unit は場と readout に入らない、
   winner は Fate スコアのみで形成、NIAH ゲート不変。

### 狙い

- 通常タスクでも env なしで prompt / KV 圧力を下げられ、短いタスクでは
   余分な提名処理を避けられます。
- アンロードするのは signal text だけです。モデル重みはサービス側の判断が必要です。

### 検証

- 単体テスト：`python -m unittest discover -s tests/unit -t . -q` →
  **379 tests OK**。`git diff --check` はエラーなし。
- 新しいガード：既定有効、`0/false/no/off` の明示フォールバック、
  単一ページで nominator を呼ばないこと。
- 同一モデル End-to-End（qwen2.5-0.5b、18083、
  `VALHALLA_SKIP_FATE_PROBE=1`、choice `66f3ad93821e116aacb2e29f` +
  NIAH `32768-niah_single_2-2`）：
  - **既定有効（env 未設定）** `output/default-on-regression-20261130`：
    2/2 正解、30 calls、`error_calls=0`、prompt tokens **103,091**、
    最大単一 prompt 13,225。
  - **明示的 off（`VALHALLA_DYNAMIC_SIGNAL_PAGING=0`）**
    `output/default-off-regression-20261130`：0/2、676 calls、
    `error_calls=0`、prompt tokens **1,042,121**、最大単一 prompt 27,810。
    choice は B に、NIAH は棄権しました。
  - 既定有効は prompt tokens を約 **1/10.1**、calls を約 **1/22.5** に
    削減しつつ、両問とも正解を維持しました。
- 従来の 10 問対照も維持：off 4/10・2,026,940 prompt tokens、on 6/10・
  1,069,484 prompt tokens（約 -47%）。実超窓では off が 46,661 token 要求で
  `n_ctx=32768` を超過し、on は 12,075 token で needle を召回しました。
- 新しい検証出力はすべて新規ディレクトリに保存し、旧結果は上書きしていません。
