# 信号主体动态分页 / Signal-first dynamic paging / シグナル主体の動的ページング

日期 / Date / 日付：2026-11-30
模式：natural structure field（默认主链路；分页默认开启，显式 falsy 回退全量读取）

---

## 中文

### 背景

长文本已经能按窗口切分并批量赋值，但超长语料仍有两个结构性问题：

1. 几百甚至上千个 signal unit 会线性进入 prompt，弱模型在噪声里丢锚点；
2. 真正需要同时出现的互补 contrast 窗口，可能根本不在同一批有效视野里。

这不是“再塞更多 token”，而是让场只加载当前有重力的信号。

### 实现

1. **纯索引层 `valhalla_server/signal_store.py`**
   - 不可变 signal unit 索引：`id / seq_index / line_index / offset / signal_id / text / tokens`。
   - page-in 提名融合：field_retrieval 的 answer/choice 排序、option-exclusive anchors、contrast cue、exact-id / structure group 连接、已加载高能量单元的邻接与互补侧。
   - 模块不调用模型、不写 `best` / `winner` / `answer`，只返回下一步要加载的 unit id。

2. **可选分页链路**
   - 默认启用；显式 `VALHALLA_DYNAMIC_SIGNAL_PAGING=0/false/no/off` 才回退到全量读取与字符切窗。
   - `VALHALLA_SIGNAL_PAGE_SIZE`（默认 12）、`VALHALLA_SIGNAL_MAX_PAGES`（默认 8）控制每页数量和总页数。
   - 每页仍走原来的 `_assign_batch` / Fate 赋值；只有已加载 unit 进入场计算与约束形成，
     未加载文本不会经 retrieval prior / anchor 复活。
   - 分页完全失败时回退原来的全量读取。

3. **token-aware 切窗**
   - 分页模式下长行用绑定的 tokenizer 按预算切窗，避免单行超过 prompt batch。
   - `VALHALLA_STRUCTURE_UNIT_TOKENS` 可覆盖；缺省取 `PROMPT_TOKEN_BUDGET // 2` 并夹在 256..900。
   - 默认模式仍使用 `VALHALLA_STRUCTURE_WINDOW_CHARS`，不调用 tokenizer。

4. **session sidecar**
   - sessions 表新增 `signal_index` 列，按 `(tenant, session_id, model)` 隔离。
   - sidecar 保存 corpus fingerprint、unit 索引和按 query fingerprint 缓存的赋值结果。
   - 同一会话、同一语料、同一问题再问时复用已加载信号；语料变化自动失效。

### 不变量

- winner / label / answer 仍只由 Fate 场塌缩在最终 readout 前形成；LLM 与补强不反向锁定。
- 未加载 unit 不进入成场与 readout；retrieval prior / anchor 也不能让它复活。
- 单边 contrast 窗口不成 basin；无 fixed bonus。
- flat / `position_monotonic_fate_equation` 不直接成 winner。
- choice near-name 只作诊断；NIAH exact-id abstain 闸门不放宽。
- 默认自然结构场仍是主模式，显式 `0/false/no/off` 仍可回退。

### 验证

- **单测**：`python -m unittest discover -s tests/unit -t . -q` → 371/371 OK。新增
  `tests/unit/test_signal_store.py` 17/17：索引序列化与 corpus 变更失效、exact-id
  首屏、裸行号不做锚点、choice 互补侧提名、store 不持有 answer/winner、token 切窗与
  预算夹紧、默认字符窗不调用 tokenizer、sidecar 租户隔离/drop/旧库迁移、默认开启只评分
  loaded units、未加载 unit 不成 winner、同会话复用、多问题缓存保留、分页失败回退
  全量读取、默认全量读取不变、sidecar 参数转发。

- **同模型端到端对照**（qwen2.5-0.5b，18083，启动参数 `-c 40960`、服务端报告 `n_ctx=32768`，10 题 = 6 choice + 4 RULER，
  `VALHALLA_SKIP_FATE_PROBE=1`）：
  - 关闭分页 `output/dynamic-paging-off-final-20261130`：**4/10**（choice 1/6、RULER 3/4），
    392 calls，prompt tokens 2,026,940，`error_calls=0`。
  - 开启分页 `output/dynamic-paging-on-final-20261130`：**6/10**（choice 2/6、RULER 4/4），
    430 calls，prompt tokens 1,069,484（约下降 47%），`error_calls=0`，无 context overflow。
- 分页元数据：大语料按默认 `8 × 12 = 96` units 上限加载（如 3185 units 加载 48、
  2030 units 加载 96），短语料全量加载；`sidecar_saved=true`，重复问题可
  `reused=true`（单测覆盖）。
- 相对基线，`66f3ad93821e116aacb2e29f`（choice）和 `32768-niah_single_2-2`（NIAH）
  由错转对；其余题目保持原判定或仍保守 abstain，NIAH exact-id 闸门未放宽。
  `66f3ad...` 的 calls 由 301 增至 342，来自 token 窗口产生更多 unit 后的 4 页
  重力提名；prompt tokens 由 861,651 降至 561,708，总量显著下降。

---

## English

### Background

Long lines can already be windowed and scored in batches, but very long
corpora still have two structural problems:

1. hundreds or thousands of signal units are scanned linearly, so a small
   model loses anchors in noise;
2. two complementary contrast windows that must co-occur may never land in
   the same effective view.

The fix is not “more tokens” — it is loading only the signals that currently
carry field gravity.

### Implementation

1. **Pure index layer `valhalla_server/signal_store.py`**
   - Immutable signal-unit index (`id / seq_index / line_index / offset /
     signal_id / text / tokens`).
   - Page-in nomination fuses field_retrieval answer/choice rankings,
     option-exclusive anchors, contrast cues, exact-id / structure-group
     connections, and adjacency/complement around loaded high-energy units.
   - The module never calls the model and never writes `best`, `winner` or
     `answer`; it only returns unit ids for the next batch.

2. **Default-on paging path**
   - Enabled by default; only explicit `VALHALLA_DYNAMIC_SIGNAL_PAGING=0/false/no/off`
     falls back to the old full read and char windows.
   - `VALHALLA_SIGNAL_PAGE_SIZE` (default 12) and
     `VALHALLA_SIGNAL_MAX_PAGES` (default 8) bound the work.
   - Every page still uses the ordinary `_assign_batch` / Fate assignment.
     Only loaded units enter field computation and constraint formation;
     unloaded text cannot return through retrieval priors or anchors.
     A total paging failure falls back to the full read.

3. **Token-aware windows**
   - In paging mode long lines are split with the bound tokenizer so a single
     unit cannot exceed a prompt batch.
   - `VALHALLA_STRUCTURE_UNIT_TOKENS` overrides the default of
     `PROMPT_TOKEN_BUDGET // 2`, clamped to 256..900.
   - The default mode still uses `VALHALLA_STRUCTURE_WINDOW_CHARS` and does
     not call the tokenizer.

4. **Session sidecar**
   - A `signal_index` column is added to sessions, isolated by
     `(tenant, session_id, model)`.
   - It stores a corpus fingerprint, the unit index, and assignments cached
     by query fingerprint.
   - Re-asking the same question on the same corpus reuses loaded signals;
     a changed corpus invalidates the sidecar.

### Invariants

- Winner / label / answer are still formed by field collapse before the final
  readout; the LLM and completion never lock them afterwards.
- Unloaded units never re-enter field formation or readout through retrieval
  priors or anchors.
- A single contrast window is not a basin; there is no fixed bonus.
- Flat / `position_monotonic_fate_equation` assignments do not become winners.
- Choice near-name stays diagnostic; the NIAH exact-id abstain gate is unchanged.
- Natural structure field remains the default; explicit
  `0/false/no/off` still opts out.

### Verification

- **Unit tests**: `python -m unittest discover -s tests/unit -t . -q` → 371/371 OK.
  The new `tests/unit/test_signal_store.py` is 17/17: index round-trip and corpus
  invalidation, exact-id first page, bare line number is not an anchor, complementary
  choice candidate, no answer / winner state in the store, token windows and budget
  clamp, default char windows without tokenizer, sidecar tenant isolation / drop /
  legacy migration, default-on loads only scored units, unloaded units cannot win,
  second-turn reuse, multi-question cache retention, paging failure falls back to
  the full read, unchanged default full read, sidecar argument forwarding.
- **Same-model end-to-end comparison** (qwen2.5-0.5b on port 18083, launched with
  `-c 40960` but reporting `n_ctx=32768`,
  10 items = 6 choice + 4 RULER, `VALHALLA_SKIP_FATE_PROBE=1`):
  - paging off `output/dynamic-paging-off-final-20261130`: **4/10** (choice 1/6,
    RULER 3/4), 392 calls, 2,026,940 prompt tokens, `error_calls=0`.
  - paging on `output/dynamic-paging-on-final-20261130`: **6/10** (choice 2/6,
    RULER 4/4), 430 calls, 1,069,484 prompt tokens (about -47%),
    `error_calls=0`, no context overflow.
- Paging metadata: large corpora stay within the default `8 × 12 = 96` loaded
  units (e.g. 48 of 3185, 96 of 2030), short corpora load fully;
  `sidecar_saved=true`, repeated questions can set `reused=true` (covered by unit
  tests).
- Versus baseline, `66f3ad93821e116aacb2e29f` (choice) and
  `32768-niah_single_2-2` (NIAH) flip from wrong to correct; the other items keep
  their verdicts or remain conservatively abstaining. The NIAH exact-id gate is
  unchanged. Calls on `66f3ad...` rise from 301 to 342 due to 4 gravity pages over
  more token-window units; prompt tokens fall from 861,651 to 561,708.

---

## 日本語

### 背景

長文は既にウィンドウ分割とバッチ採点に対応していますが、超長コーパスには
まだ二つの構造問題があります。

1. 数百〜数千の signal unit が直線的に prompt に入り、小規模モデルが
   ノイズ中でアンカーを失う。
2. 同時に必要な互补 contrast ウィンドウが、同じ有効視野に入らないことがある。

必要なのは「さらに token を詰める」ことではなく、場の重力を持つ信号だけを
読み込むことです。

### 実装

1. **純粋インデックス層 `valhalla_server/signal_store.py`**
   - 不変の signal unit インデックス（`id / seq_index / line_index / offset /
     signal_id / text / tokens`）。
   - page-in 候補は field_retrieval の answer/choice ランキング、選択肢独占
     アンカー、contrast cue、exact-id / structure group 接続、読み込み済み
     高エネルギー単位の隣接・互补側を融合します。
   - モデルを呼ばず、`best` / `winner` / `answer` も書きません。次に読む
     unit id だけを返します。

2. **既定で有効なページング経路**
   - 既定で有効。明示的な `VALHALLA_DYNAMIC_SIGNAL_PAGING=0/false/no/off` のときだけ
     旧来の全量読み込みと文字ウィンドウへ戻ります。
   - `VALHALLA_SIGNAL_PAGE_SIZE`（既定 12）と
     `VALHALLA_SIGNAL_MAX_PAGES`（既定 8）で作業量を制限します。
   - 各ページは従来の `_assign_batch` / Fate 割り当てを使います。場計算と制約形成に
     入るのは読み込み済み unit だけであり、未読テキストは retrieval prior / anchor
     を通じて復活しません。全ページ失敗時は全量読み込みへフォールバックします。

3. **token-aware ウィンドウ**
   - ページング時は束縛 tokenizer で長行を分割し、1 unit が prompt batch を
     超えないようにします。
   - `VALHALLA_STRUCTURE_UNIT_TOKENS` で上書き可能。既定は
     `PROMPT_TOKEN_BUDGET // 2` を 256..900 に制限した値です。
   - 既定モードは `VALHALLA_STRUCTURE_WINDOW_CHARS` のままで、tokenizer を
     呼びません。

4. **セッション sidecar**
   - sessions テーブルに `signal_index` 列を追加し、
     `(tenant, session_id, model)` で分離します。
   - corpus fingerprint、unit インデックス、query fingerprint ごとの割り当て
     を保存します。同じコーパス・同じ質問なら再利用し、コーパス変更時は
     自動的に無効化します。

### 不変条件

- winner / label / answer は最終 readout 前に場の崩壊で形成され、LLM と
  補強は事後にロックしません。
- 未読 unit は retrieval prior / anchor を通じて成場や readout に再参加しません。
- 片側の contrast ウィンドウは basin にならず、固定 bonus もありません。
- flat / `position_monotonic_fate_equation` は直接 winner になりません。
- choice の near-name は診断のみ。NIAH の exact-id abstain ゲートは不変です。
- 自然構造場が既定の主モードのままです。

### 検証

- **単体テスト**：`python -m unittest discover -s tests/unit -t . -q` → 371/371 OK。
  新しい `tests/unit/test_signal_store.py` は 17/17：インデックス保存とコーパス変更
  無効化、exact-id 最優先、裸の行番号はアンカーにしない、choice の互补側候補、
  store に answer/winner を持たないこと、token 分割と予算のクランプ、既定の文字
  ウィンドウでは tokenizer を呼ばないこと、sidecar のテナント分離/drop/旧 DB 移行、
  既定有効で loaded unit のみ採点、未読 unit は winner にならない、同一セッションで
  再利用、複数質問のキャッシュ保持、ページング失敗時の全量読み込みフォールバック、
  既定の全量読み込み不変、sidecar 引数転送。

- **同一モデルの End-to-End 対照**（qwen2.5-0.5b、18083、起動引数 `-c 40960`・サーバ報告 `n_ctx=32768`、10 問 =
  choice 6 + RULER 4、`VALHALLA_SKIP_FATE_PROBE=1`）：
  - ページング off `output/dynamic-paging-off-final-20261130`：**4/10**（choice 1/6、
    RULER 3/4）、392 calls、prompt tokens 2,026,940、`error_calls=0`。
  - ページング on `output/dynamic-paging-on-final-20261130`：**6/10**（choice 2/6、
    RULER 4/4）、430 calls、prompt tokens 1,069,484（約 47% 減）、`error_calls=0`、
    context overflow なし。
- ページング情報：長コーパスは既定の `8 × 12 = 96` unit が上限（3185 unit 中 48、
  2030 unit 中 96 など）、短いコーパスは全量。`sidecar_saved=true`、同じ質問の
  再実行では `reused=true`（単体テストで確認）。
- ベースラインに対して `66f3ad93821e116aacb2e29f`（choice）と
  `32768-niah_single_2-2`（NIAH）が誤答から正答へ変化。他は判定を維持するか、
  保守的に abstain のままで、NIAH の exact-id ゲートは不変です。
  `66f3ad...` の calls は 301 から 342 に増えますが、これは token ウィンドウで増えた
  unit への 4 ページ重力提名によるものです。prompt tokens は 861,651 から 561,708 へ
  減少しました。
