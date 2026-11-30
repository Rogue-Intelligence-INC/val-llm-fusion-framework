# 人工先验清理与真实超窗验证 / Manual-prior cleanup and real super-window verification / 手動事前清理と実超窓検証

日期 / Date / 日付：2026-11-30
模式：natural structure field（默认主链路；`VALHALLA_STRUCTURE_FIELD` / `VALHALLA_FIELD_RETRIEVAL` 默认 true，`VALHALLA_SKIP_FATE_PROBE=1`）

---

## 中文

### 清理

1. **选项解析单一来源**：`choice_signals.parse_marked_options()` 是 A-D 选项行的唯一纯解析函数；`field_retrieval.parse_options()` 委托它，`assign_and_compute()` 只解析一次并把 `pairs` 传给分页/赋值路径。
2. **删除手工同义词与固定对比 bonus**：`_SYNONYMS` 已删除；`_expanded_terms()` 只做精确 token；`_anchor_mass()` 仍用 `SequenceMatcher`（0.82）做近词锚点，数字身份仍精确匹配；`_CONTRAST +1.5` / `+3.0` 类固定加分不再存在。
3. **场能量只来自 Fate score**：`_apply_natural_constraint()` 不再加入 retrieval rank、anchor bonus、answer-window 或问题措辞。问题点名的稀有实体只作为结构 eligibility（排除 echoed question），不改变能量；retrieval / anchor / contrast 仅作证据选择。
4. **统一 readout 闸门**：`_field_readout()` 只接受严格正优势（winner energy > 0、winner > runner、gap > 0）；取消 `What is` 单值路由和 `>=1.5 / >=0.2 / >=0.2` 固定阈值；不满足时统一 `no_strict_field_dominance` abstain。
5. **choice / NIAH 不变量**：flat / `position_monotonic_fate_equation` 不直接成 winner；choice 保持单次 comparative 赋值，不做逐选项独立 entailment；NIAH exact-id / near-name abstain 闸门未放宽；补强不写 winner / label / answer。
6. **动态分页默认开启**：未设置或空值时按场重力分页；显式 `VALHALLA_DYNAMIC_SIGNAL_PAGING=0/false/no/off` 才回退全量读取且不注入 `signal_paging`。`VALHALLA_SIGNAL_PAGE_SIZE=12`、`VALHALLA_SIGNAL_MAX_PAGES=8`、`VALHALLA_STRUCTURE_UNIT_TOKENS=max(256, min(900, PROMPT_TOKEN_BUDGET // 2))`，显式配置夹紧到 256..900；sidecar 仍按 corpus fingerprint / query hash / 租户隔离并在 session drop 时清理。

### 验证

- 单测：`python -m unittest discover -s tests/unit -t . -q` → **377 tests OK**；`git diff --check` 无错误（仅有 LF→CRLF 提示）。
- 清理后回归 `output/prior-cleanup-regression-final-20261130`：choice `66f3ad93821e116aacb2e29f` 的 `strict_label_correct=true`，NIAH `32768-niah_single_2-2` 的 `strict_set_correct=true`；30 calls、`error_calls=0`、prompt tokens 102,901。
- 真实超窗语料：单一数字身份的 NIAH，约 275k 字符 / 5 行 / 157 units，needle 为 `8149207`；绑定服务端报告 `n_ctx=32768`，测试 `PROMPT_TOKEN_BUDGET=50000`。
  - **ON** `output/superwindow-on-clean-20261130`（`VALHALLA_DYNAMIC_SIGNAL_PAGING=1`）：answer `8149207`，`gold_units_recalled=1`，`strict_set_correct=true`；10 calls、`error_calls=0`、prompt tokens 58,765，单条 prompt 最大 **12,075**。
  - **OFF** `output/superwindow-off-clean-20261130`（未设分页）：两条 `fate_structure_signal_assign` 各尝试 **46,661 tokens**，被服务端以 `exceed_context_size_error`（`n_ctx=32768`）拒绝；后续小批重试最终 abstain，9 calls、`error_calls=2`。
  - 结论：ON 把超过模型上下文的单次读取拆成可加载的 fate signal pages，并保留正确 readout；OFF 在同语料上确实触发 context overflow，不是仅靠 prompt budget 变大“假装超窗”。
- 早期含多个无关数字的合成语料会让小模型被 distractor 带偏，已改用单一数字身份语料；所有验证输出均写入新目录，未覆盖旧结果。

---

## English

### Cleanup

1. **One option parser.** `choice_signals.parse_marked_options()` is the only pure parser for A-D lines; `field_retrieval.parse_options()` delegates to it, and `assign_and_compute()` parses once and passes `pairs` to paging/assignment.
2. **No hand-written synonyms or fixed contrast bonus.** `_SYNONYMS` is gone; `_expanded_terms()` uses exact tokens only; `_anchor_mass()` keeps close-term anchoring via `SequenceMatcher` (0.82), while numeric identity stays exact; fixed `+1.5` / `+3.0` bonuses are removed.
3. **Energy is Fate score only.** `_apply_natural_constraint()` no longer adds retrieval rank, anchor bonus, answer-window search or question wording. A rare entity named by the question acts only as structural eligibility (echoed questions are excluded) and never changes energy; retrieval / anchor / contrast only select evidence.
4. **One readout gate.** `_field_readout()` accepts only strict positive dominance: winner energy > 0, winner > runner, and gap > 0. The `What is` phrase route and fixed `>=1.5 / >=0.2 / >=0.2` thresholds are removed; every weak field abstains with `no_strict_field_dominance`.
5. **Choice / NIAH invariants.** Flat / `position_monotonic_fate_equation` fields never become winners; choice keeps a single comparative assignment instead of per-option entailment; the NIAH exact-id / near-name abstain gate is unchanged; completion never writes winner / label / answer.
6. **Dynamic paging is default-on.** Unset or empty `VALHALLA_DYNAMIC_SIGNAL_PAGING` now pages by field gravity; only explicit `0/false/no/off` falls back to the full read without `signal_paging` metadata. Defaults: `VALHALLA_SIGNAL_PAGE_SIZE=12`, `VALHALLA_SIGNAL_MAX_PAGES=8`, `VALHALLA_STRUCTURE_UNIT_TOKENS=max(256, min(900, PROMPT_TOKEN_BUDGET // 2))`, with explicit values clamped to 256..900. Sidecars remain corpus-fingerprint bound, query-hash cached, tenant isolated, and dropped with the session.

### Verification

- Unit tests: `python -m unittest discover -s tests/unit -t . -q` → **377 tests OK**; `git diff --check` clean (only LF→CRLF notices).
- Post-cleanup regression `output/prior-cleanup-regression-final-20261130`: choice `66f3ad93821e116aacb2e29f` has `strict_label_correct=true`, NIAH `32768-niah_single_2-2` has `strict_set_correct=true`; 30 calls, `error_calls=0`, 102,901 prompt tokens.
- Real super-window corpus: single-identity NIAH, ~275k characters / 5 lines / 157 units, needle `8149207`; the bound server reports `n_ctx=32768`, test `PROMPT_TOKEN_BUDGET=50000`.
  - **ON** `output/superwindow-on-clean-20261130` (`VALHALLA_DYNAMIC_SIGNAL_PAGING=1`): answer `8149207`, `gold_units_recalled=1`, `strict_set_correct=true`; 10 calls, `error_calls=0`, 58,765 prompt tokens, largest single prompt **12,075**.
  - **OFF** `output/superwindow-off-clean-20261130` (paging unset): two `fate_structure_signal_assign` calls each attempted **46,661 tokens** and were rejected with `exceed_context_size_error` (`n_ctx=32768`); smaller retries finally abstained, 9 calls, `error_calls=2`.
  - Conclusion: ON converts a single over-context read into loadable fate signal pages and keeps the correct readout; OFF genuinely overflows the same corpus rather than merely raising the prompt budget.
- An earlier synthetic corpus with unrelated numbers distracted the small model; it was replaced by the single-identity corpus. All new verification output is in fresh directories; no previous result was overwritten.

---

## 日本語

### 清理

1. **選択肢パーサは単一。** A-D 行の純粋な解析は `choice_signals.parse_marked_options()` のみ。`field_retrieval.parse_options()` はこれに委譲し、`assign_and_compute()` は一度だけ解析して `pairs` をページング／割当へ渡します。
2. **手動同義語・固定対比ボーナスを削除。** `_SYNONYMS` は削除済み。`_expanded_terms()` は完全一致トークンのみ、`_anchor_mass()` は `SequenceMatcher`（0.82）による近語アンカーのみで、数字の同一性は完全一致のままです。固定 `+1.5` / `+3.0` ボーナスはありません。
3. **エネルギーは Fate スコアのみ。** `_apply_natural_constraint()` は retrieval rank、anchor bonus、answer-window、問題文の語句を加えません。問題が指名する稀有実体は構造的な eligibility だけで（質問のエコーは除外）、エネルギーを変えません。retrieval / anchor / contrast は証拠選択専用です。
4. **readout ゲートを統一。** `_field_readout()` が受け付けるのは厳密正優位（winner > 0、winner > runner、gap > 0）だけです。`What is` 単値ルートと固定 `>=1.5 / >=0.2 / >=0.2` しきい値を廃し、弱い場はすべて `no_strict_field_dominance` で棄権します。
5. **choice / NIAH の不変条件。** flat / `position_monotonic_fate_equation` は winner にならず、choice は選択肢ごとの独立 entailment ではなく単一回の比較割当を維持します。NIAH の exact-id / near-name ゲートは緩めていません。補强は winner / label / answer を書きません。
6. **動的ページングは既定で有効。** `VALHALLA_DYNAMIC_SIGNAL_PAGING` 未設定または空の場合は場の重力でページングし、明示的な `0/false/no/off` のときだけ全量読みへ戻り `signal_paging` も注入しません。既定値は `VALHALLA_SIGNAL_PAGE_SIZE=12`、`VALHALLA_SIGNAL_MAX_PAGES=8`、`VALHALLA_STRUCTURE_UNIT_TOKENS=max(256, min(900, PROMPT_TOKEN_BUDGET // 2))` で、明示設定は 256..900 にクランプします。sidecar は corpus fingerprint / query hash / テナントで分離し、session drop で削除されます。

### 検証

- 単体テスト：`python -m unittest discover -s tests/unit -t . -q` → **377 tests OK**。`git diff --check` はエラーなし（LF→CRLF 通知のみ）。
- 清理後回帰 `output/prior-cleanup-regression-final-20261130`：choice `66f3ad93821e116aacb2e29f` は `strict_label_correct=true`、NIAH `32768-niah_single_2-2` は `strict_set_correct=true`。30 calls、`error_calls=0`、prompt tokens 102,901。
- 実超窓コーパス：単一数字 ID の NIAH、約 275k 文字 / 5 行 / 157 units、needle は `8149207`。束縛サーバは `n_ctx=32768`、テストは `PROMPT_TOKEN_BUDGET=50000`。
  - **ON** `output/superwindow-on-clean-20261130`（`VALHALLA_DYNAMIC_SIGNAL_PAGING=1`）：回答 `8149207`、`gold_units_recalled=1`、`strict_set_correct=true`。10 calls、`error_calls=0`、prompt tokens 58,765、最大単一 prompt は **12,075**。
  - **OFF** `output/superwindow-off-clean-20261130`（ページング未設定）：`fate_structure_signal_assign` が 2 回とも **46,661 tokens** を試み、`exceed_context_size_error`（`n_ctx=32768`）で拒否。その後の小バッチ再試行は最終的に棄権し、9 calls、`error_calls=2`。
  - 結論：ON はコンテキスト超過の単一読みを読み込み可能な fate signal pages に分割し、正しい readout を維持しました。OFF は同一コーパスで実際に context overflow を起こしており、prompt budget を上げただけの擬似超窓ではありません。
- 初期の無関係な数字を含む合成コーパスは小規模モデルを distractor に惑わしたため、単一数字 ID コーパスへ置き換えました。新しい検証出力はすべて新規ディレクトリに保存し、旧結果は上書きしていません。
