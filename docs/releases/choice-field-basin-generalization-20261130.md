# Choice 结构场 basin 通用化修复 / Choice field-basin generalization / 選択肢フィールド basin 汎化修正

日期 / Date / 日付：2026-11-30
模式：natural structure field（默认主链路；`VALHALLA_STRUCTURE_FIELD` / `VALHALLA_FIELD_RETRIEVAL` 默认 true，`VALHALLA_SKIP_FATE_PROBE=1`）

---

## 中文

### 背景

随机 replay 中两道 choice 题（`66ee4287821e116aacb21258`、`66ebd3075a08c7b9b35e02bd`）都 abstain，gold 均为 B：

- 第一题：`fate_adaptive_discrimination` 判为 `position_monotonic_fate_equation`，但旧逻辑只清了 `option_pack.leading`，`selection_field.winner_label` 仍形成 A winner。
- 第二题：`option_assignment.best=B`、`choice_signals.leading=B`，却在出口被 `high_similarity_near_name` 误杀。
- 旧 `strong_contrast_cues()` / `_STRONG_CONTRAST` 用固定 `+3.0` 词法 prior，`rather` 同义词还会误召回，通用性差。

### 修复

1. **自适应判别前置到成场之前**
   - `structure_signal_field._assign_choice_options()` 先对赋值做 `fate_adaptive_discrimination`。
   - flat / position-monotonic 方程不生成 `best`，`scores={}`；显式空场不会被 connect mass 兜底复活。
   - `choice_signals.collect_official_signals()` 把判别后的 `field_scores` 用于成场，`fate_scores` 只保留原始记录。

2. **窄 negation → 模糊锚点 + 场重力 basin**
   - `field_retrieval.contrast_field()` 用选项独占词和相近词（`SequenceMatcher`，0.82）做锚点；手写 `_SYNONYMS` 已在后续清理中删除。
   - 真值否定为强窗口，其他对比/否定形式为弱窗口；单窗口不成场。
   - 同一选项需 **≥2 条互补窗口**（不同 marker、不同 signal id、不同 anchor）形成 attractor basin；权重来自字段 idf 与 signal score，无 fixed bonus。
   - 若官方 fuzzy 场 `domination_averted` 且 joint option 指向该选项，单条强窗口可成场。

3. **Fate 补强只校验证据池**
   - 结构场 `contrast_basins` 经 `evidence.py` 进入 `collect_official_signals()`。
   - `apply_structure_completion()` 用 basin 的 `line_indexes` 扩充证据池，交给 `complete()` 选源。
   - 补强不写 winner / label / answer；choice 的 near-name / similar-group 只作诊断；NIAH 闸门不变。

### 验证

- 单测：`python -m unittest discover -s tests/unit -t . -q` → `Ran 347 tests / OK`。
- 离线旧 trace 复算：第一题 basin 全空、`position_monotonic_fate_equation`、field best=`None`；第二题 B 的 `does not + increase` 与 `not true + baseline` 成互补 basin，score `8.5186`，field best=`B`。
- 端到端新目录：`output/choice-generalized-verify-20261130`，2 道原失败 choice + 2 道 NIAH：
  - `longbench_choice`: 2/2，`strict_label_correct=true`
  - `niah`: 2/2，`strict_set_correct=true`
  - `actual_calls=81`、`error_calls=0`、`total_tokens=1265561`
- 默认自然结构场模式、NIAH abstain 闸门、用户漂移文件均未改变。

---

## English

### Background

Two randomly sampled choice items in the replay (`66ee4287821e116aacb21258`,
`66ebd3075a08c7b9b35e02bd`) abstained although both gold answers were B.

- Item 1 was classified as `position_monotonic_fate_equation`, but the old
  path only cleared `option_pack.leading`; `selection_field.winner_label`
  still formed an A winner.
- Item 2 already had `option_assignment.best=B` and
  `choice_signals.leading=B`, but was vetoed at the exit by
  `high_similarity_near_name`.
- The old `strong_contrast_cues()` / `_STRONG_CONTRAST` prior used a fixed
  `+3.0` bonus and a misleading `rather` synonym, which was brittle.

### Fix

1. **Adaptive discrimination before field formation.** The assignment now
   runs `fate_adaptive_discrimination` first. Flat / position-monotonic
   equations produce no `best` and `scores={}`; an explicitly empty field is
   not resurrected by connect mass or a fresh native probe. Post-adjudication
   `field_scores` form the field; raw `fate_scores` remain diagnostic only.

2. **Narrow negation → fuzzy anchors + field-gravity basin.** Anchors come
   from option-exclusive tokens and close field terms (`SequenceMatcher`,
   0.82); the hand-written synonym dictionary was removed in the later cleanup.
   Truth negation is a strong window; other
   contrast/negation forms are weak. A single window is insufficient: two
   complementary windows (distinct marker, signal id and anchor) form an
   attractor basin. Weights come from field idf and signal score — no fixed
   bonus. A single strong window is admitted only when the official fuzzy
   field already reports `domination_averted` for that option.

3. **Fate completion only verifies the evidence pool.** Field-native
   `contrast_basins` flow into `collect_official_signals()`; completion uses
   basin line indexes to widen the candidate pool and lets `complete()`
   select sources. Completion never writes a winner, label or answer. Choice
   near-name / similar-group signals stay diagnostic; the NIAH gate is
   unchanged.

### Verification

- Unit tests: `347 tests`, `OK`.
- Offline replay of the old traces: item 1 has no basin and rejects the
  monotonic equation; item 2 forms B's complementary basin (`8.5186`).
- Fresh end-to-end run in `output/choice-generalized-verify-20261130`:
  `longbench_choice 2/2`, `niah 2/2`, `error_calls=0`,
  `total_tokens=1265561`.
- The default natural structure-field mode and all user-local drift files
  are untouched.

---

## 日本語

### 背景

ランダム replay の choice 2 問（`66ee4287821e116aacb21258`、
`66ebd3075a08c7b9b35e02bd`）は、正解がいずれも B だったにもかかわらず
abstain しました。

- 1 問目は `position_monotonic_fate_equation` と判定されたが、旧経路では
  `option_pack.leading` を消去するだけで `selection_field.winner_label` が
  A winner を残していました。
- 2 問目は `option_assignment.best=B`、`choice_signals.leading=B` だったが、
  出口の `high_similarity_near_name` で誤って弃権されました。
- 旧 `strong_contrast_cues()` / `_STRONG_CONTRAST` は固定 `+3.0` の語彙
  prior で、`rather` 同義語による誤召回もあり汎用性がありませんでした。

### 修正

1. **場形成前に適応判別を実施。** 割り当て値に対して
   `fate_adaptive_discrimination` を先に実行します。flat /
   position-monotonic な方程式は `best` を作らず `scores={}` とし、明示的な
   空場を connect mass や新規 native probe で復活させません。場を作るのは
   判別後の `field_scores` だけで、生の `fate_scores` は診断用です。

2. **狭い否定 → あいまいアンカー＋場重力 basin。** アンカーは選択肢固有
   トークンと類似語（`SequenceMatcher`, 0.82）から取ります。手書き同義語辞書は
   その後の清理で削除しました。
   真偽否定を強いウィンドウ、その他の対比・否定を弱いウィンドウとし、
   単一ウィンドウでは場を作りません。異なる marker・signal id・anchor
   を持つ **2 つ以上の相補ウィンドウ** が attractor basin を形成します。
   重みはフィールドの idf と signal score のみで、固定ボーナスはありません。
   公式 fuzzy 場が当該選択肢について `domination_averted` の場合のみ、
   単一の強いウィンドウを許容します。

3. **Fate 补强は証拠プールの検証のみ。** フィールド由来の
   `contrast_basins` を `collect_official_signals()` へ渡し、補强は basin の
   行番号で候補プールを広げ、`complete()` に出典選択を任せます。補强は
   winner / label / answer を書き換えません。choice の near-name と
   similar-group は診断情報のまま、NIAH のゲートは不変です。

### 検証

- 単体テスト：`347 tests`、`OK`。
- 旧トレースのオフライン再計算：1 問目は basin が空で単調方程式を拒否、
  2 問目は B の相補 basin（`8.5186`）を形成。
- 新規ディレクトリ `output/choice-generalized-verify-20261130` で
  エンドツーエンド再検証：`longbench_choice 2/2`、`niah 2/2`、
  `error_calls=0`、`total_tokens=1265561`。
- 既定の自然構造場モードとユーザー作業ファイルは変更していません。
