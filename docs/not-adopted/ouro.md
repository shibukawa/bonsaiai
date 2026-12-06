# Ouro (ループ型の言語モデル)

## 状態

- **削除済み (コードなし)**。2026-11-22 に models.yaml から外し (`9a4f0048`)、2026-12-05 にコードを消しました。ロジックは `54b6ab59` にあります。
- 同じ日に `c053f77e` で入れて、開発中 (`develop: true`) として一覧に載せていました。

## モデル

| モデル | リポジトリ | ライセンス | 大きさ |
|---|---|---|---|
| Ouro-1.4B-Thinking | `ByteDance/Ouro-1.4B-Thinking` (`@3aaa2224253a92ca45cf2e3d427c360e1ef9c93d`) | Apache-2.0 | 1.4B、`model.safetensors` 2.87 GB |
| Ouro-2.6B-Thinking | `ByteDance/Ouro-2.6B-Thinking` | Apache-2.0 | 2.6B。CPU で照合しただけ |

- 同じ重みの 24 層 (2.6B は 48 層) を、1 トークンに 4 回 (`total_ut_steps`) 回します。
- 層は Llama 型で、norm を前後に挟むサンドイッチ型です。注意は普通の多頭注意 (16 ヘッド、GQA なし) です。
- ByteDance の論文 (arXiv 2510.25741) は、1.4B で 4B 級の推論の力があるとしています。BonsaiAI ではベンチマークまではしていません。

## どの config で動かしていたか

外す直前の項目は `git show a60bfd6a:models.yaml` の `Ouro-1.4B-Thinking:` にあります。

```yaml
Ouro-1.4B-Thinking:
  family: ouro
  tag: 1.4b
  kind: chat
  develop: true
  from: hf:ByteDance/Ouro-1.4B-Thinking@3aaa2224253a92ca45cf2e3d427c360e1ef9c93d
  license: {id: apache-2.0, class: open}
  machine: 8
  memory: 3.8
  bytes: 2.87e9
  features: [thinking]
  amd_export: ouro --max-seq-len 2048 --q4 --mlp q6 --head q6
```

- arch は `ouro` です。各回を層として扱うので、1.4B の `Layers()` は 24 × 4 = 96 になります (`llm.Looped`)。
- 形式の既定は Apple が lut8、Intel が int8 です。AMD は注意が 8 ビット、MLP と出力の行列が 6 ビットです。

## 実装状況 (外した時点)

- **CPU (HF の fp32 と比べた結果、30 トークン):**

| 形式 | KL | 1 位の一致 |
|---|---|---|
| lut8 | 0.023 | 25/30 |
| lut6 | 0.18 | 23/30 |
| lut4 | 5.1 (使えない) | 3/30 |
| int8 | 0.006 | 29/30 |

  - 2.6B は 192 回の実行になるので、lut8 でも KL 0.13 でした。
- **AMD (Ryzen AI 9 365):**
  - q6 で KL 0.026、1 位の一致 98.4 % でした。
  - デコードは 3.7〜2.8 トークン/秒、bonsaiai-chat では 3.6 トークン/秒でした。比べると、LFM3-1.7B は 16.8 トークン/秒です。
  - NPU に固定されるのが 2.79 GiB (そのうち KV キャッシュが 1.6 GB) でした。
- **Apple (Neural Engine)、Intel の NPU:** 変換はできますが、実機では試していません。

## ロジックが残っているコミット

`54b6ab59` (コードを消す直前の main) にあります。

- Go: `internal/llm/ouro/` (`arch.go`、`build.go`、`config.go`、テスト)。`internal/llm/archs` に登録していました。
- チャットの書式: `internal/chat/ouro.go` (`chat.Ouro`、`testdata/ouro_template.json`)。
- AMD: `tools/amd/iron_ouro.py` (`iron_export_lm.py iron_ouro:Ouro`)。
- 残したもの: トークナイザーの `gpt2Digits` (`internal/tokenizer`。SmolLM 系の汎用の前処理)、`tools/ref/ref_logits.py` のループ型の扱い、`tools/amd/gptq/q4_gptq.py` の `ouro` の項目。
- 記録:
  - [model-estimation.md](../model-estimation.md) の「Ouro」の節 (評価と判断)
  - 下の「設計文書から移した記録」 (構造と照合。元は llm-models.md の「Ouro」の節)
  - [amd-llm.md](../design/amd-llm.md) の `54b6ab59` の版 (AMD への移植の覚え書き)

## 問題と外した理由

- **遅い:** 1 トークンの計算が 96 層のモデルと同じになります。NPU のデコードは重みを読む時間で決まるので、同じ重みの大きさのモデルの 3〜5 分の 1 の速さでした。
- **キャッシュが大きい:** 回ごとに K と V を持ち、GQA でもないので、1 トークン 768 KiB になります。24 層で K と V が 4 ヘッドのモデルの 16 倍です。
- **小さく丸められない:** 同じ重みを 4 回読むので、丸めの誤差が積み重なります。4 ビットにはできません。
- **NPU の手当てが要った:** IRON がコマンドを切る目安に届かず、プロンプトの命令列 (233 MB) がデバイスのヒープ (64 MiB) に入りませんでした。12 層ごとにコマンドを切って直しました。
- **参照が古い:** リモートコードは transformers 5 で動かず、4.54 が要ります。

## 再開するときの手順と注意

1. `54b6ab59` から上のファイルを戻し、`internal/llm/archs` と `chat.TemplateFor`、`archOf` (`internal/chat/iron.go`) に足します。
1. models.yaml に上の項目を戻します (`develop: true` から始めます)。
2. まだ見ていないことがあります。
   - Neural Engine と Intel の NPU での配置と速さ。プログラム全体で 96 個のキャッシュを持ちます。
   - 回の数を減らしたとき (`total_ut_steps` 3) の速さと品質。
3. ループ型が釣り合うのは、大きな重みのモデルで一部の層だけを回すときだと見ています。例は Inkling 2 Mini です ([model-estimation.md](../model-estimation.md) の「Inkling 2 Mini」)。

## 設計文書から移した記録 (英語の原文)

コードを消したときに [llm-models.md](../design/llm-models.md) から消した節です。日本語訳は `54b6ab59` の `llm-models.ja.md` にあります。

### Ouro (`internal/llm/ouro`, `tools/amd/iron_ouro.py`)

- ByteDance's looped language models (`OuroForCausalLM`, remote code `modeling_ouro.py`; Apache 2.0).
  Llama's layer with sandwich norms (`input_layernorm`, attention, `input_layernorm_2`, residual;
  `post_attention_layernorm`, SwiGLU, `post_attention_layernorm_2`, residual), plain multi-head
  attention (16 heads, no GQA), RoPE θ 10⁶, no biases, no norms over the heads, an untied `lm_head`,
  vocabulary 49152 (SmolLM's). The whole stack runs `total_ut_steps` (4) times on each token with the
  same weights; after each pass `model.norm` is applied and the next pass starts from the normed
  state; the head reads the last pass's. Each pass keeps keys and values of its own for every layer.
- BonsaiAI treats the passes as layers: `Layers()` is layers × passes (1.4B: 24 × 4 = 96, 2.6B: 48 × 4 =
  192), layer v the weights of layer v mod layers (`llm.Looped`), the caches `kv_k_v` per pass. The
  caches, the parts and `bonsaiai-dev check` then work as for any decoder. A program holds a layer's
  weights once however many of its passes it builds (the builder keeps the constants by name:
  `TestPassesShareWeights`); `llm.EstimateBytes` counts them for every pass (`llm.Looped`), which is
  over the stored size of a part that builds more than one pass. The KV cache is 4× a 24-layer
  model's: 768 KiB a token for the 1.4B in fp16, 1.5 MiB for the 2.6B.
- The early exit gate (`model.early_exit_gate`) is not read: with `early_exit_threshold` 1.0 (the
  checkpoints') transformers takes the last pass. A threshold under 1 or `early_exit_step` is refused
  (an exit per token would leave the later passes' caches without that token's keys).
  `total_ut_steps` can be lowered in config.json, as the model card says, for fewer passes.
- Norms: the residual reaches 212 (1.4B), its rows' root mean square 4.7, so the norms over it
  (`input_layernorm`, `post_attention_layernorm`, `model.norm`) take it divided by 4. The norms after
  the attention and the MLP read at most 54 and 25 but rows down to a root mean square of 0.0002, so
  they take their input as it is (1/64, as Qwen3's, would square such rows under fp16's smallest
  values). The first layer's norm reads the embeddings as they are.
- Checks (1.4B-Thinking): the tiny model (3 layers × 3 passes) against fp64 8e-7, layer by layer 6e-7,
  with a cache in parts 3.5e-4; breaking the norm between passes, sharing a layer's cache between
  passes or dropping the norm after the MLP each fail them. `bonsaiai-dev check` (30 tokens): 0 missing,
  0 mismatched, 2 unused (the gate); fp32 worst layer 0.0004, argmax 30/30, KL 0.0000; `-f16` worst
  layer 0.0012, argmax 30/30, KL 0.0000. The reference is `tools/ref/ref_logits.py` with transformers
  4.54 (the remote code fails on 5.x: `pad_token_id`, `create_causal_mask`); it records each layer
  once a pass and the norm between passes (`hook_passes`). 2.6B-Thinking (192 layers, residual up to 161): `-f16` worst layer 0.0020, argmax 30/30, KL 0.0000.
- Formats (CPU, `-f16`, the whole model against HF fp32, 30 tokens): lut8 KL 0.023 (argmax 25/30),
  lut6 0.18 (23/30), lut4 5.1 (3/30, unusable), int8 0.006 (29/30). The default is lut8 (Intel's int8).
  A weight read four times a token compounds its rounding. The 2.6B, whose 48 layers make 192 runs, loses more: lut8 KL 0.13
  (argmax 27/30), int8 0.067 (26/30); it is not in models.yaml.
- AMD (`iron_export_lm.py iron_ouro:Ouro`): IRON's `SandwichLayer` with Ouro's norms renamed; `Ouro.layer`
  runs `model.layers` once a pass (`self.layers` is them four times), gives a pass after the first its
  own `KVCache` through the call (`passes.P.layers.L.cache.*`, which the runtime reads as caches by
  `.cache.`), and puts `model.norm` between passes. q6 MLP and head (host rounding KL q4 0.130, q6 0.013). On the NPU
  (`ironlm -forced` against `forced_logits.py`, 64 rows): q6 KL 0.026 (top-1 98.4 %), bf16 0.0022 (98.4 %); details in [amd-llm.md](amd-llm.md).
- Tokenizer: SmolLM's (individual `Digits`, then `ByteLevel` with GPT-2's pattern), `gpt2Digits` in
  `internal/tokenizer`. Its golden ids come from the tokenizers library (`tokenizer_golden.py --tokenizers`):
  transformers 5 puts GPT2Tokenizer's own pre-tokenizer in place of the file's and loses the Digits
  step (" ①" one piece).
- Chat format: `chat.Ouro` (see below). The Thinking models think by default; the base models
  (Ouro-1.4B, 2.6B) have no chat template.
- Not in models.yaml: on the NPU a looped model is slow for its size and its cache grows fast (an evaluation
  record, with LFM3-1.7B and others beside it: [model-estimation.md](../model-estimation.md); to take it up again:
  [not-adopted/ouro.md](../not-adopted/ouro.md)).
