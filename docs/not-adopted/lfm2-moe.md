# LFM2-8B-A1B (LFM2-MoE、専門家の混合)

## 状態

- **削除済み (コードなし)**。2026-12-04 のチャットのモデルの整理 (`0e561251`、8 つのモデルをまとめて外した) で models.yaml と model-recipes.yaml から外し、2026-12-05 にコードを消しました。ロジックは `54b6ab59` にあります。
- 外した理由は、そのコミットには書かれていません。下の「問題」は、一覧に載っていたときの models.yaml の注記から拾ったものです。

## モデル

| モデル | リポジトリ | ライセンス | 大きさ |
|---|---|---|---|
| LFM2-8B-A1B | `LiquidAI/LFM2-8B-A1B` (`@7ed1404fdf502a5446c1b67d4fe1533158d6f2ad`) | lfm-open-1.0 (年商 1000 万ドル未満なら商用可) | 8.3B、1 トークンに 1.5B (32 の専門家のうち 4) |

## 実装状況 (外した時点)

- **Apple (Core AI)**: ホストが部品の間で専門家を選び、重みのないプログラムが専門家を動かす (`llm.Routed`、専門家は int8 で全層ぶん持つ)。M3 で 15.0〜16.1 トークン/秒、M2 で 12.0〜13.7、8.0 GB。メモリが足りないと専門家が圧縮されてプロンプトが最大 3 倍遅くなるので、`--reserve-moe-memory` で固定できる。M1 の Neural Engine は専門家の scale を選ぶ `gather_nd` を受けないので動かない。
- **AMD (IRON)**: `iron_export_lm.py lfm2moe --max-seq-len 4096 --q4 --mlp q8 --head q8`。デコードは NPU の上で 4 つの専門家を選んで読む (q4nx)。19.3 トークン/秒、5.8 GB。`--expert-places 16` (16 GB 未満の機械) で 3.2 GB、15〜16 トークン/秒。

## ロジックが残っているコミット

`54b6ab59` (コードを消す直前の main) にあります。

- Go: `internal/llm/lfm2moe/` (`internal/llm/archs` に登録)。チャットの書式は `internal/chat/lfm2.go` (`chat.LFM2`、`testdata/lfm2_template.json`)。
- AMD: `tools/amd/iron_lfm2moe.py`。`iron_bailing.py` (Ming-Image の Ling) が使う共有の部分は `iron_moe_slots.py` に移して残した。
- 記録: [amd-llm.md](../design/amd-llm.md) の「Qwen3, Qwen2 and LFM2-MoE」(NPU の MoE について分かったこととして残してある)、[moe.md](../design/moe.md)、models.yaml の `0e561251^` の版の注記。

## 問題

- Mac では 16 GB から (8.0 GB を使う)。M1 では動かない。
- Neural Engine で専門家を動かす経路 (`llm.Routed` で `llm.HostRouted` でないもの) を使うのは、このモデルだけだった。いま残る MoE (gpt-oss、Qwen3.6) はどちらも専門家を CPU で動かす。

## 再開するときの手順と注意

1. `54b6ab59` から上のファイルを戻し、`internal/llm/archs`、`chat.TemplateFor`、`archOf` (`internal/chat/iron.go`) に足します。
2. models.yaml と model-recipes.yaml の項目は `0e561251^` にあります。書き出しの版は上げ直してください。
3. `iron_lfm2moe.py` を戻すときは、`SLOT_ROWS` などを `iron_moe_slots.py` から import するようにします。
