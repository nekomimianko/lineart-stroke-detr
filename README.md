# Lineart Stroke DETR v1.0

線画・漫画原稿の画像から、**可変幅ベクターストローク**（32点スプライン `(x, y, radius)` の集合）を単一パスで推論するモデルです。出力は `variable-radius-strokes v1` JSON 形式で、そのままベクター編集や CLIP STUDIO PAINT 連携の下地として使えます。

- アーキテクチャ: `DeformableStrokeDETR`（65.02M パラメータ）／公開リリース v1.0
- チェックポイント: step 30,000 の EMA 重み（推論用スリム版、248 MB）
- 入力: 白地に黒インクの線画（任意解像度、標準評価域 512×512 〜 1536×2048）
- 黒ベタは中空の輪郭線に変換し、網点スクリーントーンは自動で抑制します

## クイックスタート

```bash
pip install -r requirements.txt

# 重みは Hugging Face から取得して weights/ に配置
#   https://huggingface.co/nekomimianko/lineart-stroke-detr
pip install huggingface_hub
python -c "from huggingface_hub import hf_hub_download; hf_hub_download("nekomimianko/lineart-stroke-detr", "lineartstroke-detr-v10.pt", local_dir="weights")"
# SHA-256 は weights/manifest.json 参照

python infer.py examples/cat_clean.png
# -> outputs/cat_clean.json        （ベクターストローク）
# -> outputs/cat_clean_pred.png    （予測のAAレンダリング）
```

CPU でも動きます（`--device cpu`）。GPU があれば自動で使います。

```bash
python infer.py page1.png page2.png --out-dir results --max-queries 5120
```

### 主なオプション

| オプション | 既定値 | 説明 |
|---|---|---|
| `--ckpt` | `weights/lineartstroke-detr-v10.pt` | 推論用チェックポイント |
| `--device` | `auto` | `cpu` / `cuda` / `auto` |
| `--exist-thresh` | `0.5` | ストローク存在の閾値 |
| `--max-queries` | `5120` | クエリ上限（高密度ページ向け） |

## 出力形式

`variable-radius-strokes v1` JSON。各ストロークは 32 点の `(x, y, radius)` 列（ピクセル座標、線幅 = `2 * radius`）。接線連続なアークと閉ループは、書き出し時に正準ストロークへ自動で溶接（weld）されます。

## ベンチマーク（未見テスト、公式評価）

| データ | strict IoU | F1@1px | F1@2px |
|---|---|---|---|
| クリーン漫画 30ページ | 0.854 | 0.987 | 0.995 |
| 構造幾何（合成）100ページ | 0.885 | 0.994 | 0.998 |
| 未処理の実原稿ラスター 5ページ | 0.622 | 0.906 | 0.943 |

詳細は `weights/manifest.json` を参照。

## 速度とメモリ（実測: NVIDIA GB10 / ARM 20コア機）

| 入力 | GPU 推論 | CPU 推論 | GPUメモリ（ピーク） | CPUメモリ（ピーク） |
|---|---|---|---|---|
| 640×512 | 0.14 s | 2.6 s | 約1.0 GB | 約2.1 GB |
| 1024×1024 | 0.2〜0.9 s | 3.7〜7.5 s | 0.9〜1.5 GB | 2.1〜2.6 GB |
| 1248×2512 | 1.8 s | 12.3 s | 約2.1 GB | 約3.4 GB |
| 5376×3072 | 3.8 s | — | 約9.5 GB | 約12.4 GB |

重み自体は 260 MB（fp32）ですが、推論メモリは活性化マップが支配的で、画素数におおよそ比例します（目安 約0.55 GB/MP）。通常の漫画ページ（〜3MP）なら VRAM 3 GB 級・RAM 4 GB で足ります。巨大な画像はタイル分割して入力してください。

## 使い方の注意（制限事項）

- **白地に黒インク**が前提です。白線／黒地のような反転画像は、先に反転して白地化してください（反転のまま入れると分布外になり線が歪みます）。
- **写真・カラーイラストは対象外**です。入力する場合は前段で線画抽出を通してください。写真を直接入れた場合の再現度は IoU 0.12 程度まで落ちます。
- **黒ベタは塗りではなく輪郭線**として出力されます。グレーの陰影・トーンは線として拾いません（仕様）。
- 学習分布はクリーンな線画です。ラフな重ね描きスケッチでは、二重線を別々に拾う・短い線を取りこぼすことがあります。

## 構成

```
infer.py                 推論CLI（入口はこれだけ）
weights/
  lineartstroke-detr-v10.pt   推論用EMA重み（248 MB）
  manifest.json                    重みのSHA-256・設定・ベンチマーク
src/vectorizer/          モデル実装（推論に必要なモジュールのみを同梱）
examples/                サンプル入力
requirements.txt
```

主要モジュール:

- `deform_stroke_detr.py` — モデル本体（`DeformableStrokeDETR`、クラスタ統合）
- `train_deform_v6.py` — チェックポイント読込（`load_v6_checkpoint`）
- `eval_deform_v6.py` — 原画の白紙正規化、溶接済み VRS v1 JSON 書き出し
- `renderer.py` — タイル分割の決定的レンダラ（確認画像用）

## ライセンス

MIT License（`LICENSE` 参照）。
