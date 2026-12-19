# Lineart Stroke DETR v1.0

線画画像から、**可変幅ベクターストローク**（32点スプライン `(x, y, radius)` の集合）を単一パスで推論するモデル `DeformableStrokeDETR` の推論コードです。

入力はpng画像（任意サイズ）、出力は .clip 形式のベクターレイヤーです。

入力画像は白地に黒線の線画画像を想定しています。網点やベタは含まれていても推論可能ですが、クリーンな線画のほうがきれいに推論できます。複雑な写真は学習させていませんが、ある程度輪郭がわかる画像であれば、それなりに推論されます。

## モデル重み
Huggingace: https://huggingface.co/nekomimianko/lineart-stroke-detr
- モデル: `DeformableStrokeDETR`（65.02M パラメータ）
- チェックポイント: step 30,000 の EMA 重み（推論用スリム版、248 MB）

必要VRAMは入力サイズと含まれるストローク数によりますが、概ね1〜10GB程度です。
軽いのでCPUでも推論できます。処理時間はGPUなら0.1,2秒程度。CPUなら10秒以内です。

## サンプル（上段：入力、下段：モデル出力のレンダリング）

幾何模様（矩形・平行線・楕円。平行線は `--thresh 0.35`、他は 0.5）

![geometry samples](docs/samples_geometry.jpg)

漫画風の線画（いずれも `--thresh 0.5`）

![manga samples](docs/samples_manga.jpg)

ベタやトーンは仕様どおり輪郭化・抑制される。

## クイックスタート

```bash
pip install -r requirements.txt

python infer.py input.png
# -> outputs/input.clip   （CLIP STUDIO PAINT で開けるベクターレイヤー＋元絵レイヤー）
```

- 重みは初回実行時に Hugging Face から自動で `weights/` にダウンロードされます
  （https://huggingface.co/nekomimianko/lineart-stroke-detr、手動配置も可）
- `--thresh 0.5` でストロークの存在しきい値を調整できます（小さいほど線が増える）
- `--json` でストロークの JSON、`--render` で予測レンダリング PNG も一緒に出力できます

## 主なオプション

| オプション | 既定値 | 説明 |
|---|---|---|
| `--ckpt` | `weights/lineartstroke-detr-v10.pt` |  推論用チェックポイント（既定は weights/ のファイル、無ければ HF から自動取得）|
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

本プロジェクトのコードとモデル重みは **CC BY-NC 4.0（表示 - 非営利）** です（`LICENSE` 参照）。
商用利用はできません。
例外として、同梱の `vendor/clipvec/` は MIT License（フォルダ内の `LICENSE` 参照）です。
