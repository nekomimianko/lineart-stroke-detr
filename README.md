# Lineart Stroke DETR v1.0

線画画像から、**可変幅ベクターストローク**（32点スプライン `(x, y, radius)` の集合）を単一パスで推論するモデル `DeformableStrokeDETR` の推論コードです。

入力はpng画像（任意サイズ）、出力は .clip 形式のベクターレイヤーです。

入力画像は白地に黒線の線画画像を想定しています。網点やベタは含まれていても推論可能ですが、クリーンな線画のほうがきれいに推論できます。複雑な写真は学習させていませんが、ある程度輪郭がわかる画像であれば、それなりに推論されます。

写真などで線画あまり出ない場合は、しきい値を下げてみてください（規定0.5 写真は0.35程度）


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
