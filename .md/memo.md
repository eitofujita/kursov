# 実験結果の出力方法（memo）

## 1) 実行コマンド

```bash
source .venv/bin/activate
python run_ezkl_pipeline.py
```

## 2) どこに出力されるか

- 画面表示（ターミナル）  
  - Honest / Tampered の検証結果
  - 各ステップの実行時間（ms）
- ファイル保存  
  - `ezkl_experiment/results.json`
  - `ezkl_experiment/results.csv`

## 3) レポートに貼るときの形（推奨）

```text
Case: Honest
Verification: PASSED
Settings time: XX.XX ms
Witness time: XX.XX ms
Proof time: XX.XX ms
Verify time: XX.XX ms

Case: Tampered proof
Verification: FAILED
Reason: proof was tampered
```

## 4) 表でまとめる場合

| Case | Verification result | Settings time | Witness time | Proof time | Verify time |
|---|---|---:|---:|---:|---:|
| Honest | PASSED | XX.XX ms | XX.XX ms | XX.XX ms | XX.XX ms |
| Tampered proof | FAILED | - | - | - | XX.XX ms |

## 5) すぐ確認したいファイル

- JSON: `ezkl_experiment/results.json`
- CSV: `ezkl_experiment/results.csv`

## 6) 実行ログ（15-40行）の説明

### `torchvision is not installed...`
- 意味: ONNX変換時に `torchvision` 用の演算登録を確認したが、未インストールなのでスキップしたという通知です。
- 影響: 今回の小規模MLPでは `torchvision` 演算を使っていないため、問題ありません。

### `[torch.onnx] ... ✅`
- 意味: PyTorchモデルをONNXへ変換する内部ステップ（グラフ取得、分解、変換、最適化）が成功したことを示します。
- 影響: `model.onnx` の生成が正常に完了しています。

### `FutureWarning: isinstance(treespec, LeafSpec)...`
- 意味: 依存ライブラリ内部の将来互換に関する警告です。
- 影響: 現時点の実行結果には影響しません（エラーではありません）。

### `low scale values (<8) may impact precision`
- 意味: ezkl の量子化スケールが低いと精度に影響する可能性があるという注意です。
- 影響: 今回は proof 生成と verify は成功しているため、実験実行自体は成立しています。

### 結果テーブルの行
- `Honest | PASSED`: 正常データで検証成功。想定どおりです。
- `Tampered proof | FAILED`: 改ざんproofが検証で弾かれた結果で、これも想定どおりです。

### `Saved: ...results.json / results.csv`
- 意味: 実験結果がファイルに保存されたことを示します。
- 使い方: レポートには `results.csv` の表を転記し、詳細確認は `results.json` を参照します。

## 7) どういったアルゴリズムで動いているか

この実験は、`PyTorch -> ONNX -> ezkl(zkSNARK)` の流れで動きます。  
考え方は「推論結果そのもの」ではなく、「推論が正しく計算されたことの証明」を作って検証する方式です。

### 7.1 前処理（回路化）
- PyTorchで作ったMLPを `model.onnx` に変換する。
- ezkl が ONNX 計算グラフを「証明可能な回路」にコンパイルする（`model.compiled`）。
- 浮動小数演算は有限体で扱えるように量子化スケールで離散化される（`settings.json`）。

### 7.2 Setup フェーズ（鍵生成）
- SRS（`kzg.srs`）を用意する。
- Setup で同じ回路から2つの鍵を作る。
  - `pk.key`: 証明生成用（proving key）
  - `vk.key`: 検証用（verification key）

### 7.3 Prove フェーズ（証明生成）
- `input.json` を回路に通して `witness.json`（中間計算トレース）を作る。
- `witness.json` と `pk.key` から `proof.bin` を生成する。
- ここで重要なのは、推論の詳細値を直接見せずに「正しく計算した」ことを証明できる点。

### 7.4 Verify フェーズ（証明検証）
- `proof.bin` を `vk.key` と `settings.json` で検証する。
- 正しい証明なら `PASSED`。
- 改ざんした証明（`proof_tampered.bin`）は制約を満たせず `FAILED` になる。

### 7.5 この実験で確認していること
- Honest case: 正常入力・正常証明で検証成功する。
- Tampered case: 証明改ざん時に検証失敗する。
- あわせて `settings / witness / proof / verify` の実行時間を記録し、実用性を評価する。

## 8) ezkl のアルゴリズム（今回版）

今回は、**ezkl の zkSNARK（KZGベース）**で「推論が正しい計算だったか」を検証する。

### 8.1 計算を証明回路へ変換
- ONNX モデルを制約システム（算術回路）へ変換する。
- 実数演算は量子化して有限体演算に変換する。
- この設定情報を `settings.json` に保持する。

### 8.2 Setup（鍵生成）
- SRS（`kzg.srs`）を準備する。
- 回路から鍵ペアを生成する。
  - `pk.key`: 証明生成用（proving key）
  - `vk.key`: 証明検証用（verification key）

#### 8.2.1 `kzg.srs` のアルゴリズム（KZGの共通参照文字列）
- 楕円曲線群上で秘密値 `tau` に対する冪列（`g, g^tau, g^(tau^2), ...`）を用意する。
- 証明時はこの冪列を使って多項式コミットメントを作る。
- 検証時は、コミットメントが同じ多項式関係を満たすかをペアリング演算で確認する。
- つまり SRS は、証明と検証の両方で使う「基準テーブル」。

#### 8.2.2 `pk.key` 生成アルゴリズム（proving key）
- コンパイル済み回路の制約（どの多項式が0になるべきか）を取り出す。
- その制約多項式を SRS 上で扱える形にエンコードする。
- 証明者が witness を入れたときに、制約充足証明を高速に組み立てられる内部データを作る。
- 出力が `pk.key`。

#### 8.2.3 `vk.key` 生成アルゴリズム（verification key）
- 回路の公開部分（公開入力・公開出力・制約の検証に必要な最小情報）だけを抽出する。
- 証明が満たすべき検証方程式（ペアリングで検証する式）を構成する。
- 検証者が短時間で判定できる軽量キーとして保存したものが `vk.key`。

### 8.3 Prove（証明作成）
- `input.json` を回路に通して `witness.json` を作る。
- `witness.json` と `pk.key` から `proof.bin` を生成する。

#### 8.3.1 Prove の中で実際にやること
- witness を各制約多項式へ代入し、制約誤差（余り）が0になることを確認する。
- その成立性を、KZGコミットメントと多項式開示証明に変換する。
- 非対話化（Fiat-Shamir）で乱数チャレンジを作り、最終的な `proof.bin` を構成する。

### 8.4 Verify（証明検証）
- `proof.bin` を `vk.key` で検証する。
- 制約を満たす証明なら `PASSED`、改ざんproofなら `FAILED`。

#### 8.4.1 Verify の中で実際にやること
- proof 内のコミットメントと開示値が、`vk.key` の検証式に一致するかを確認する。
- ペアリング等式が成立すれば `PASSED`、1つでも崩れれば `FAILED`。
- 改ざんproofはこの等式が崩れるため、今回のように失敗になる。

### 8.5 何を保証しているか
- 検証者はモデル内部の中間値を全部再計算しなくてもよい。
- 代わりに「回路制約を満たす正しい計算が実行された」ことを数学的に確認できる。
