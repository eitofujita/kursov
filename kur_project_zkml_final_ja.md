# 学期末プロジェクト（レポート）

**テーマ:** 深層学習モデルの推論結果の正当性に対する暗号学的検証

**副テーマ:** `PyTorch → ONNX → ezkl` パイプラインの実験的研究

**学生:** _[氏名]_  
**指導教員:** _[氏名]_  
**教育機関:** _[名称]_  
**年度:** 2026

---

# プロジェクトパスポート

## プロジェクト名

**深層学習モデルの推論結果の正当性に対する暗号学的検証**

---

## プロジェクトチーム

| № | 氏名 | 役割 | プロジェクト実施中の担当内容・能力 |
|---:|---|---|---|
| 1 | _[氏名]_ | Python / ML / ZKML 開発担当 | 研究分野の分析、verifiable computation・zero-knowledge proof・zkSNARK の学習、PyTorch によるモデル実装、ONNX への変換、ezkl パイプラインの設定と実行、Honest / Tampered 実験、結果と限界の分析 |

---

## 1. プロジェクトの地理的範囲

ロシア連邦クラスノダール地方、クラスノダール市。  
本プロジェクトは、クバン国立大学での学期末プロジェクトとして実施する。

---

## 2. プロジェクト実施期間

| 開始 | 終了 |
|---|---|
| 2026年2月 | 2026年5月 |

---

## 3. プロジェクト概要

本プロジェクトは、深層学習モデルの推論結果が正しく計算されたことを、暗号学的に検証する方法を研究するものである。近年、機械学習モデルはクラウドサーバー、外部 API、専用 AI サービスなど、利用者の手元ではない外部環境で実行されることが増えている。利用者は画像分類結果、確率ベクトル、embedding などの推論結果を受け取るが、その結果が本当に指定されたモデルと入力に基づいて正しく計算されたものかを直接確認することは難しい。

理論部分では、**verifiable computation（検証可能計算）**、**zero-knowledge proof（ゼロ知識証明）**、**zkSNARK**、算術回路、witness などの概念を整理する。また、用語の階層関係を明確にする。すなわち、verifiable computation は「外部に委任した計算を検証したい」という問題領域であり、zero-knowledge proof は証明方式の大分類、zkSNARK は ZKP の一種、ezkl はそれを実装するために本研究で用いたツールである。

実践部分では、`PyTorch → ONNX → ezkl` の実験的パイプラインを構築した。まず、小規模な MLP モデルを用いて、settings 生成、回路コンパイル、SRS 生成、setup、witness 生成、proof 生成、verify までの全工程を実行した。正しい proof に対する検証結果は **PASSED** となり、proof の 1 ビットを改ざんした場合は **FAILED** となった。これにより、proof の改ざんを検出できることを確認した。

さらに、20 クラスのフルーツ分類を行うコンパクトな CNN モデルを実装した。当初は 100×100 RGB・チャンネル 8/16 の構成で ezkl パイプラインを実行したが、制約数は約 7,875,680 に達し、`pk.key` は約 37 GB、`prove` 段階でメモリ 23 GB 超過により OOM が発生した。そこで入力解像度を **100 → 64 → 32** と段階的に下げ、チャンネル数も **16/32 → 8/16 → 4/8** と削減した。

最終構成（32×32 RGB、チャンネル 4/8）では、制約数 375,464、`pk.key` 約 2.3 GB、`prove` 約 62.7 秒、Honest verification **PASSED**、Tampered proof **FAILED** まで到達した。これにより、ZKML を CNN に適用する際には通常の PyTorch 推論と比べて **setup・prove に膨大な計算時間とメモリ** が必要であることが実測で確認された。

本プロジェクトの成果は、小規模ニューラルネットワークに対する ezkl による検証可能な推論パイプラインと、CNN モデルへの適用時に発生する回路規模・計算コストの分析、およびモデル縮小による改善効果の記録である。

---

## 4. 解決対象となる問題とプロジェクトの重要性

### プロジェクトの重要性

深層学習モデルは、利用者のローカル環境ではなく、クラウドや外部サーバー上で実行されることが多くなっている。この場合、利用者は入力をサーバーに送り、推論結果だけを受け取る。しかし、外部サーバーが本当に指定されたモデルを正しく実行したかどうかは、利用者からは分からない。

外部サーバーは、計算コストを削減するために推論を省略したり、別のモデルを使ったり、モデルの重みを変更したり、出力結果だけを改ざんして返したりする可能性がある。そのため、推論結果が本当に指定されたモデルの正しい計算から得られたことを検証する仕組みが必要である。

同じモデルを利用者側で再実行すれば、理論上は結果を比較できる。しかし、この方法には問題がある。第一に、利用者がモデルや入力データを持つ必要があり、機密性や知的財産の観点から難しい場合がある。第二に、大規模モデルでは再実行に大きな GPU・メモリ・時間が必要になる。第三に、単なる再計算は暗号学的証明ではなく、外部サーバー自身が正しく計算したことを簡潔に示す保証にはならない。

そこで本研究では、**検証可能な推論**を対象とする。すなわち、秘密入力 `x` と固定モデル `W` に対して、公開出力 `y` が正しい forward pass の結果であることを proof によって検証する。

---

## 5. 主な対象グループ

| 対象グループ | ニーズ・問題 |
|---|---|
| 機械学習・ZKML の研究者 | ニューラルネットワークのどの計算を zkSNARK で検証できるのか、実際にどのような制約があるのかを理解する必要がある |
| ML サービス開発者 | 外部サーバー上の推論結果に対する信頼性を高め、計算の正当性を示す方法が必要である |
| 外部 AI サービスの利用者 | サーバーを完全に信頼せずに、推論結果が正しく計算されたかを確認したい |
| IT 系学生 | PyTorch、ONNX、zkSNARK ツールを組み合わせた実践的な実験例を学ぶ必要がある |

---

## 6. プロジェクトの主目的

深層学習モデルの推論結果に対する暗号学的検証方法を調査し、ezkl を用いて zkSNARK proof の生成・検証パイプラインを実験的に実装する。

---

## 7. プロジェクトの課題

1. 外部計算環境で推論が実行されると仮定した場合の信頼問題を整理する。
2. Verifiable computation、zero-knowledge proof、zkSNARK の基礎を整理する。
3. SafetyNets、zkCNN、ZKML、ezkl を文献ベースで比較する。
4. ezkl の全パイプラインを確認するため、小規模 MLP モデルを PyTorch で実装する。
5. MLP モデルを ONNX に変換する。
6. MLP に対して `gen_settings`、`compile_circuit`、`gen_srs`、`setup`、`gen_witness`、`prove`、`verify` を実行する。
7. Honest proof と Tampered proof の検証結果を記録する。
8. 20 クラスのフルーツ分類を行うコンパクトな CNN モデルを実装する。
9. Fruits-360 データセットを準備し、CNN の学習と fine-tuning を行う。
10. ZK なしの通常 PyTorch 推論により CNN の動作を確認する。
11. CNN を ONNX に変換し、ezkl で扱える形に準備する。
12. CNN に対して `settings.json`、`model.compiled`、`kzg.srs` を生成する。
13. 回路規模、visibility、量子化、計算コストを分析する。
14. プロジェクト報告書と発表資料を作成する。

---

## 8. プロジェクト実施カレンダー

| 課題 | 方法・実施内容 | 期間 | 成果指標 |
|---|---|---|---|
| 課題1. 外部推論における信頼問題の分析 | クライアントが外部サーバーから結果を受け取る状況を整理する | 2026/02/05 – 2026/02/12 | サーバーがモデルを実行しない、別モデルを使う、結果を改ざんする可能性を整理 |
| 課題2. 理論基礎の学習 | VC、ZKP、zkSNARK、witness、proof、算術回路を調査 | 2026/02/13 – 2026/02/24 | 理論章を作成 |
| 課題3. 既存手法の比較 | SafetyNets、zkCNN、ZKML、ezkl を比較 | 2026/02/25 – 2026/03/05 | 比較表を作成し、ezkl 採用理由を整理 |
| 課題4. MLP PoC の実装 | PyTorch で小規模 MLP を実装し ONNX に変換 | 2026/03/06 – 2026/03/15 | `model.onnx` を生成 |
| 課題5. MLP に対する ezkl 実行 | settings、compile、SRS、setup、witness、proof、verify を実行 | 2026/03/16 – 2026/03/25 | Honest case が PASSED |
| 課題6. Tampered proof 実験 | proof の 1 ビットを改ざんし再検証 | 2026/03/26 – 2026/03/28 | Tampered proof が FAILED |
| 課題7. FruitCNN 実装 | 画像分類用 CNN を設計・実装 | 2026/03/29 – 2026/04/10 | Conv→ReLU→MaxPool × 2 + Linear の CNN を実装 |
| 課題8. データ準備と学習 | Fruits-360 の 20 クラスを用いて学習・fine-tuning | 2026/04/11 – 2026/04/22 | `fruit_cnn.pth` を作成 |
| 課題9. PyTorch 推論確認 | 通常推論で CNN の動作を確認 | 2026/04/23 – 2026/04/27 | `sample_input.json` を作成 |
| 課題10. CNN の ezkl 準備 | ONNX export、settings、compile、SRS を実行 | 2026/04/28 – 2026/05/10 | `model.onnx`、`settings.json`、`model.compiled`、`kzg.srs` を生成 |
| 課題11. 制約と限界の分析 | num_rows、logrows、visibility、setup/prove コストを分析 | 2026/05/11 – 2026/05/26 | 100×100 で約 787 万制約・prove OOM を確認。32×32 で 375,464 制約・全パイプライン完了 |
| 課題12. 報告書・発表準備 | 結果を整理し、報告書と発表資料を作成 | 2026/05/19 – 2026/05/26 | レポートと発表資料を作成 |

---

## 9. プロジェクト成果指標

### 定量的指標

| 指標 | 結果 |
|---|---|
| 比較した既存手法数 | 4：SafetyNets、zkCNN、ZKML、ezkl |
| 実装したモデル数 | 2：TinyMLP、FruitCNN |
| CNN の分類クラス数 | 20 |
| CNN 入力サイズ（最終版） | 32×32×3 = 3,072 値 |
| CNN 入力サイズ（100×100 試行時） | 100×100×3 = 30,000 値 |
| FruitCNN の Train / Test | 7861 / 1957 枚 |
| FruitCNN Test accuracy（32×32） | 98.47% |
| ユーザー写真 fine-tuning（32×32） | 19/19 = 100% |
| MLP Honest verification | PASSED |
| MLP Tampered proof verification | FAILED |
| MLP proof 生成時間 | 4512.56 ms |
| MLP verify 時間 | 44.60 ms |
| CNN Honest verification（32×32） | PASSED |
| CNN Tampered proof verification（32×32） | FAILED |
| CNN proof 生成時間（32×32） | 62694.91 ms（約 62.7 秒） |
| CNN verify 時間（32×32） | 95.17 ms |
| CNN の ONNX サイズ（32×32） | 約 53 KB |
| CNN の compiled circuit サイズ（32×32） | 約 497 KB |
| CNN の SRS サイズ | 約 17 MB |
| CNN の pk.key（32×32） | 約 2.3 GB |
| CNN の pk.key（100×100 試行時） | 約 37 GB（prove 前に OOM） |
| CNN の制約数（32×32） | 375,464 |
| CNN の制約数（100×100 試行時） | 7,875,680 |
| CNN の logrows | 17 |

### 定性的指標

- `PyTorch → ONNX → ezkl` の再現可能な実験パイプラインを構築した。
- 小規模ニューラルネットワークに対して proof 生成と verify が可能であることを確認した。
- proof の改ざんが verify で検出されることを確認した。
- input/private、output/public、params/fixed の visibility 設定を整理した。
- CNN では回路規模と setup/prove コストが主要な制約となることを確認した。
- 入力サイズ 100×100 では prove が OOM となり、32×32 まで縮小して初めて全パイプラインが完了した。
- ZKML では通常推論（数 ms）に対し、proof 生成に数十秒〜数十分、鍵ファイルに数 GB が必要になることを実測した。
- 本研究で証明するのは forward pass の計算正当性であり、accuracy や意味的正しさではないことを明確化した。

---

## 10. パートナー・自己貢献

| № | パートナー / 自己貢献 | 支援の種類 |
|---:|---|---|
| 1 | コンピュータ技術・応用数学部 | 情報支援 |
| 2 | データ分析・人工知能系の指導教員・ кафедра | 相談支援 |
| 3 | 自己貢献 | ノートPC、ローカル開発環境、Python、PyTorch、ONNX、ezkl、実験スクリプト一式 |

---

## 11. 今後の展開と発展可能性

今後、本プロジェクトは以下の方向に発展させることができる。

**機能拡張:**

- 32×32 CNN で witness / proof / verify まで完了済み。より大きい入力サイズでの再実験を行う。
- 他のニューラルネットワーク構造を追加する。
- 量子化パラメータの比較を行う。
- 各段階の timing を自動収集する。
- 複数モデルに対して CSV / JSON 形式の結果レポートを生成する。

**技術的発展:**

- CNN の構造を最適化し、制約数を削減する。
- 入力画像サイズを小さくする。
- pruning や quantization-aware training を検討する。
- ezkl と他の ZKML フレームワークを比較する。
- より高性能な計算環境で proof generation を実行する。

**成果の共有:**

- ソースコードを GitHub に公開する。
- `PyTorch → ONNX → ezkl` パイプラインの README を作成する。
- 発表用プレゼンテーションと短い説明資料を作成する。
- ZKML に関する今後の卒業研究・修士研究の基礎として利用する。

---

## 12. 情報発信

| 情報発信の形式 | 内容 |
|---|---|
| ソースコード公開 | GitHub リポジトリ |
| 実験説明 | README ファイル |
| 成果発表 | 学期末プロジェクト発表用プレゼンテーション |
| 将来的な公開 | 学生論文集または кафедра の資料 |

---

## 13. 付録・追加情報

1. プロジェクト実施報告。
2. ソースコード：_[GitHub リンクがあれば記入]_。
3. MLP 実験結果：`ezkl_experiment/results.json`、`ezkl_experiment/results.csv`。
4. CNN 実験結果：`ezkl_experiment_fruit/results.json`、`results.csv`、`proof.bin`。
5. 主なスクリプト：
   - `run_ezkl_pipeline.py`
   - `run_ezkl_fruit_pipeline.py`
   - `learn/train_fruit_cnn.py`
   - `learn/finetune_user_pictures.py`
   - `learn/predict_fruit.py`
   - `learn/models/image_cnn.py`

---

## 14. 詳細費用見積もり

| № | 費用項目 | 費用 | 数量 | 合計 | 根拠・出典 |
|---:|---|---:|---:|---:|---|
| 1 | Python 3.12 | 無料 | 1 | 0 | オープンライセンス |
| 2 | PyTorch | 無料 | 1 | 0 | オープンソースライブラリ |
| 3 | ONNX | 無料 | 1 | 0 | オープン標準 |
| 4 | ezkl | 無料 | 1 | 0 | Open-source toolchain |
| 5 | Kaggle / Fruits-360 | 無料 | 1 | 0 | 実験用公開データセット |
| 6 | 開発環境 | 無料 | 1 | 0 | VS Code / Cursor / ローカル環境 |
| 7 | ノートPC・計算資源 | 自己負担 | 1 | 0 | 自己資源 |

---

# プロジェクト実施報告

## 1. 既存手法の比較分析

実用的な実装ツールを選択するため、機械学習推論の検証に関する複数のアプローチを比較した。

| 手法 | 種類 | 対象 | 検証内容 | 特徴 |
|---|---|---|---|---|
| SafetyNets | 対話型証明 | 小〜中規模 DNN | クラウド推論の正当性 | ZK ではなく、Prover–Verifier の対話が必要 |
| zkCNN | Zero-knowledge proof | CNN | CNN 推論の正当性 | 畳み込みニューラルネットワーク向け |
| ZKML | ZKP / SNARK | ML モデル | ML 推論の ZK 証明 | ZK を ML に実用適用する方向性 |
| ezkl | zkSNARK toolchain | ONNX モデル | forward pass の正当性 | ONNX モデルに対して witness / proof / verify を実行可能 |

比較の結果、本プロジェクトでは ezkl を採用した。理由は、ONNX モデルを入力として扱うことができ、settings 生成、回路コンパイル、setup、witness、proof、verify の流れがツールチェーンとして整理されているためである。

なお、SafetyNets、zkCNN、ZKML は文献ベースの比較対象であり、本プロジェクトでは再実装していない。実装の中心は ezkl である。

---

## 2. 理論的基礎

### 2.1 Verifiable Computation

Verifiable Computation とは、ある計算を外部の実行者に委任し、その結果が正しく得られたことを検証する考え方である。深層学習の文脈では、利用者が推論処理を外部サーバーに委任し、返された結果が本当に指定されたモデルと入力から計算されたものかを確認する問題に対応する。

### 2.2 Zero-Knowledge Proof

Zero-Knowledge Proof は、秘密情報を公開せずに、ある主張が正しいことを証明する方法である。本研究では、入力画像や中間計算値が秘密情報になり、公開されるのは出力 logits ベクトルである。

### 2.3 zkSNARK

zkSNARK は ZKP の一種であり、短い proof と高速な verify を特徴とする。zkSNARK を使うためには、検証したい計算を制約系として表現する必要がある。

### 2.4 ニューラルネットワークの算術回路化

ニューラルネットワークの推論計算を証明するためには、モデル内の演算を算術回路に変換する必要がある。Conv、ReLU、MaxPool、Linear などの演算は制約として表現される。Prover は、それらの制約を満たす witness が存在することを証明する。

検証される主張は次のように表せる。

\[
\exists w: C(x_{\mathrm{pub}}, w) = 0
\]

ここで、`C` は計算回路、`w` は秘密入力と中間計算値を含む witness、`x_pub` は公開出力である。

---

## 3. 実験パイプラインの設計

本プロジェクトでは、以下のパイプラインを使用した。

```mermaid
flowchart LR
  A[PyTorch model] --> B[ONNX export]
  B --> C[ezkl gen_settings]
  C --> D[compile_circuit]
  D --> E[gen_srs]
  E --> F[setup]
  F --> G[gen_witness]
  G --> H[prove]
  H --> I[verify]
```

このパイプラインは、MLP モデルに対しては最後の verify まで完全に実行した。CNN モデルに対しては、100×100 構成では setup までは完了したが prove で OOM となった。最終的に 32×32 構成に縮小し、verify まで完全に実行した。

---

## 4. MLP Proof-of-Concept の実装

### 4.1 実験目的

MLP Proof-of-Concept は、ezkl がローカル環境で正しく動作し、proof generation / verification の全サイクルを小規模モデルで実行できることを確認するために行った。

### 4.2 モデル構造

```text
Input [3]
  → Linear(3 → 4)
  → ReLU
  → Linear(4 → 2)
  → Output [2]
```

### 4.3 実行した処理

MLP に対して、以下の処理を実行した。

1. PyTorch でモデルを実装する。
2. 入力例を作成する。
3. モデルを ONNX に変換する。
4. `settings.json` を生成する。
5. 回路をコンパイルする。
6. SRS を生成する。
7. setup を実行する。
8. witness を生成する。
9. proof を生成する。
10. verify を実行する。
11. proof を改ざんし、再度 verify する。

### 4.4 MLP 実験結果

| Case | Verification | Settings (ms) | Witness (ms) | Proof (ms) | Verify (ms) |
|---|---|---:|---:|---:|---:|
| Honest | PASSED | 115.53 | 62.92 | 4512.56 | 44.60 |
| Tampered proof | FAILED | — | — | — | — |

正しい proof は受理され、改ざんした proof は拒否された。この結果から、proof を任意に書き換えると検証で検出されることが分かる。

---

## 5. フルーツ分類 CNN の実装

### 5.1 CNN 実験の目的

MLP 実験の後、画像入力を扱うモデルへの適用可能性を確認するために、FruitCNN を実装した。この実験の目的は accuracy の最大化ではなく、画像を入力し、20 次元 logits を出力する CNN を ezkl に接続できるかを確認することである。

### 5.2 データセット

| 項目 | 内容 |
|---|---|
| データセット | Fruits-360 |
| クラス数 | 20 |
| Train | 7861 |
| Test | 1957 |
| 入力（最終版） | 32×32 RGB |
| 前処理 | center crop + resize |

### 5.3 FruitCNN の構造（最終版：32×32）

```text
Input [1, 3, 32, 32]
  → Conv2d(3 → 4, 3×3)
  → ReLU
  → MaxPool2d(2)
  → Conv2d(4 → 8, 3×3)
  → ReLU
  → MaxPool2d(2)
  → Flatten
  → Linear(512 → 20)
  → Output logits [1, 20]
```

2回の MaxPool により、空間サイズは次のように変化する。

```text
32×32 → 16×16 → 8×8
```

Linear 層への入力数は以下である。

```text
8 × 8 × 8 = 512
```

### 5.4 モデルを段階的に小さくした経緯

CNN を ezkl に接続する過程で、**入力解像度とチャンネル数を段階的に下げた**。各段階で観察した状態を表 5.1 に示す。

**表 5.1 CNN 構成の段階的縮小と観察結果**

| 段階 | 入力 | チャンネル | Linear 入力 | 制約数 (num_rows) | pk.key | prove | 観察 |
|---|---|---:|---:|---:|---:|---|---|
| 旧構成 | 100×100 | 16 / 32 | 20000 | 約 1,846 万 | — | — | setup 時に OOM |
| 第1削減 | 100×100 | 8 / 16 | 10000 | 7,875,680 | 約 37 GB | **OOM** | setup 完了、witness 生成まで到達。RAM 23 GB 超過で prove 失敗 |
| 第2削減（試行） | 64×64 | 4 / 8 | 2048 | — | — | — | 学習開始前に 32×32 へ変更 |
| **最終版** | **32×32** | **4 / 8** | **512** | **375,464** | **約 2.3 GB** | **成功** | 全パイプライン完了。Honest PASSED |

#### 100×100 構成で観察した問題

100×100 RGB・チャンネル 8/16 の構成では、以下が確認された。

- **制約数** 約 787 万（MLP の 221 制約と比較して約 3.5 万倍）
- **`pk.key`** 約 37 GB（MLP の 529 MB と比較して約 70 倍）
- **setup** 30〜60 分、メモリ 8〜23 GB を使用
- **prove** 実行中に RAM が 23 GB まで上昇し **メモリ不足（OOM）** で中断
- WSL / Cursor 切断により `pk.key` 書き込みが途中で止まり、ファイル破損（`failed to fill whole buffer`）が複数回発生

#### 32×32 構成での結果

入力を 32×32、チャンネル 4/8 に縮小した結果：

- 制約数は **375,464**（100×100 比で約 **1/21**）
- `pk.key` は **約 2.3 GB**（100×100 比で約 **1/16**）
- Fruits-360 テスト精度 **98.47%**、ユーザー写真 fine-tuning 後 **19/19 = 100%**
- `prove` **約 62.7 秒**、`verify` **約 95 ms** で完了

### 5.5 モデルを小さくした理由

当初は、チャンネル数 16/32 のより大きい CNN も検討した。しかし、この構成では制約数が大きくなり、setup 時にメモリ不足が発生した。その後 8/16 チャンネル・100×100 に削減したが、prove 段階で再び OOM となった。最終的に **32×32・4/8 チャンネル** まで縮小して初めて、ezkl の全パイプライン（setup → prove → verify）が完了した。

| 構成 | チャンネル | Linear 入力 | 結果 |
|---|---:|---:|---|
| 旧構成 | 16 / 32 | 20000 | 約 1,846 万制約、setup 時に OOM |
| 第1削減 | 8 / 16 | 10000 | 約 787 万制約、prove 時に OOM（pk.key 37 GB） |
| **最終版** | **4 / 8** | **512** | **375,464 制約、全パイプライン完了** |

この変更は、分類精度を最大化するためではなく、**ZK 証明における回路規模と計算コストを実用可能な範囲に抑える**ためのものである。

---

## 6. CNN に対する ezkl 実験

### 6.1 実行した処理

FruitCNN（最終版：32×32、チャンネル 4/8）に対して、以下を実行した。

1. 学習済みモデル `fruit_cnn.pth` を読み込む。
2. 入力ファイル `sample_input.json` を準備する。
3. 通常の PyTorch 推論を実行する。
4. モデルを ONNX に変換する。
5. `settings.json` を生成する。
6. `model.compiled` を生成する。
7. `kzg.srs` を生成する。
8. setup を実行する（`pk.key`, `vk.key` 生成）。
9. witness を生成する。
10. proof を生成する。
11. verify を実行する。
12. proof を改ざんし、再度 verify する。

### 6.2 生成されたファイル（32×32 最終版）

| ファイル | 説明 | サイズ | 状態 |
|---|---|---:|---|
| `model.onnx` | FruitCNN の ONNX モデル | 約 53 KB | 生成済み |
| `settings.json` | ezkl の設定 | 約 43 KB | 生成済み |
| `model.compiled` | コンパイル済み回路 | 約 497 KB | 生成済み |
| `kzg.srs` | Structured Reference String | 約 17 MB | 生成済み |
| `pk.key` | proving key | **約 2.3 GB** | 生成済み |
| `vk.key` | verification key | 約 884 KB | 生成済み |
| `witness.json` | witness | 約 438 KB | 生成済み |
| `proof.bin` | proof | 約 54 KB | 生成済み |
| `results.json` / `results.csv` | 実験結果 | — | 生成済み |

### 6.3 実験メモ（2026年5月26日）

#### 100×100 構成での試行（未完了）

| 段階 | 状態 | 備考 |
|---|---|---|
| ONNX export | 完了 | `model.onnx` 約 800 KB |
| gen_settings | 完了 | 制約数 7,875,680 |
| compile_circuit | 完了 | `model.compiled` 約 8.3 MB |
| gen_srs | 完了 | `kzg.srs` 約 17 MB |
| setup | 完了 | `pk.key` 約 37 GB |
| gen_witness | 完了 | `witness.json` 約 4.2 MB |
| prove | **失敗（OOM）** | RAM 23 GB 超過 |
| verify | 未実行 | — |

#### 32×32 最終版（完了）

| 段階 | 状態 | 生成物 |
|---|---|---|
| ONNX export | 完了 | `model.onnx` 約 53 KB |
| gen_settings | 完了 | `settings.json`、制約数 375,464 |
| compile_circuit | 完了 | `model.compiled` 約 497 KB |
| gen_srs | 完了 | `kzg.srs` 約 17 MB |
| setup | 完了 | `pk.key` 約 2.3 GB、`vk.key` 約 884 KB |
| gen_witness | 完了 | `witness.json` 約 438 KB |
| prove | 完了 | `proof.bin` 約 54 KB |
| verify | 完了 | Honest **PASSED**、Tampered **FAILED** |

### 6.4 CNN 実験結果（32×32 最終版）

| Case | Verification | Settings (ms) | Witness (ms) | Proof (ms) | Verify (ms) |
|---|---|---:|---:|---:|---:|
| Honest | **PASSED** | 661.75 | 627.24 | 62694.91 | 95.17 |
| Tampered proof | **FAILED** | — | — | — | — |

Tampered proof は `[halo2] The constraint system is not satisfied` エラーで拒否された。

### 6.5 回路パラメータ（32×32 最終版）

| パラメータ | 100×100 試行時 | 32×32 最終版 |
|---|---:|---:|
| input_scale | 7 | 7 |
| logrows | 17 | 17 |
| num_rows | 7,875,680 | **375,464** |
| input_visibility | Private | Private |
| output_visibility | Public | Public |
| param_visibility | Fixed | Fixed |

`input_visibility = Private` は入力画像を公開しないことを意味する。`output_visibility = Public` は出力 logits ベクトルを公開することを意味する。`param_visibility = Fixed` はモデル重みが回路内に固定されることを意味する。

---

## 7. 結果と限界の分析

### 7.1 MLP 実験で確認できたこと

MLP 実験では、小規模ニューラルネットワークに対して、forward pass の正当性を示す proof を生成できることを確認した。Honest proof は受理され、改ざんした proof は拒否された。

### 7.2 CNN 実験が示すこと

CNN 実験から、画像入力を扱う ZKML では **通常の PyTorch 推論と比べて膨大な計算資源** が必要であることが分かった。

#### 計算コストの比較（実測）

| 項目 | MLP | CNN（32×32 最終版） | CNN（100×100 試行時） |
|---|---:|---:|---:|
| 制約数 | 221 | 375,464 | 7,875,680 |
| pk.key | 529 MB | 2.3 GB | 37 GB |
| proof 時間 | 4.5 秒 | **62.7 秒** | OOM（未完了） |
| verify 時間 | 45 ms | 95 ms | — |
| PyTorch 推論 | 数 ms | 数 ms | 数 ms |

通常の PyTorch 推論はいずれの構成でも数 ms 程度であるが、zkSNARK による proof 生成は **MLP で約 4.5 秒、CNN（32×32）で約 63 秒** を要した。100×100 構成では setup 完了後に prove 段階でメモリ不足となり、23 GB の RAM 環境では実行できなかった。

#### ZKML における主要ボトルネック

1. **回路規模の爆発**：100×100 RGB 入力（30,000 値）だけで制約数が約 787 万に達する。
2. **setup の重さ**：`pk.key` 生成に 30〜60 分、ディスク 2〜37 GB を要する。
3. **prove のメモリ**：100×100 では RAM 23 GB 超過。32×32 でも prove 中にメモリを大量消費する。
4. **環境依存**：WSL 切断により長時間処理が中断され、`pk.key` 破損が複数回発生した。

入力解像度を 100 → 64 → 32 と段階的に下げ、チャンネル数も 16/32 → 8/16 → 4/8 と削減した結果、32×32 構成で初めて全パイプラインが完了した。これは、**ZKML 実用化にはモデル構造の大幅な簡略化が不可欠**であることを示している。

### 7.3 証明されないこと

| 証明されない内容 | 説明 |
|---|---|
| モデルの accuracy | ZK は計算を検証するが、モデルの性能を保証しない |
| 予測クラスの意味的正しさ | proof は画像が本当に apple であることを保証しない |
| 学習過程の正しさ | 本研究では inference のみを検証対象とする |
| 大規模モデルへの一般的適用可能性 | CNN の時点で回路コストが大きい |

---

# 結論

本プロジェクトでは、深層学習モデルの推論結果の正当性を暗号学的に検証する方法を調査し、`PyTorch → ONNX → ezkl` の実験的パイプラインを実装した。

理論面では、verifiable computation、zero-knowledge proof、zkSNARK、算術回路、witness、proof の概念を整理した。また、本研究で実装したのは VC・ZKP・zkSNARK の3手法ではなく、zkSNARK 系 ZKP を利用する ezkl による推論検証パイプラインであることを明確にした。

実践面では、小規模 MLP モデルに対して ezkl の全パイプラインを実行した。Honest proof は正常に検証され、Tampered proof は拒否された。

20 クラスの FruitCNN については、100×100 構成で prove が OOM となる問題が発生した。入力解像度を 100 → 64 → 32、チャンネル数を 16/32 → 8/16 → 4/8 と段階的に削減した結果、32×32 構成で setup・witness・prove・verify まで完了し、Honest **PASSED**、Tampered **FAILED** を確認した。

CNN 実験から、ZKML では通常推論（数 ms）に対し proof 生成に数十秒、鍵ファイルに数 GB のディスクと大量の RAM が必要であることが実測で確認された。100×100 入力では 23 GB RAM 環境でも prove が不可能であった。

以上より、ezkl は小規模な深層学習モデルの推論計算を検証する実験ツールとして有効である。一方で、CNN やより大きなモデルに適用するには、モデル構造の最適化、入力サイズの削減、量子化設定の調整、より高性能な計算環境が必要である。

---

# 参考文献

1. Goldwasser S., Kalai Y.T., Rothblum G.N. Delegating Computation: Interactive Proofs and Muggles // STOC, 2008.
2. Groth J. On the Size of Pairing-based Non-interactive Arguments // EUROCRYPT, 2016.
3. Kate A., Zaverucha G., Goldberg I. Constant-Size Commitments to Polynomials and Their Applications // ASIACRYPT, 2010.
4. Weng J. et al. SAFENets: Secure and Fast DNN Inference.
5. Liu T. et al. zkCNN: Zero Knowledge Proofs for Convolutional Neural Network Predictions // NDSS, 2021.
6. ezkl Documentation. URL: https://github.com/zkonduit/ezkl
7. Halo2 Book. URL: https://zcash.github.io/halo2/
8. Fruits-360 Dataset. Kaggle: moltean/fruits.
9. PyTorch Documentation. URL: https://pytorch.org/docs/
10. ONNX Documentation. URL: https://onnx.ai/

---

# 付録

## 付録A. 実行コマンド

```bash
source .venv/bin/activate

python learn/scripts/prepare_fruit_dataset.py --download --overwrite
python learn/train_fruit_cnn.py
python learn/finetune_user_pictures.py
python learn/predict_fruit.py

python run_ezkl_pipeline.py
python run_ezkl_fruit_pipeline.py
```

---

## 付録B. プロジェクト構成

```text
kursov/
├── run_ezkl_pipeline.py
├── run_ezkl_fruit_pipeline.py
├── ezkl_experiment/
├── ezkl_experiment_fruit/
└── learn/
    ├── train_fruit_cnn.py
    ├── finetune_user_pictures.py
    ├── predict_fruit.py
    ├── models/
    │   ├── image_cnn.py
    │   ├── fruit_cnn.pth
    │   └── sample_input.json
    └── pictures/
```

---

## 付録C. MLP 実験結果

| Case | Verification | Settings (ms) | Witness (ms) | Proof (ms) | Verify (ms) |
|---|---|---:|---:|---:|---:|
| Honest | PASSED | 115.53 | 62.92 | 4512.56 | 44.60 |
| Tampered proof | FAILED | — | — | — | — |

---

## 付録D. CNN 実験結果

### D.1 32×32 最終版（完了）

| Case | Verification | Settings (ms) | Witness (ms) | Proof (ms) | Verify (ms) |
|---|---|---:|---:|---:|---:|
| Honest | PASSED | 661.75 | 627.24 | 62694.91 | 95.17 |
| Tampered proof | FAILED | — | — | — | — |

出典：`ezkl_experiment_fruit/results.json`（2026-05-26）

### D.2 100×100 試行時（prove 未完了）

| Case | Verification | 備考 |
|---|---|---|
| Honest | 未完了 | setup・witness まで完了。prove で OOM |
| Tampered proof | 未実行 | — |

| パラメータ | 値 |
|---|---:|
| num_rows | 7,875,680 |
| pk.key | 約 37 GB |
| prove | RAM 23 GB 超過で失敗 |

### D.3 モデル縮小の経緯

| 段階 | 入力 | チャンネル | 制約数 | pk.key | prove |
|---|---|---:|---:|---:|---|
| 旧構成 | 100×100 | 16/32 | 約 1,846 万 | — | setup OOM |
| 第1削減 | 100×100 | 8/16 | 7,875,680 | 37 GB | prove OOM |
| 第2削減（試行） | 64×64 | 4/8 | — | — | 32×32 へ変更 |
| **最終版** | **32×32** | **4/8** | **375,464** | **2.3 GB** | **成功（62.7 秒）** |

---

_版: 2026-05-26（32×32 CNN ezkl 全パイプライン完了版）。_
