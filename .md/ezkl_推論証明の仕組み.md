# ezkl 推論・証明で「何を証明しているか」— 数学とアルゴリズム

最終更新: 2026-05-25  
対象: `run_ezkl_fruit_pipeline.py` / `ezkl_experiment_fruit/`

---

## 1. 扉の例えをこのプロジェクトに当てはめる

あなたが説明した例:

> 扉を開けない状態で、「あなたが私の前に立っている」ことを暗号で証明する

これは **Zero-Knowledge Proof（ゼロ知識証明）** の典型例です。  
**秘密（witness）** を見せずに、**主張（statement）** が成り立つことを示します。

### 本プロジェクトでの対応関係

| 例え | 本プロジェクト（FruitCNN + ezkl） |
|------|-----------------------------------|
| 「前に立っている」という **主張** | 「この **公開出力 logits** は、**固定モデル** に **ある入力画像** を通した結果である」 |
| 扉の向こうで見えない **事実** | **入力画像のピクセル値**（30,000 個、`input.json`） |
| 検証者が見てよい **公開情報** | **20 次元の出力ベクトル**（各クラスのスコア）と、**モデル構造＋重み**（回路に固定） |
| **証明** `proof.bin` | 「計算をちゃんとやった」ことを示す短いデータ |
| **検証** `verify` | 証明が偽造されていなければ `PASSED` |

### コード上の visibility 設定

`run_ezkl_fruit_pipeline.py` より:

```python
run_args.input_visibility = "private"   # 入力画像 → 証明に含めない
run_args.param_visibility = "fixed"     # モデル重み → 回路に固定（公開前提）
run_args.output_visibility = "public"   # 推論出力 → 検証者が見る
```

つまり証明者（Prover）は次を主張します:

> **秘密の入力画像 `x` を知っていて、固定モデル `W` による ONNX/CNN 計算の結果が、公開されている出力 `y` と一致する。**

---

## 2. 何を証明しているか / 何を証明していないか

### 証明していること（Statement）

数学的には、次の関係 \(R\) を満たす **witness** が存在すること:

\[
R(\mathsf{pub}, \mathsf{wit}) = 1
\]

ここで:

| 記号 | 中身（本プロジェクト） |
|------|------------------------|
| \(\mathsf{pub}\) | 公開入力・公開出力（主に **20 次元 logits**） |
| \(\mathsf{wit}\) | 秘密 witness（**100×100×3 の量子化ピクセル**、中間計算値） |
| \(C_W\) | `model.compiled` — FruitCNN を算術回路に変換したもの |
| 関係 \(R\) | 「witness を \(C_W\) に代入すると、公開出力が得られる」 |

**言い換え:**

\[
\exists x \in \{0,\ldots,255\}^{3 \times 100 \times 100}\ \text{(量子化後)}:\quad
C_W(x) = y
\]

- \(W\): `fruit_cnn.pth` から ONNX 経由で回路に焼き込まれた重み
- \(x\): `input.json` の画像（現在は `Avocado.webp` 由来）
- \(y\): 公開される 20 クラス分の logit 出力

**verify が PASSED** なら:

1. 証明者は **ある秘密入力** を知っている  
2. その入力を **固定 FruitCNN 回路** に通すと **公開出力** になる  
3. 証明 `proof.bin` は改ざんされていない（Honest ケース）

**Tampered ケース** では `proof.bin` の 1 ビットを反転 → verify が `FAILED` になる。  
これは「改ざんされた証明は受理されない」ことを確認する実験です。

### 証明していないこと（重要）

| 項目 | 理由 |
|------|------|
| 「avocado が正解」という **意味的な正しさ** | 正解ラベルは回路の制約に含まれない |
| **モデル精度** | 学習の良し悪しは検証対象外 |
| **学習データや Kaggle データの正当性** | 重みは「固定パラメータ」として扱うだけ |
| **浮動小数点 PyTorch と完全一致** | ezkl は **量子化した離散演算** で近似 |

`plan.md` にもある通り、検証対象は **推論計算の正当性** であり、**精度の正当性** ではない。

---

## 3. 全体パイプライン（何がいつ作られるか）

```
input.json (秘密入力)
    │
    ▼
gen_witness ──► witness.json (全中間値 = witness)
    │
    ▼
prove(pk, witness) ──► proof.bin (短い証明)
    │
    ▼
verify(vk, proof, 公開出力) ──► PASSED / FAILED
```

| ファイル | 役割 |
|----------|------|
| `model.onnx` | PyTorch FruitCNN の ONNX 表現 |
| `settings.json` | 量子化スケール、visibility、回路サイズ |
| `model.compiled` | Halo2/Plonkish 制約システム |
| `kzg.srs` | KZG 多項式コミットメント用 SRS |
| `pk.key` / `vk.key` | 証明鍵 / 検証鍵 |
| `witness.json` | 入力＋全レイヤー中間値 |
| `proof.bin` | ゼロ知識証明本体 |
| `results.json` | 時間計測と PASSED/FAILED |

---

## 4. 数学的枠組み

### 4.1 算術回路（Arithmetic Circuit）

深層学習の演算（畳み込み、ReLU、行列積）を、有限体 \(\mathbb{F}_p\) 上の **加算・乗算ゲート** に分解します。

FruitCNN の構造（`learn/models/image_cnn.py`）:

```
Input [1,3,100,100]
  → Conv2d(3→16) → ReLU → MaxPool
  → Conv2d(16→32) → ReLU → MaxPool
  → Flatten → Linear(2500→20)
  → Output [1,20]  (logits)
```

ezkl はこれを ONNX グラフとして読み、**Plonkish 制約**（Halo2 系）にコンパイルします。  
`settings.json` より、本 CNN 回路は約 **1,800 万行** の制約規模（`num_rows: 18465680`）です。

### 4.2 量子化（Fixed-Point）

浮動小数点はそのまま証明できないため、スケール \(s = 7\) で固定小数点化します:

\[
\tilde{x} = \lfloor x \cdot 2^s \rceil \in \mathbb{Z}
\]

- `input_scale: 7`, `param_scale: 7`
- 演算は整数上で行い、オーバーフローを `lookup_range: [-32768, 32768]` 等で制御
- `low scale values (<8) may impact precision` は、この近似誤差の警告

**注意:** 証明されるのは **量子化回路** \(C_W^{\mathrm{fixed}}\) に対する計算の正しさであり、PyTorch の float32 結果との完全一致ではない。

### 4.3 制約システム（R1CS / Plonkish）

古典的には **R1CS**（Rank-1 Constraint System）:

\[
(A \cdot z) \circ (B \cdot z) = (C \cdot z)
\]

- \(z\): witness ベクトル（公開入力 + 秘密入力 + 中間変数）
- \(\circ\): Hadamard 積（要素ごとの積）

ezkl / Halo2 は **Plonkish** 方式（より柔軟な「カスタムゲート」）を使い、ReLU や lookup テーブルを効率化します。  
`dynamic lookup has 2 blocks` は、この lookup 引数の内部ログです。

### 4.4 証明したい NP 言語

公開入力を \(x_{\mathrm{pub}}\)、秘密 witness を \(w\) とすると:

\[
L = \{\, x_{\mathrm{pub}} \mid \exists w:\ C_W(x_{\mathrm{pub}}, w) = 0 \,\}
\]

（制約がすべて満たされる ⇔ 回路の出力が整合する）

Prover は \((x_{\mathrm{pub}}, w)\) を知り、Verifier は \(x_{\mathrm{pub}}\)（＋公開出力）だけ知る。

---

## 5. zkSNARK アルゴリズム（ezkl が使う方式）

### 5.1 三つの構成要素

| 要素 | 本プロジェクトでの実装 |
|------|----------------------|
| **算術化** | ONNX → `compile_circuit` → Plonkish 制約 |
| **多項式コミットメント** | **KZG**（Kate-Zaverucha-Goldberg） |
| **証明システム** | **Halo2** 系 SNARK（ペアリングベース） |

### 5.2 Setup（信頼セットアップ）

```
gen_srs(kzg.srs)     ← logrows=17 に応じた Structured Reference String
setup(compiled)      ← pk.key (Proving Key), vk.key (Verification Key)
```

**KZG SRS** のイメージ:

秘密値 \(\tau\)（破棄される）に対し、群 \(\mathbb{G}_1, \mathbb{G}_2\) 上で:

\[
\mathsf{SRS} = \{\, g, g^{\tau}, g^{\tau^2}, \ldots, g^{\tau^d} \,\}
\]

多項式 \(f(X)\) のコミットメント:

\[
\mathsf{Com}(f) = g^{f(\tau)}
\]

（実際には \(\mathbb{G}_1\) 上の楕円曲線点として計算）

- **Proving Key `pk.key`**: 制約多項式を満たす witness から証明を組み立てるためのデータ
- **Verification Key `vk.key`**: 公開入力だけで検証できる最小情報

### 5.3 Witness 生成

```
gen_witness(input.json, model.compiled) → witness.json
```

各ゲート（Conv, ReLU, MatMul…）について:

1. 入力テンソルを量子化整数に変換
2. 演算結果を計算
3. すべての Plonkish 制約が成り立つように中間値を埋める

witness \(z\) は **数百万〜数千万** 規模のベクトルになり得ます（CNN なので MLP PoC より遥かに大きい）。

### 5.4 Prove（証明生成）

```
prove(witness.json, pk.key) → proof.bin
```

概念的な手順:

1. **制約充足の確認**  
   すべての制約多項式 \(C_i(z) = 0\) が witness \(z\) で満たされる

2. **多項式のコミット**  
   制約を多項式にまとめ、KZG でコミット \(\mathsf{Com}(f)\)

3. **Fiat-Shamir 変換**（非対話化）  
   対話的プロトコルの challenge を、ハッシュ関数 \(H\) で生成:
   \[
   \alpha = H(\mathsf{Com}(f), \ldots)
   \]

4. **Opening Proof**  
   評価点での多項式値を開示し、コミットメントと一致することを示す

出力 `proof.bin` は witness 全体より **はるかに短い**（数 KB〜数 MB 程度）。

### 5.5 Verify（証明検証）

```
verify(proof.bin, vk.key, settings.json) → PASSED / FAILED
```

Verifier は:

1. 公開入力（出力 logits）を受け取る
2. `proof.bin` 内の KZG コミットメントと opening を検査
3. **ペアリング等式** が成立すれば PASSED

ペアリング \(\ e: \mathbb{G}_1 \times \mathbb{G}_2 \to \mathbb{G}_T \) を用いた検査（概念式）:

\[
e(A, B) = e(C, D)
\]

等式が 1 つでも崩れれば（改ざん proof など）`FAILED`。

**検証時間** は証明生成より桁違いに短い（MLP PoC では verify ≈ 45 ms）。

---

## 6. あなたのプロジェクトでの「主張」の具体例

現在の設定（2026-05-25 時点）:

| 項目 | 値 |
|------|-----|
| モデル | ファインチューニング後 `fruit_cnn.pth` |
| 入力 | `Avocado.webp` 前処理済み（秘密） |
| PyTorch 予測 | `avocado`（class 1） |
| 公開出力 | 20 次元 logits（`output_visibility = public`） |

Prover が証明する主張（自然言語）:

> 「私は 100×100 RGB の画像データを知っており、公開されている FruitCNN（固定重み）で推論すると、公開されている 20 次元出力ベクトルが得られる。」

Verifier が **入力画像を見ずに** 確認できること:

- 出力は **そのモデルによる正当な推論結果** である（量子化回路の意味で）
- 証明は **改ざんされていない**

Verifier が **確認できない** こと:

- 入力が本当に avocado の写真か（画像そのものは secret）
- 予測が「正しい」か（正解ラベルは関与しない）

---

## 7. MLP PoC との比較

| 項目 | MLP PoC (`ezkl_experiment/`) | Fruit CNN（本実験） |
|------|------------------------------|---------------------|
| 入力次元 | 小（例: 784） | 30,000（100×100×3） |
| 回路規模 | 約 55 万行 | 約 1,846 万行 |
| proof 時間 | 約 4.5 秒 | **数十分〜数時間**（setup 含む） |
| verify 時間 | 約 45 ms | 短い（相対的） |
| 証明の意味 | 同じ（計算正当性） | 同じ（計算正当性） |

アルゴリズムは同じ **ezkl + KZG + Plonkish/Halo2** だが、CNN は回路が大きいため計算コストが跳ね上がる。

---

## 8. 図: 情報の流れと公開範囲

```mermaid
flowchart LR
  subgraph secret [秘密 Prover のみ]
    IMG[input.json 画像ピクセル]
    MID[witness.json 中間活性化]
  end

  subgraph public [公開 Verifier も知る]
    MODEL[固定モデル W in model.compiled]
    OUT[公開 logits 20次元]
    VK[vk.key + settings.json]
  end

  subgraph crypto [暗号処理]
    PROVE[prove → proof.bin]
    VER[verify → PASSED/FAILED]
  end

  IMG --> PROVE
  MID --> PROVE
  MODEL --> PROVE
  PROVE --> VER
  OUT --> VER
  VK --> VER
```

---

## 9. まとめ（レポート用に短く）

1. **証明対象**: 固定 CNN モデルによる推論計算が、公開出力と整合する  
2. **秘密**: 入力画像（と内部 witness）  
3. **公開**: モデル（fixed）、出力 logits、検証鍵  
4. **数学**: 算術回路 + 量子化 + Plonkish 制約 + KZG コミットメント + SNARK  
5. **verify PASSED の意味**: 「計算を偽造していない」ことの暗号学的保証  
6. **verify PASSED ≠ 予測が正しい**: 精度検証ではない  

---

## 10. 参考文献・リンク

- [ezkl 公式](https://github.com/zkonduit/ezkl)
- [Halo2](https://zcash.github.io/halo2/) — Plonkish 証明システム
- Kate, Zaverucha, Goldberg (2010) — **KZG 多項式コミットメント**
- Groth (2016) / PLONK 系 — 現代 zkSNARK の基礎
- 本リポジトリ: `plan.md`（研究目的）、`.md/memo.md`（実行結果の読み方）
