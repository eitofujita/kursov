# 研究・実装プラン

## 0. 固定テーマ（変更しない）

**深層学習モデルの推論結果の正当性に対する暗号学的検証**

本プランは上記テーマに沿って整理する。

---

## 1. 研究の目的（何をするか）

外部サーバーやクラウドが返す推論結果について、

- 結果をそのまま信じるのではなく
- **暗号学的な proof により「正しい計算だったか」を検証する**

ことを目的とする。

検証対象は **推論計算の正当性** であり、モデル精度や学習の正しさそのものではない。

---

## 2. 個人的な学習方針（モデル選択）

学習目的として **画像認識（CNN）** を採用する。

| 項目 | 内容 |
|---|---|
| 理由 | 深層学習の典型的タスクを学びつつ、推論結果の検証実験に接続するため |
| 初期モデル | 日常向けフルーツ20種の小さな CNN（28×28 グレースケール、20クラス） |
| 学習データ | Fruits-360（ezkl 用に 28×28 グレースケールに縮小） |
| コード配置 | 画像認識系は `learn/`、ezkl 検証はルート |
| 進め方 | **Phase 1**: ezkl 実験を先に完了 → **Phase 2**: RGB・日常写真向けに拡張 |
| 避けるもの（初期段階） | ResNet 級の大規模モデル（ezkl 回路が重くなりやすい） |

※ すでに完了している小規模 MLP 実験は **概念実証（PoC）** として残し、本番実験は CNN に移行する。

---

## 3. 実装と比較の役割分担

| 区分 | 内容 |
|---|---|
| **メイン実装** | `ezkl` による proof 生成・検証 |
| **比較分析（文献）** | SafetyNets / zkCNN / ZKML |
| **実装しない** | SafetyNets / zkCNN / ZKML の再実装 |

「いろんな暗号方式を全部コードで比較」ではなく、  
**ezkl を実装し、他手法は論文ベースで比較**する。

---

## 4. 全体フロー

```
[Phase A] 画像認識モデル
  PyTorch で小CNNを学習
  -> 推論（入力画像 -> クラススコア/予測）

[Phase B] ONNX 変換
  学習済みモデルを model.onnx に export

[Phase C] ezkl 検証パイプライン
  settings -> witness -> proof -> verify

[Phase D] 評価
  Honest: PASSED
  Tampered: FAILED
  各ステップの実行時間を記録

[Phase E] レポート
  第2章: 既存研究比較（文献）
  第3章: ezkl 実装実験（CNN）
```

---

## 5. 実装ステップ（具体）

### Step 1: 画像認識モデル
- Fruits-360 から日常でよく見る 20 クラスを選び、小さな CNN を PyTorch で学習
- 推論を実行し、出力（クラススコア）を確認

**20クラス（確定）**  
apple, avocado, banana, blueberry, cherry, grape, kiwi, lemon, mango, mandarin, orange, papaya, peach, pear, pineapple, plum, pomegranate, raspberry, strawberry, watermelon

### Step 2: ONNX 化
- 学習済み CNN を ONNX に export
- 入力形状・出力形状を固定

### Step 3: ezkl 設定
- `gen_settings` / `compile_circuit`
- `PyRunArgs` で visibility を設定（例: input=private, output=public）

### Step 4: 証明生成・検証
- `gen_witness` -> `prove` -> `verify`
- 改ざん proof で FAILED を確認

### Step 5: 結果整理
- `results.csv` / `results.json` に記録
- 実行時間（settings / witness / proof / verify）を表にまとめる

---

## 6. 何を「推論」し、何を「証明」するか

| 項目 | 内容 |
|---|---|
| 推論入力 | 画像（日常写真のフルーツ1枚、28×28 グレースケール） |
| 推論出力 | クラススコア（20次元） |
| 証明対象 | その出力が、指定モデル・指定入力に対する正しい forward 計算から得られたこと |
| 証明しないもの | モデルが高精度であること、学習が最適であること |

---

## 7. 期待する実験結果

| Case | 期待結果 |
|---|---|
| Honest（正常 proof） | `PASSED` |
| Tampered proof | `FAILED` |
| （任意）Tampered witness | `FAILED` |

あわせて各工程の実行時間を ms 単位で記録する。

---

## 8. レポート構成（案）

1. 序論  
2. 第1章: 暗号学的推論検証の理論的基礎  
3. 第2章: 既存手法の比較（SafetyNets, zkCNN, ZKML）※文献比較  
4. 第3章: 画像認識CNN + ezkl による実装実験  
5. 結論  
6. 参考文献  
7. 付録（ソースコード、実行ログ）

---

## 9. 記述上の注意（重要）

- テーマは「推論結果の正当性の暗号学的検証」であることを明記する。
- 画像認識は **学習・理解のための題材** として使う。
- 実装の中心は **ezkl による verify フロー** である。
- SafetyNets / zkCNN / ZKML は **理論比較** として扱う（再実装しない）。

---

## 10. 次にやること（優先順）

1. `python learn/scripts/prepare_fruit_dataset.py --download` で 20 クラスデータセットを準備  
2. `learn/train_fruit_cnn.py` で学習・推論結果確認  
3. ONNX export（`run_ezkl_fruit_pipeline.py` 内）  
4. `run_ezkl_fruit_pipeline.py` で ezkl 検証  
5. PASSED/FAILED + 実行時間の表作成  
6. 第2章（文献比較）の執筆  
7. 序論・結論の仕上げ  

---

## 11. 理解チェック（自分用）

| 質問 | 答え |
|---|---|
| テーマに合っているか？ | はい。推論結果の暗号学的検証が中心 |
| 画像認識は必須か？ | テーマ上必須ではないが、学習目的として採用してよい |
| 複数方式を全部実装する？ | いいえ。ezkl のみ実装、他は文献比較 |
| 何を verify する？ | 推論計算の正当性（proof の整合性） |
| 精度を verify する？ | いいえ |
