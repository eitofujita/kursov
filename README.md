# 深層学習推論の暗号学的検証

PyTorch で小規模ニューラルネットワークを作成し、ONNX 経由で [ezkl](https://github.com/zkonduit/ezkl) により推論結果の証明生成・検証を行う実験プロジェクトです。

---

## 必要環境

- Python 3.12 推奨
- Linux（WSL2 可）
- ディスク容量: ezkl / torch 含め数 GB 程度

---

## セットアップ

プロジェクトルート（`kursov/`）で実行します。

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
python -c "import ezkl, torch, onnx; print('OK')"
```

---

## 起動方法

**必ず仮想環境を有効化した状態で** 実行してください。

### A. MLP 版（概念実証・PoC）

```bash
python run_ezkl_pipeline.py
```

### B. フルーツ CNN 版（20クラス・ezkl 優先）

```bash
# 1) データ準備（kagglehub で Fruits-360 を取得）
python learn/scripts/prepare_fruit_dataset.py --download --overwrite

# 2) 学習（learn/ 内）
python learn/train_fruit_cnn.py

# 3) ezkl 検証（ルート）
python run_ezkl_fruit_pipeline.py
```

入力は **32×32 RGB**（中央クロップ → リサイズ）。詳細は [`learn/README.md`](learn/README.md) を参照。

> **GitHub について:** `pk.key`（数 GB）・`kzg.srs`・データセット等は `.gitignore` 対象です。clone 後は `pip install` と `run_ezkl_fruit_pipeline.py` で再生成してください。

---

## 推論（画像1枚の分類）

学習済みモデル `learn/models/fruit_cnn.pth` を使い、手持ちの画像からフルーツ名を推論します。

### 前提

- 仮想環境を有効化していること
- 先に `python learn/train_fruit_cnn.py` で学習済みであること

### 基本コマンド

プロジェクトルート（`kursov/`）から:

```bash
source .venv/bin/activate
python learn/predict_fruit.py <画像ファイルのパス>
```

### 使用例

```bash
# サンプル画像（learn/pictures/ 内）
python learn/predict_fruit.py learn/pictures/banana.jpg
python learn/predict_fruit.py learn/pictures/apple.jpg
python learn/predict_fruit.py learn/pictures/strawberry.jpg
python learn/predict_fruit.py learn/pictures/grape.jpg

# 自分の写真
python learn/predict_fruit.py /path/to/your/photo.jpg
```

### オプション

```bash
# 上位5候補を表示（デフォルトは3）
python learn/predict_fruit.py learn/pictures/banana.jpg --top-k 5
```

### 出力例

```
Image: learn/pictures/banana.jpg
  1. banana        78.3%
  2. lemon         12.1%
  3. mango          4.5%
```

### 推論時の仕様

| 項目 | 内容 |
|---|---|
| 対応形式 | jpg / jpeg / png / webp など（Pillow が読める形式） |
| 入力変換 | **32×32 RGB**（中央クロップ → リサイズ、学習データと同じ） |
| 対応クラス | **20種類**（`learn/models/image_cnn.py` の `CLASS_NAMES`） |

日常写真の精度が低い場合、`learn/pictures/` に **ファイル名 = クラス名** で置いてファインチューニング:

```bash
# 例: orange.jpg, pear.jpg, apple.jpg ...
python learn/finetune_user_pictures.py
python learn/predict_fruit.py learn/pictures/orange.jpg
```

※ ベースモデル更新後は **再学習** → 必要なら **ファインチューニング** の順: `train_fruit_cnn.py` → `finetune_user_pictures.py`

### 推論だけ試す最短手順

すでに学習済みの場合:

```bash
source .venv/bin/activate
python learn/predict_fruit.py learn/pictures/banana.jpg
```

---

## プロジェクト構成

```
kursov/
├── run_ezkl_pipeline.py           # MLP PoC
├── run_ezkl_fruit_pipeline.py     # フルーツ CNN + ezkl
├── ezkl_experiment/               # MLP 成果物（完了）
├── ezkl_experiment_fruit/         # CNN 成果物（実行後に生成）
├── learn/                         # 画像認識（学習・推論・データ準備）
│   ├── train_fruit_cnn.py
│   ├── finetune_user_pictures.py
│   ├── predict_fruit.py
│   ├── pictures/                  # 推論・ファインチューニング用写真
│   ├── models/                    # image_cnn.py, fruit_cnn.pth 等
│   ├── scripts/
│   └── data/fruits/               # Fruits-360（prepare で取得）
├── plan.md, Todo.md, krusov.md, kursov-ru.md
└── .md/                           # 現在地・ezkl解説・メモ
```

---

## 関連ドキュメント

| ファイル | 内容 |
|---|---|
| `.md/現在地.md` | プロジェクトの現在状況 |
| `.md/ezkl_推論証明の仕組み.md` | 何を証明しているか（数学・アルゴリズム） |
| `learn/README.md` | 画像認識コードの説明 |
| `plan.md` | 研究・実装プラン |
| `Todo.md` | これからやること |
| `.md/file.md` | 各ファイルの役割 |
| `.md/memo.md` | ezkl 実験結果の読み方 |

---

## トラブルシューティング

### `ModuleNotFoundError: No module named 'ezkl'`

`source .venv/bin/activate` 後に実行してください。

### `Checkpoint not found`

先に `python learn/train_fruit_cnn.py` を実行してください。

### 推論で `Model not found`

`learn/models/fruit_cnn.pth` がありません。学習を実行してください。

```bash
python learn/train_fruit_cnn.py
```
