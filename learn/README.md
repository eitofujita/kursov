# learn/ — 画像認識（深層学習）

フルーツ画像認識の **学習・推論** 用コード。  
**ezkl による検証** はルートの `run_ezkl_fruit_pipeline.py` が担当します。

## 仕様

| 項目 | 内容 |
|---|---|
| 入力 | **100×100 RGB**（中央クロップ → リサイズ） |
| クラス数 | 20 |
| モデル | FruitCNN（Conv×2 + Linear） |

## 構成

```
learn/
├── train_fruit_cnn.py              # Kaggle データで学習
├── finetune_user_pictures.py       # learn/pictures/ で追加学習
├── predict_fruit.py                # 画像1枚の推論
├── image_transform.py              # 共通前処理
├── pictures/                       # 日常写真（ファイル名 = クラス名）
├── models/
│   ├── image_cnn.py
│   ├── fruit_cnn.pth               # 学習後に生成
│   ├── sample_input.json           # ezkl 用サンプル入力
│   └── class_names.json
├── scripts/
│   ├── prepare_fruit_dataset.py    # Fruits-360 取得
│   └── resize_pictures_for_inference.py
└── data/fruits/                    # train/ test/（prepare 後）
```

## 実行手順

プロジェクトルート（`kursov/`）から:

```bash
source .venv/bin/activate

# 1) データ準備（初回のみ）
python learn/scripts/prepare_fruit_dataset.py --download --overwrite

# 2) 学習
python learn/train_fruit_cnn.py

# 3) 任意: 日常写真でファインチューニング
python learn/finetune_user_pictures.py

# 4) 推論
python learn/predict_fruit.py learn/pictures/banana.jpg

# 5) ezkl 検証（ルート）
python run_ezkl_fruit_pipeline.py
```

## 20クラス

apple, avocado, banana, blueberry, cherry, grape, kiwi, lemon, mango, mandarin, orange, papaya, peach, pear, pineapple, plum, pomegranate, raspberry, strawberry, watermelon

## 補足

- `sample_input.json` は学習/ファインチューニング終了時に **1枚分** 自動保存される（ezkl の入力）
- ファインチューニング後は `fruit_cnn.pth` と `sample_input.json` が **上書き** される
