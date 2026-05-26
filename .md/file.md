# ファイルの役割一覧

## ルート直下

| ファイル / フォルダ | 役割 |
|---|---|
| `run_ezkl_pipeline.py` | MLP PoC。`PyTorch → ONNX → ezkl` 一括実行 |
| `run_ezkl_fruit_pipeline.py` | フルーツ CNN 版 ezkl 検証 |
| `ezkl_experiment/` | MLP 実験成果物（完了） |
| `ezkl_experiment_fruit/` | CNN 実験成果物（実行後に生成） |
| `requirements.txt` | Python 依存パッケージ |
| `plan.md` | 研究・実装プラン |
| `Todo.md` | タスク一覧 |
| `krusov.md` / `kursov-ru.md` | 研究方針（日/露） |

## learn/（画像認識）

| ファイル / フォルダ | 役割 |
|---|---|
| `train_fruit_cnn.py` | Fruits-360 で CNN を学習 |
| `finetune_user_pictures.py` | `learn/pictures/` で追加学習 |
| `predict_fruit.py` | 画像1枚の推論 |
| `image_transform.py` | 100×100 RGB 前処理 |
| `models/image_cnn.py` | FruitCNN 定義（20クラス） |
| `models/fruit_cnn.pth` | 学習済み重み |
| `models/sample_input.json` | ezkl 用サンプル入力（1枚分） |
| `pictures/` | 推論・ファインチューニング用写真 |
| `scripts/prepare_fruit_dataset.py` | Kaggle からデータセット作成 |
| `scripts/resize_pictures_for_inference.py` | 写真のリサイズ補助 |
| `data/fruits/` | train/ test/ データセット |

## .md/（ドキュメント）

| ファイル | 役割 |
|---|---|
| `現在地.md` | プロジェクトの現在状況 |
| `ezkl_推論証明の仕組み.md` | 何を証明しているか（数学・アルゴリズム） |
| `memo.md` | ezkl 実験結果の読み方 |
| `file.md` | 本ファイル |
| `ENV_SETUP.md` | 環境構築手順 |

## 削除済み（整理）

| 削除したもの | 理由 |
|---|---|
| `bench_ezkl/` | ONNX opset 比較の一時成果物 |
| `rikai.md` | 空ファイル |
| `.md/wakaranai.md` | 他ドキュメントと重複 |
| `__pycache__/` | Python キャッシュ（再生成される） |
