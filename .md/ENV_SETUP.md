# ezkl 実装実験の環境構築

## 1) 仮想環境

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 2) 依存関係の導入

```bash
pip install -U pip
pip install -r requirements.txt
```

## 3) 実装実験の実行

```bash
python run_ezkl_pipeline.py
```

## 4) 生成される成果物

- `ezkl_experiment/model.onnx`
- `ezkl_experiment/settings.json`
- `ezkl_experiment/model.compiled`
- `ezkl_experiment/kzg.srs`
- `ezkl_experiment/vk.key`
- `ezkl_experiment/pk.key`
- `ezkl_experiment/witness.json`
- `ezkl_experiment/proof.bin`
- `ezkl_experiment/proof_tampered.bin`
- `ezkl_experiment/results.json`
- `ezkl_experiment/results.csv`
