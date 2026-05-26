"""学習済み FruitCNN で1枚の画像を分類する。"""

import argparse
import sys
from pathlib import Path

import torch

LEARN_DIR = Path(__file__).resolve().parent
if str(LEARN_DIR) not in sys.path:
    sys.path.insert(0, str(LEARN_DIR))

from image_transform import IMAGE_SIZE, apply_eval_transform, load_image
from models.image_cnn import CLASS_NAMES, FruitCNN, load_fruit_cnn

CHECKPOINT_PATH = LEARN_DIR / "models" / "fruit_cnn.pth"


def load_model() -> tuple[FruitCNN, int]:
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {CHECKPOINT_PATH}\nRun: python learn/train_fruit_cnn.py"
        )
    model, image_size = load_fruit_cnn(CHECKPOINT_PATH)
    if image_size != IMAGE_SIZE:
        print(
            f"Note: checkpoint is {image_size}x{image_size}, "
            f"code IMAGE_SIZE={IMAGE_SIZE}. Using checkpoint size.",
            file=sys.stderr,
        )
    return model, image_size


def preprocess(path: Path, image_size: int) -> torch.Tensor:
    return apply_eval_transform(load_image(path), size=image_size).unsqueeze(0)


def predict(image_path: Path, top_k: int = 3) -> list[tuple[str, float]]:
    model, image_size = load_model()
    x = preprocess(image_path, image_size)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0]
    k = min(top_k, len(CLASS_NAMES))
    values, indices = torch.topk(probs, k)
    return [(CLASS_NAMES[i], float(v)) for i, v in zip(indices.tolist(), values.tolist())]


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict fruit class from one image.")
    parser.add_argument("image", type=Path, help="Path to image file (jpg/png etc.)")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    if not args.image.is_file():
        raise FileNotFoundError(f"Image not found: {args.image}")

    results = predict(args.image, top_k=args.top_k)
    print(f"Image: {args.image}")
    for rank, (name, prob) in enumerate(results, start=1):
        print(f"  {rank}. {name:12}  {prob:.1%}")


if __name__ == "__main__":
    main()
