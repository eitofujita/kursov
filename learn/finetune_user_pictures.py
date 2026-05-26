"""learn/pictures/ の日常写真で学習済みモデルをファインチューニングする。"""

import argparse
import json
import random
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

LEARN_DIR = Path(__file__).resolve().parent
if str(LEARN_DIR) not in sys.path:
    sys.path.insert(0, str(LEARN_DIR))

from image_transform import IMAGE_SIZE, IMAGE_SUFFIXES, apply_eval_transform, apply_train_transform, load_image
from models.image_cnn import CLASS_NAMES, INPUT_SHAPE, load_fruit_cnn

MODELS_DIR = LEARN_DIR / "models"
CHECKPOINT_PATH = MODELS_DIR / "fruit_cnn.pth"
SAMPLE_INPUT_PATH = MODELS_DIR / "sample_input.json"
DEFAULT_PICTURES_DIR = LEARN_DIR / "pictures"

# ファイル名の typo をクラス名に直す（拡張子除く stem -> CLASS_NAMES）
FILENAME_ALIASES = {
    "wartermelon": "watermelon",
    "watermelone": "watermelon",
    "strawbery": "strawberry",
    "pinapple": "pineapple",
    "pomegarnte": "pomegranate",
    "pomegranete": "pomegranate",
}


def label_from_filename(path: Path) -> str | None:
    """ファイル名（拡張子除く）が CLASS_NAMES にあればそのクラス名を返す。"""
    name = path.stem.lower()
    name = FILENAME_ALIASES.get(name, name)
    return name if name in CLASS_NAMES else None


def collect_labeled_pictures(*roots: Path) -> list[tuple[Path, int]]:
    samples: list[tuple[Path, int]] = []
    seen: set[str] = set()
    skipped: list[str] = []

    for root in roots:
        if not root.is_dir():
            continue
        for path in sorted(root.iterdir()):
            if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            class_name = label_from_filename(path)
            if class_name is None:
                skipped.append(path.name)
                continue
            if class_name in seen:
                continue
            seen.add(class_name)
            samples.append((path, CLASS_NAMES.index(class_name)))

    if skipped:
        print("Skipped (filename must match a class name, e.g. watermelon.jpg):")
        for name in skipped:
            print(f"  - {name}")

    return samples


class UserPictureDataset(Dataset):
    def __init__(
        self,
        samples: list[tuple[Path, int]],
        train: bool,
        repeats: int = 80,
        seed: int = 42,
    ) -> None:
        self.samples = samples
        self.train = train
        self.repeats = repeats
        self.rng = random.Random(seed)

        if not self.samples:
            raise FileNotFoundError(
                "No labeled pictures found.\n"
                "Place images in learn/pictures/ named by class, e.g. orange.jpg, pear.jpg"
            )

    def __len__(self) -> int:
        return len(self.samples) * (self.repeats if self.train else 1)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[index % len(self.samples)]
        img = load_image(path)
        if self.train:
            tensor = apply_train_transform(img, self.rng, size=IMAGE_SIZE)
        else:
            tensor = apply_eval_transform(img, size=IMAGE_SIZE)
        return tensor, label


def save_checkpoint(model: nn.Module, samples: list[tuple[Path, int]]) -> None:
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "num_classes": len(CLASS_NAMES),
            "input_shape": list(INPUT_SHAPE),
        },
        CHECKPOINT_PATH,
    )
    sample_path, _ = samples[0]
    sample = apply_eval_transform(load_image(sample_path), size=IMAGE_SIZE)
    SAMPLE_INPUT_PATH.write_text(
        json.dumps({"input_data": [sample.reshape(-1).tolist()]}, ensure_ascii=False),
        encoding="utf-8",
    )


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader) -> float:
    model.eval()
    correct = 0
    total = 0
    for images, labels in loader:
        preds = model(images).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return correct / total if total else 0.0


def predict_all(model: nn.Module, samples: list[tuple[Path, int]]) -> None:
    model.eval()
    print("\nPredictions on user pictures:")
    for path, label_idx in samples:
        expected = CLASS_NAMES[label_idx]
        x = apply_eval_transform(load_image(path), size=IMAGE_SIZE).unsqueeze(0)
        probs = torch.softmax(model(x), dim=1)[0]
        pred_idx = int(probs.argmax())
        pred = CLASS_NAMES[pred_idx]
        mark = "OK" if pred == expected else "NG"
        print(f"  [{mark}] {path.name:18} expected={expected:12} pred={pred:12} ({probs[pred_idx]:.1%})")


def finetune(
    pictures_dir: Path,
    num_epochs: int = 40,
    batch_size: int = 8,
    lr: float = 5e-4,
) -> None:
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

    original_dir = pictures_dir / "original"
    scan_dirs = [pictures_dir]
    if original_dir.is_dir():
        scan_dirs.append(original_dir)

    samples = collect_labeled_pictures(*scan_dirs)
    print(f"Fine-tuning on {len(samples)} pictures from {pictures_dir}")
    for path, idx in samples:
        print(f"  {path.name} -> {CLASS_NAMES[idx]}")

    model, _ = load_fruit_cnn(CHECKPOINT_PATH)
    print("\nBefore fine-tuning:")
    predict_all(model, samples)

    train_set = UserPictureDataset(samples, train=True)
    eval_set = UserPictureDataset(samples, train=False)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    eval_loader = DataLoader(eval_set, batch_size=batch_size, shuffle=False)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

        acc = evaluate(model, eval_loader)
        avg_loss = running_loss / len(train_set)
        print(f"Epoch {epoch + 1}/{num_epochs}  loss={avg_loss:.4f}  user_acc={acc:.2%}")

    save_checkpoint(model, samples)
    print(f"\nSaved fine-tuned model: {CHECKPOINT_PATH}")
    print("After fine-tuning:")
    predict_all(model, samples)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune FruitCNN on learn/pictures/ (filename = class name)."
    )
    parser.add_argument(
        "--pictures-dir",
        type=Path,
        default=DEFAULT_PICTURES_DIR,
        help=f"Directory with labeled photos (default: {DEFAULT_PICTURES_DIR})",
    )
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()
    finetune(args.pictures_dir, num_epochs=args.epochs)


if __name__ == "__main__":
    main()
