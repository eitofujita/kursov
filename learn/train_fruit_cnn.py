import json
import random
import sys
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

LEARN_DIR = Path(__file__).resolve().parent
if str(LEARN_DIR) not in sys.path:
    sys.path.insert(0, str(LEARN_DIR))

from image_transform import (
    IMAGE_SIZE,
    IMAGE_SUFFIXES,
    apply_eval_transform,
    apply_train_transform,
)
from models.image_cnn import CLASS_NAMES, INPUT_SHAPE, FruitCNN

MODELS_DIR = LEARN_DIR / "models"
DATA_DIR = LEARN_DIR / "data" / "fruits"
CHECKPOINT_PATH = MODELS_DIR / "fruit_cnn.pth"
SAMPLE_INPUT_PATH = MODELS_DIR / "sample_input.json"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"


class FruitImageFolder(Dataset):
    def __init__(self, root: Path, train: bool, seed: int = 42) -> None:
        self.train = train
        self.rng = random.Random(seed)

        classes = sorted(p.name for p in root.iterdir() if p.is_dir())
        self.class_to_idx = {name: idx for idx, name in enumerate(classes)}
        self.samples: list[tuple[Path, int]] = []
        for class_name in classes:
            class_dir = root / class_name
            for path in sorted(class_dir.iterdir()):
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                    self.samples.append((path, self.class_to_idx[class_name]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[index]
        img = Image.open(path)
        if self.train:
            tensor = apply_train_transform(img, self.rng, size=IMAGE_SIZE)
        else:
            tensor = apply_eval_transform(img, size=IMAGE_SIZE)
        return tensor, label


def load_datasets():
    train_dir = DATA_DIR / "train"
    test_dir = DATA_DIR / "test"

    if not train_dir.is_dir() or not test_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset not found under {DATA_DIR}\n"
            "Run:\n"
            "   python learn/scripts/prepare_fruit_dataset.py --download --overwrite"
        )

    train_set = FruitImageFolder(train_dir, train=True)
    test_set = FruitImageFolder(test_dir, train=False)

    expected = set(CLASS_NAMES)
    found = set(train_set.class_to_idx.keys())
    if found != expected:
        raise RuntimeError(
            f"Unexpected class folders.\nExpected: {sorted(expected)}\nFound: {sorted(found)}"
        )

    return train_set, test_set


def train(num_epochs: int = 15, batch_size: int = 64) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    torch.manual_seed(42)

    train_set, test_set = load_datasets()
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

    model = FruitCNN(num_classes=len(CLASS_NAMES), image_size=IMAGE_SIZE).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    best_acc = 0.0
    best_state = None

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

        avg_loss = running_loss / len(train_set)
        accuracy = evaluate(model, test_loader, device)
        print(f"Epoch {epoch + 1}/{num_epochs}  loss={avg_loss:.4f}  test_acc={accuracy:.2%}")
        if accuracy >= best_acc:
            best_acc = accuracy
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"\nUsing best checkpoint (test_acc={best_acc:.2%})")

    sample_image, sample_label = test_set[0]
    with torch.no_grad():
        logits = model(sample_image.unsqueeze(0))
        pred = int(logits.argmax(dim=1).item())

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "num_classes": len(CLASS_NAMES),
            "input_shape": list(INPUT_SHAPE),
        },
        CHECKPOINT_PATH,
    )

    flat_input = sample_image.reshape(-1).tolist()
    SAMPLE_INPUT_PATH.write_text(
        json.dumps({"input_data": [flat_input]}, ensure_ascii=False),
        encoding="utf-8",
    )
    CLASS_NAMES_PATH.write_text(json.dumps(CLASS_NAMES, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nSaved model: {CHECKPOINT_PATH}")
    print(f"Saved sample input: {SAMPLE_INPUT_PATH}")
    print(f"Sample true label: {CLASS_NAMES[sample_label]} ({sample_label})")
    print(f"Sample prediction: {CLASS_NAMES[pred]} ({pred})")


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return correct / total if total else 0.0


if __name__ == "__main__":
    train()
