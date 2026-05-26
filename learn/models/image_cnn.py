import torch
import torch.nn as nn

from image_transform import IMAGE_SIZE

# 日常写真向け：よく見るフルーツ20種（ImageFolder のアルファベット順）
CLASS_NAMES = [
    "apple",
    "avocado",
    "banana",
    "blueberry",
    "cherry",
    "grape",
    "kiwi",
    "lemon",
    "mango",
    "mandarin",
    "orange",
    "papaya",
    "peach",
    "pear",
    "pineapple",
    "plum",
    "pomegranate",
    "raspberry",
    "strawberry",
    "watermelon",
]

NUM_CLASSES = len(CLASS_NAMES)
INPUT_SHAPE = (1, 3, IMAGE_SIZE, IMAGE_SIZE)  # batch, channel, height, width


def image_size_from_checkpoint(checkpoint: dict) -> int:
    shape = checkpoint.get("input_shape")
    if shape is None:
        return IMAGE_SIZE
    _, _, height, width = shape
    if height != width:
        raise ValueError(f"Expected square input, got input_shape={shape}")
    return int(height)


class FruitCNN(nn.Module):
    """RGB 画像 -> 20クラス分類の小さな CNN（ezkl 向けにチャンネル削減版）"""

    CONV1_OUT = 4
    CONV2_OUT = 8

    def __init__(self, num_classes: int = NUM_CLASSES, image_size: int = IMAGE_SIZE) -> None:
        super().__init__()
        self.image_size = image_size
        self.features = nn.Sequential(
            nn.Conv2d(3, self.CONV1_OUT, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(self.CONV1_OUT, self.CONV2_OUT, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        flat = self.CONV2_OUT * (image_size // 4) * (image_size // 4)
        self.classifier = nn.Linear(flat, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


def load_fruit_cnn(checkpoint_path, map_location: str = "cpu") -> tuple[FruitCNN, int]:
    checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    image_size = image_size_from_checkpoint(checkpoint)
    model = FruitCNN(num_classes=checkpoint["num_classes"], image_size=image_size)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, image_size


FashionCNN = FruitCNN
