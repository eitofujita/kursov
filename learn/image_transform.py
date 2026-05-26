"""学習・推論で共通の画像前処理。"""

import random
from pathlib import Path

import torch
from PIL import Image, ImageEnhance

# チェックポイントと揃える（32×32 RGB、ezkl prove 向けに縮小）
IMAGE_SIZE = 32
PAD_COLOR = (255, 255, 255)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def center_crop_square(img: Image.Image) -> Image.Image:
    img = img.convert("RGB")
    width, height = img.size
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    return img.crop((left, top, left + side, top + side))


def resize_rgb(img: Image.Image, size: int = IMAGE_SIZE) -> Image.Image:
    return img.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)


def simulate_landscape_photo(img: Image.Image, rng: random.Random, size: int = IMAGE_SIZE) -> Image.Image:
    """学習画像を横長の日常写真っぽくしてから、推論と同じ前処理をかける。"""
    img = img.convert("RGB")
    if img.size[0] != size or img.size[1] != size:
        img = resize_rgb(img, size)

    aspect = rng.uniform(1.2, 1.7)
    canvas_w = max(size + 1, int(size * aspect))
    canvas_h = size
    canvas = Image.new("RGB", (canvas_w, canvas_h), PAD_COLOR)

    scale = rng.uniform(0.55, 0.95)
    fruit_size = max(16, int(size * scale))
    fruit = img.resize((fruit_size, fruit_size), Image.Resampling.BILINEAR)
    x = rng.randint(0, max(0, canvas_w - fruit_size))
    y = rng.randint(0, max(0, canvas_h - fruit_size))
    canvas.paste(fruit, (x, y))

    img = center_crop_square(canvas)
    return resize_rgb(img, size)


def pil_rgb_to_tensor(img: Image.Image) -> torch.Tensor:
    data = img.get_flattened_data() if hasattr(img, "get_flattened_data") else img.getdata()
    arr = torch.tensor(list(data), dtype=torch.float32).reshape(img.height, img.width, 3)
    return arr.permute(2, 0, 1) / 255.0


def apply_train_transform(img: Image.Image, rng: random.Random, size: int = IMAGE_SIZE) -> torch.Tensor:
    img = img.convert("RGB")
    if rng.random() < 0.4:
        img = simulate_landscape_photo(img, rng, size)
    else:
        img = center_crop_square(img)
        img = resize_rgb(img, size)

    if rng.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    if rng.random() < 0.5:
        angle = rng.uniform(-20, 20)
        img = img.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=PAD_COLOR)
    if rng.random() < 0.5:
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.65, 1.35))
    if rng.random() < 0.5:
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.65, 1.35))
    if rng.random() < 0.5:
        img = ImageEnhance.Color(img).enhance(rng.uniform(0.65, 1.35))
    return pil_rgb_to_tensor(img)


def apply_eval_transform(img: Image.Image, size: int = IMAGE_SIZE) -> torch.Tensor:
    img = center_crop_square(img)
    img = resize_rgb(img, size)
    return pil_rgb_to_tensor(img)


def preprocess_for_inference(img: Image.Image, size: int = IMAGE_SIZE) -> Image.Image:
    img = center_crop_square(img)
    return resize_rgb(img, size)


def load_image(path: Path) -> Image.Image:
    return Image.open(path)
