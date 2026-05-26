"""Fruits-360 から日常向け 20 クラスの train/test フォルダを作成する。"""

import argparse
import random
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUT = BASE_DIR / "data" / "fruits"
KAGGLE_DATASET = "moltean/fruits"

# (出力フォルダ名, Fruits-360 内フォルダ名の先頭一致)
FRUIT_SOURCES = [
    ("apple", "Apple"),
    ("avocado", "Avocado"),
    ("banana", "Banana"),
    ("blueberry", "Blueberry"),
    ("cherry", "Cherry"),
    ("grape", "Grape"),
    ("kiwi", "Kiwi"),
    ("lemon", "Lemon"),
    ("mango", "Mango"),
    ("mandarin", "Mandarine"),
    ("orange", "Orange"),
    ("papaya", "Papaya"),
    ("peach", "Peach"),
    ("pear", "Pear"),
    ("pineapple", "Pineapple"),
    ("plum", "Plum"),
    ("pomegranate", "Pomegranate"),
    ("raspberry", "Raspberry"),
    ("strawberry", "Strawberry"),
    ("watermelon", "Watermelon"),
]

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def download_fruits360() -> Path:
    import kagglehub

    print(f"Downloading dataset via kagglehub: {KAGGLE_DATASET}")
    path = kagglehub.dataset_download(KAGGLE_DATASET)
    dataset_path = Path(path)
    print(f"Path to dataset files: {dataset_path}")
    return dataset_path


def find_source_folder(training_dir: Path, prefix: str) -> Path:
    matches = sorted(
        p for p in training_dir.iterdir() if p.is_dir() and p.name.startswith(prefix)
    )
    if not matches:
        raise FileNotFoundError(
            f"No folder starting with '{prefix}' under {training_dir}"
        )
    return matches[0]


def list_images(folder: Path) -> list[Path]:
    return sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )


def copy_split(
    src_dir: Path,
    dst_train: Path,
    dst_test: Path,
    class_name: str,
    test_ratio: float,
    seed: int,
) -> tuple[int, int]:
    images = list_images(src_dir)
    if not images:
        raise RuntimeError(f"No images found in {src_dir}")

    rng = random.Random(seed)
    rng.shuffle(images)
    test_count = max(1, int(len(images) * test_ratio))
    test_images = images[:test_count]
    train_images = images[test_count:]

    train_dir = dst_train / class_name
    test_dir = dst_test / class_name
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    for src in train_images:
        shutil.copy2(src, train_dir / src.name)
    for src in test_images:
        shutil.copy2(src, test_dir / src.name)

    return len(train_images), len(test_images)


def resolve_training_dir(fruits360_path: Path) -> Path:
    candidates = [
        fruits360_path / "Training",
        fruits360_path / "fruit-360" / "Training",
        fruits360_path / "fruits-360" / "Training",
        fruits360_path / "fruits-360_100x100" / "Training",
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate

    for candidate in sorted(fruits360_path.rglob("Training")):
        if candidate.is_dir() and any(candidate.iterdir()):
            return candidate

    raise FileNotFoundError(
        f"Training folder not found under {fruits360_path}. "
        "Expected .../Training (kagglehub or manual extract)."
    )


def prepare_dataset(
    fruits360_path: Path,
    out_dir: Path,
    test_ratio: float = 0.2,
    seed: int = 42,
    overwrite: bool = False,
) -> None:
    training_dir = resolve_training_dir(fruits360_path)
    print(f"Using Training folder: {training_dir}")

    train_out = out_dir / "train"
    test_out = out_dir / "test"

    if overwrite and out_dir.exists():
        shutil.rmtree(out_dir)

    train_out.mkdir(parents=True, exist_ok=True)
    test_out.mkdir(parents=True, exist_ok=True)

    summary: list[tuple[str, str, int, int]] = []
    for class_name, prefix in FRUIT_SOURCES:
        src_folder = find_source_folder(training_dir, prefix)
        n_train, n_test = copy_split(
            src_folder, train_out, test_out, class_name, test_ratio, seed
        )
        summary.append((class_name, src_folder.name, n_train, n_test))
        print(f"{class_name:12} <- {src_folder.name:24}  train={n_train:4d}  test={n_test:3d}")

    print(f"\nSaved dataset to: {out_dir}")
    print(f"Classes: {len(summary)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build 20-class everyday fruit dataset from Fruits-360 Training folder."
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help=f"Download Fruits-360 via kagglehub ({KAGGLE_DATASET})",
    )
    parser.add_argument(
        "--fruits360-path",
        type=Path,
        default=None,
        help="Path to extracted Fruits-360 root (contains Training/). "
        "If omitted, use --download.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT,
        help=f"Output directory (default: {DEFAULT_OUT})",
    )
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.fruits360_path is not None:
        fruits360_path = args.fruits360_path
    elif args.download:
        fruits360_path = download_fruits360()
    else:
        parser.error("Specify --download or --fruits360-path")

    prepare_dataset(
        fruits360_path=fruits360_path,
        out_dir=args.out_dir,
        test_ratio=args.test_ratio,
        seed=args.seed,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
