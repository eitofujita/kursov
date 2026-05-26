"""learn/pictures/ の画像を推論用サイズ（中央クロップ → リサイズ）に圧縮する。"""

import argparse
import shutil
import sys
from pathlib import Path

from PIL import Image

LEARN_DIR = Path(__file__).resolve().parents[1]
if str(LEARN_DIR) not in sys.path:
    sys.path.insert(0, str(LEARN_DIR))

from image_transform import IMAGE_SUFFIXES, load_image, preprocess_for_inference
from models.image_cnn import load_fruit_cnn

DEFAULT_PICTURES_DIR = LEARN_DIR / "pictures"
CHECKPOINT_PATH = LEARN_DIR / "models" / "fruit_cnn.pth"


def resolve_image_size(explicit: int | None) -> int:
    if explicit is not None:
        return explicit
    if CHECKPOINT_PATH.exists():
        _, size = load_fruit_cnn(CHECKPOINT_PATH)
        return size
    from image_transform import IMAGE_SIZE

    return IMAGE_SIZE


def compress_pictures(
    pictures_dir: Path,
    image_size: int,
    backup: bool,
    output_dir: Path | None,
) -> None:
    if not pictures_dir.is_dir():
        raise FileNotFoundError(f"Pictures directory not found: {pictures_dir}")

    images = sorted(
        p for p in pictures_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )
    if not images:
        raise FileNotFoundError(f"No images found in {pictures_dir}")

    backup_dir = pictures_dir / "original"
    target_dir = output_dir or pictures_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    for src in images:
        if backup and output_dir is None and not backup_dir.exists():
            backup_dir.mkdir(parents=True, exist_ok=True)

        img = load_image(src)
        processed = preprocess_for_inference(img, size=image_size)

        if backup and output_dir is None and not (backup_dir / src.name).exists():
            shutil.copy2(src, backup_dir / src.name)

        dst = target_dir / f"{src.stem}.jpg"
        processed.save(dst, format="JPEG", quality=90, optimize=True)

        if output_dir is None and dst != src and src.exists():
            src.unlink()

        orig_kb = src.stat().st_size / 1024 if src.exists() else 0
        new_kb = dst.stat().st_size / 1024
        print(
            f"{src.name:20} {img.size[0]}x{img.size[1]} -> {dst.name} "
            f"{image_size}x{image_size} ({new_kb:.1f} KB)"
            + (f"  backup: {backup_dir / src.name}" if backup and output_dir is None else "")
        )

    print(f"\nSaved to: {target_dir}")
    if backup and output_dir is None:
        print(f"Originals: {backup_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compress pictures to model inference size (center crop + resize)."
    )
    parser.add_argument(
        "--pictures-dir",
        type=Path,
        default=DEFAULT_PICTURES_DIR,
        help=f"Input directory (default: {DEFAULT_PICTURES_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: overwrite pictures-dir)",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=None,
        help="Output size in pixels (default: checkpoint input_shape or IMAGE_SIZE)",
    )
    parser.add_argument(
        "--no-backup",
        action="store_true",
        help="Do not backup originals to pictures/original/",
    )
    args = parser.parse_args()

    image_size = resolve_image_size(args.size)
    print(f"Using inference size: {image_size}x{image_size}\n")
    compress_pictures(
        pictures_dir=args.pictures_dir,
        image_size=image_size,
        backup=not args.no_backup,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
