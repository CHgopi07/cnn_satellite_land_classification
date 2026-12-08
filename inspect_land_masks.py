"""Smart Land Classification - Comprehensive Paired Image & RGB Mask Inspector.

Inspects a land-cover dataset structured around paired image and mask folders
(such as train_image/train_mask, test_image/test_mask, and pixel_based_mask),
verifies filename pairing and image dimensions across splits, maps RGB mask
colors to land classes, detects unmapped or noisy pixel colors, computes
per-class pixel coverage and class-presence metrics, exports a JSON summary
report, and generates side-by-side comparison previews.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps

VALID_EXTENSIONS: Tuple[str, ...] = (
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
)

IGNORED_NAMES = {"__macosx", ".ds_store", "thumbs.db"}

# Exact RGB color mapping from the dataset specification:
# class_id -> (class_name, (R, G, B))
CLASS_COLOR_MAP: Dict[int, Tuple[str, Tuple[int, int, int]]] = {
    0: ("urban", (0, 255, 255)),
    1: ("water", (0, 0, 255)),
    2: ("forest", (0, 255, 0)),
    3: ("argiculture", (255, 255, 0)),
    4: ("road", (255, 0, 255)),
}

RGB_TO_CLASS_ID: Dict[Tuple[int, int, int], int] = {
    rgb: class_id for class_id, (_, rgb) in CLASS_COLOR_MAP.items()
}


@dataclass
class SplitVerificationSummary:
    """Summary metrics for image-to-mask pairing and dimension checks."""

    split_name: str
    image_folder: str
    mask_folder: str
    total_images: int
    total_masks: int
    matched_pairs: int
    missing_masks: int
    extra_masks: int
    dimension_checked_count: int
    size_mismatches: int
    unreadable_pairs: int
    valid_pairs_count: int


@dataclass
class MaskColorReport:
    """Summary metrics for RGB mask pixel mapping and class coverage."""

    split_name: str
    masks_inspected: int
    total_pixels: int
    mapped_pixels: int
    unmapped_pixels: int
    unique_unmapped_colors: int
    per_class_pixels: Dict[str, int]
    per_class_pixel_percent: Dict[str, float]
    per_class_mask_presence: Dict[str, int]
    top_unmapped_colors: List[Dict[str, object]]


def is_valid_image_file(file_path: Path) -> bool:
    """Return True if file_path is a non-hidden file with a supported image extension."""
    name = file_path.name
    lower_name = name.lower()
    if name.startswith("._") or name.startswith(".") or lower_name in IGNORED_NAMES:
        return False
    return file_path.is_file() and lower_name.endswith(VALID_EXTENSIONS)


def is_ignored_entry(entry_name: str) -> bool:
    """Return True if a file or directory name represents system/archive metadata."""
    lower = entry_name.lower()
    return entry_name.startswith(".") or entry_name.startswith("._") or lower in IGNORED_NAMES


def collect_files_by_stem(folder: Path) -> Dict[str, Path]:
    """Map relative filename stems (without extension) to image file paths."""
    stem_to_path: Dict[str, Path] = {}
    if not folder.exists() or not folder.is_dir():
        return stem_to_path

    for root_str, _, filenames in os.walk(folder):
        root_path = Path(root_str)
        for fname in sorted(filenames):
            candidate = root_path / fname
            if is_valid_image_file(candidate):
                rel_stem = str(candidate.relative_to(folder).with_suffix("")).replace("\\", "/")
                stem_to_path[rel_stem] = candidate

    return stem_to_path


def inspect_dataset_layout(dataset_dir: Path) -> Dict[str, int]:
    """Print top-level entries inside dataset_dir and return image counts per folder."""
    folder_counts: Dict[str, int] = {}
    print(f"\n==========================================")
    print(f"DATASET LAYOUT INSPECTION: '{dataset_dir}'")
    print(f"==========================================")

    if not dataset_dir.exists():
        print(f"[ERROR] Dataset directory '{dataset_dir}' does not exist.")
        return folder_counts

    entries = sorted(dataset_dir.iterdir(), key=lambda p: p.name.lower())
    visible_entries = [p for p in entries if not is_ignored_entry(p.name)]

    if not visible_entries:
        print("[WARN] No non-hidden entries found in dataset directory.")
        return folder_counts

    for idx, entry in enumerate(visible_entries, start=1):
        if entry.is_dir():
            img_total = sum(
                1
                for r_str, _, fnames in os.walk(entry)
                for fn in fnames
                if is_valid_image_file(Path(r_str) / fn)
            )
            folder_counts[entry.name] = img_total
            print(f"  {idx:02d}. [DIR ] {entry.name:<22} -> {img_total:7,d} image(s)")
        else:
            size_kb = entry.stat().st_size / 1024.0
            print(f"  {idx:02d}. [FILE] {entry.name:<22} -> {size_kb:9.1f} KB")

    return folder_counts


def verify_paired_split(
    image_dir: Path,
    mask_dir: Path,
    split_name: str,
    max_dimension_check: int = 1000,
) -> Tuple[List[Tuple[str, Path, Path]], SplitVerificationSummary]:
    """Verify filename pairing, file readability, and image/mask dimensions for a split."""
    print(f"\n--- Split Pairing & Integrity Check [{split_name.upper()}] ---")
    print(f"  Images dir : '{image_dir}'")
    print(f"  Masks dir  : '{mask_dir}'")

    img_map = collect_files_by_stem(image_dir)
    mask_map = collect_files_by_stem(mask_dir)

    img_stems = set(img_map.keys())
    mask_stems = set(mask_map.keys())

    matched_stems = sorted(img_stems & mask_stems)
    missing_masks = sorted(img_stems - mask_stems)
    extra_masks = sorted(mask_stems - img_stems)

    print(f"  Images found          : {len(img_stems):,}")
    print(f"  Masks found           : {len(mask_stems):,}")
    print(f"  Matched stems         : {len(matched_stems):,}")
    print(f"  Images missing mask   : {len(missing_masks):,}")
    print(f"  Extra masks w/o image : {len(extra_masks):,}")

    for stem in missing_masks[:5]:
        print(f"    [MISSING MASK] '{stem}'")
    if len(missing_masks) > 5:
        print(f"    ... {len(missing_masks) - 5:,} more missing mask(s) omitted.")

    for stem in extra_masks[:5]:
        print(f"    [EXTRA MASK]   '{stem}'")
    if len(extra_masks) > 5:
        print(f"    ... {len(extra_masks) - 5:,} more extra mask(s) omitted.")

    valid_pairs: List[Tuple[str, Path, Path]] = []
    size_mismatches: List[Tuple[str, Tuple[int, int], Tuple[int, int]]] = []
    unreadable_pairs: List[Tuple[str, str]] = []
    image_resolutions: Counter[Tuple[int, int]] = Counter()

    check_limit = min(len(matched_stems), max_dimension_check)
    for stem in matched_stems[:check_limit]:
        img_path = img_map[stem]
        mask_path = mask_map[stem]
        try:
            with Image.open(img_path) as im_verify:
                im_verify.verify()
            with Image.open(mask_path) as mk_verify:
                mk_verify.verify()

            with Image.open(img_path) as im_open, Image.open(mask_path) as mk_open:
                img_size = im_open.size  # (width, height)
                mask_size = mk_open.size
                image_resolutions[img_size] += 1

                if img_size != mask_size:
                    size_mismatches.append((stem, img_size, mask_size))
                else:
                    valid_pairs.append((stem, img_path, mask_path))
        except Exception as exc:
            unreadable_pairs.append((stem, str(exc)))

    for stem in matched_stems[check_limit:]:
        valid_pairs.append((stem, img_map[stem], mask_map[stem]))

    print(f"  Dimension/integrity checked : {check_limit:,} pair(s)")
    print(f"  Size mismatches             : {len(size_mismatches):,}")
    for stem, i_sz, m_sz in size_mismatches[:5]:
        print(f"    [SIZE MISMATCH] '{stem}': image={i_sz}, mask={m_sz}")

    print(f"  Unreadable pairs            : {len(unreadable_pairs):,}")
    for stem, err in unreadable_pairs[:5]:
        print(f"    [READ ERROR]    '{stem}': {err}")

    if image_resolutions:
        print("  Most common image dimensions (W x H):")
        for (w, h), freq in image_resolutions.most_common(5):
            print(f"    - {w} x {h} px: {freq:,} image(s)")

    summary = SplitVerificationSummary(
        split_name=split_name,
        image_folder=str(image_dir),
        mask_folder=str(mask_dir),
        total_images=len(img_stems),
        total_masks=len(mask_stems),
        matched_pairs=len(matched_stems),
        missing_masks=len(missing_masks),
        extra_masks=len(extra_masks),
        dimension_checked_count=check_limit,
        size_mismatches=len(size_mismatches),
        unreadable_pairs=len(unreadable_pairs),
        valid_pairs_count=len(valid_pairs),
    )
    return valid_pairs, summary


def analyze_rgb_masks(
    pairs: List[Tuple[str, Path, Path]],
    split_name: str,
    max_masks: int = 500,
) -> MaskColorReport:
    """Analyze RGB mask values, map pixels to land classes, and report unmapped colors."""
    print(f"\n--- RGB Mask Class & Pixel Analysis [{split_name.upper()}] (up to {max_masks:,} masks) ---")
    class_pixel_counts: Counter[int] = Counter()
    unmapped_color_counts: Counter[Tuple[int, int, int]] = Counter()
    class_mask_presence: Dict[int, int] = defaultdict(int)
    inspected_masks = 0

    for _, _, mask_path in pairs[:max_masks]:
        try:
            with Image.open(mask_path) as mk:
                rgb_array = np.asarray(mk.convert("RGB"), dtype=np.uint8)
        except Exception as exc:
            print(f"  [WARN] Skipping unreadable mask '{mask_path}': {exc}")
            continue

        inspected_masks += 1
        flat_pixels = rgb_array.reshape(-1, 3)
        unique_colors, counts = np.unique(flat_pixels, axis=0, return_counts=True)

        classes_seen_in_mask = set()
        for triplet, cnt in zip(unique_colors, counts):
            rgb_tuple = (int(triplet[0]), int(triplet[1]), int(triplet[2]))
            count_val = int(cnt)
            if rgb_tuple in RGB_TO_CLASS_ID:
                cls_id = RGB_TO_CLASS_ID[rgb_tuple]
                class_pixel_counts[cls_id] += count_val
                classes_seen_in_mask.add(cls_id)
            else:
                unmapped_color_counts[rgb_tuple] += count_val

        for cls_id in classes_seen_in_mask:
            class_mask_presence[cls_id] += 1

    mapped_total = sum(class_pixel_counts.values())
    unmapped_total = sum(unmapped_color_counts.values())
    grand_total = mapped_total + unmapped_total

    print(f"  Masks analyzed        : {inspected_masks:,}")
    print(f"  Total pixels analyzed : {grand_total:,}")
    print(f"  Mapped pixels         : {mapped_total:,}")
    print(f"  Unmapped pixels       : {unmapped_total:,}")

    per_class_pixels: Dict[str, int] = {}
    per_class_pct: Dict[str, float] = {}
    per_class_presence: Dict[str, int] = {}

    print("\n  Class Distribution Table:")
    print(f"  {'ID':<3} | {'Class Name':<12} | {'RGB':<15} | {'Pixels':>13} | {'Share':>7} | {'Masks Present':>13}")
    print("  " + "-" * 78)

    for cls_id, (cls_name, rgb) in CLASS_COLOR_MAP.items():
        px_count = int(class_pixel_counts.get(cls_id, 0))
        pct_val = round((px_count / grand_total * 100.0), 4) if grand_total > 0 else 0.0
        masks_with_cls = int(class_mask_presence.get(cls_id, 0))

        per_class_pixels[cls_name] = px_count
        per_class_pct[cls_name] = pct_val
        per_class_presence[cls_name] = masks_with_cls

        print(
            f"  {cls_id:<3} | {cls_name:<12} | {str(rgb):<15} | "
            f"{px_count:13,d} | {pct_val:6.2f}% | {masks_with_cls:13,d}"
        )

    top_unmapped_list: List[Dict[str, object]] = []
    if unmapped_color_counts:
        print("\n  Top Unmapped RGB Colors Detected:")
        for rgb_val, cnt in unmapped_color_counts.most_common(10):
            pct_val = (cnt / grand_total * 100.0) if grand_total > 0 else 0.0
            print(f"    RGB {str(rgb_val):<15} -> {cnt:13,d} px ({pct_val:6.2f}%)")
            top_unmapped_list.append({
                "rgb": list(rgb_val),
                "pixels": int(cnt),
                "percent": round(pct_val, 4),
            })
    else:
        print("\n  [OK] All inspected mask pixels match the 5 defined RGB class colors.")

    return MaskColorReport(
        split_name=split_name,
        masks_inspected=inspected_masks,
        total_pixels=grand_total,
        mapped_pixels=mapped_total,
        unmapped_pixels=unmapped_total,
        unique_unmapped_colors=len(unmapped_color_counts),
        per_class_pixels=per_class_pixels,
        per_class_pixel_percent=per_class_pct,
        per_class_mask_presence=per_class_presence,
        top_unmapped_colors=top_unmapped_list,
    )


def generate_comparison_previews(
    pairs: List[Tuple[str, Path, Path]],
    split_name: str,
    output_dir: Path,
    num_samples: int = 4,
    alpha: float = 0.45,
    seed: int = 42,
    show_plot: bool = False,
) -> List[Path]:
    """Generate and save 3-panel previews: Input Image | RGB Mask | Blended Overlay."""
    saved_paths: List[Path] = []
    if not pairs:
        print(f"\n[SKIP] No valid pairs available to generate previews for '{split_name}'.")
        return saved_paths

    rng = np.random.default_rng(seed=seed)
    count = min(num_samples, len(pairs))
    chosen_indices = rng.choice(len(pairs), size=count, replace=False)

    split_out_dir = output_dir / split_name.lower()
    split_out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n--- Generating {count} Preview(s) [{split_name.upper()}] -> '{split_out_dir}' ---")

    for idx, raw_idx in enumerate(chosen_indices, start=1):
        stem, img_path, mask_path = pairs[int(raw_idx)]
        try:
            with Image.open(img_path) as im_src, Image.open(mask_path) as mk_src:
                im_rgb = np.asarray(ImageOps.exif_transpose(im_src).convert("RGB"), dtype=np.uint8)
                mk_rgb = np.asarray(ImageOps.exif_transpose(mk_src).convert("RGB"), dtype=np.uint8)

            if im_rgb.shape[:2] != mk_rgb.shape[:2]:
                mk_resized = Image.fromarray(mk_rgb).resize(
                    (im_rgb.shape[1], im_rgb.shape[0]),
                    resample=Image.Resampling.NEAREST,
                )
                mk_rgb = np.asarray(mk_resized, dtype=np.uint8)

            blended = np.clip(
                (1.0 - alpha) * im_rgb.astype(np.float32) + alpha * mk_rgb.astype(np.float32),
                0.0,
                255.0,
            ).astype(np.uint8)

            fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
            axes[0].imshow(im_rgb)
            axes[0].set_title(f"Image: {stem}", fontsize=10, fontweight="bold")
            axes[0].axis("off")

            axes[1].imshow(mk_rgb)
            axes[1].set_title("Ground-Truth RGB Mask", fontsize=10, fontweight="bold")
            axes[1].axis("off")

            axes[2].imshow(blended)
            axes[2].set_title(f"Overlay (alpha={alpha:.2f})", fontsize=10, fontweight="bold")
            axes[2].axis("off")

            plt.tight_layout()
            safe_stem = stem.replace("/", "_").replace("\\", "_")
            out_file = split_out_dir / f"{split_name.lower()}_{idx:02d}_{safe_stem}.png"
            plt.savefig(out_file, dpi=150, bbox_inches="tight")
            saved_paths.append(out_file)
            print(f"  Saved preview: '{out_file}'")

            if show_plot:
                plt.show()
            else:
                plt.close(fig)
        except Exception as exc:
            print(f"  [ERROR] Preview generation failed for '{stem}': {exc}")

    return saved_paths


def save_json_report(
    report_path: Path,
    dataset_dir: Path,
    layout_counts: Dict[str, int],
    summaries: List[SplitVerificationSummary],
    mask_reports: List[MaskColorReport],
    preview_files: List[Path],
) -> None:
    """Export a structured JSON summary of the dataset inspection run."""
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_dir": str(dataset_dir),
        "class_color_map": {
            str(cls_id): {"name": name, "rgb": list(rgb)}
            for cls_id, (name, rgb) in CLASS_COLOR_MAP.items()
        },
        "layout_image_counts": layout_counts,
        "split_summaries": [asdict(s) for s in summaries],
        "mask_color_reports": [asdict(m) for m in mask_reports],
        "saved_previews": [str(p) for p in preview_files],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved JSON inspection report to '{report_path}'.")


def parse_args() -> argparse.Namespace:
    """Parse command-line options for paired land-classification dataset inspection."""
    parser = argparse.ArgumentParser(
        description="Inspect paired land-cover images and RGB segmentation masks."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("dataset"),
        help="Root directory containing train_image, train_mask, test_image, test_mask.",
    )
    parser.add_argument(
        "--train-images",
        type=Path,
        default=None,
        help="Optional override path to training images directory.",
    )
    parser.add_argument(
        "--train-masks",
        type=Path,
        default=None,
        help="Optional override path to training masks directory.",
    )
    parser.add_argument(
        "--test-images",
        type=Path,
        default=None,
        help="Optional override path to testing images directory.",
    )
    parser.add_argument(
        "--test-masks",
        type=Path,
        default=None,
        help="Optional override path to testing masks directory.",
    )
    parser.add_argument(
        "--max-dim-check",
        type=int,
        default=1000,
        help="Maximum number of matched pairs checked for exact dimensions and readability.",
    )
    parser.add_argument(
        "--max-masks",
        type=int,
        default=500,
        help="Maximum number of masks scanned for RGB class/pixel statistics.",
    )
    parser.add_argument(
        "--num-previews",
        type=int,
        default=4,
        help="Number of side-by-side comparison previews to generate per split.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.45,
        help="Overlay blending weight for RGB masks on top of input images.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for preview selection.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/previews"),
        help="Directory for saved side-by-side preview figures.",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=Path("outputs/inspection_report.json"),
        help="Output path for the JSON inspection summary report.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display matplotlib preview windows interactively.",
    )
    return parser.parse_args()


def main() -> None:
    """Execute full paired dataset and RGB mask inspection workflow."""
    args = parse_args()

    layout_counts = inspect_dataset_layout(args.dataset_dir)

    train_img_dir = args.train_images or (args.dataset_dir / "train_image")
    train_mask_dir = args.train_masks or (args.dataset_dir / "train_mask")
    test_img_dir = args.test_images or (args.dataset_dir / "test_image")
    test_mask_dir = args.test_masks or (args.dataset_dir / "test_mask")

    train_pairs, train_summary = verify_paired_split(
        image_dir=train_img_dir,
        mask_dir=train_mask_dir,
        split_name="train",
        max_dimension_check=args.max_dim_check,
    )
    test_pairs, test_summary = verify_paired_split(
        image_dir=test_img_dir,
        mask_dir=test_mask_dir,
        split_name="test",
        max_dimension_check=args.max_dim_check,
    )

    train_mask_report = analyze_rgb_masks(
        pairs=train_pairs,
        split_name="train",
        max_masks=args.max_masks,
    )

    all_previews: List[Path] = []
    all_previews.extend(
        generate_comparison_previews(
            pairs=train_pairs,
            split_name="train",
            output_dir=args.output_dir,
            num_samples=args.num_previews,
            alpha=args.alpha,
            seed=args.seed,
            show_plot=args.show,
        )
    )
    all_previews.extend(
        generate_comparison_previews(
            pairs=test_pairs,
            split_name="test",
            output_dir=args.output_dir,
            num_samples=min(args.num_previews, 2),
            alpha=args.alpha,
            seed=args.seed + 1,
            show_plot=args.show,
        )
    )

    save_json_report(
        report_path=args.report_out,
        dataset_dir=args.dataset_dir,
        layout_counts=layout_counts,
        summaries=[train_summary, test_summary],
        mask_reports=[train_mask_report],
        preview_files=all_previews,
    )

    print("\n==========================================")
    print("FINAL INSPECTION SUMMARY")
    print(f"  Valid train pairs : {len(train_pairs):,}")
    print(f"  Valid test pairs  : {len(test_pairs):,}")
    print(f"  Previews saved    : {len(all_previews):,}")
    print(f"  JSON report       : '{args.report_out}'")
    print("==========================================")


if __name__ == "__main__":
    main()
