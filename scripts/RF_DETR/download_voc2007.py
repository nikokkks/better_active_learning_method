#!/usr/bin/env python3
"""Download and convert PASCAL VOC 2007 into standard YOLO object detection format.

Produces:
    datasets/voc2007/
        images/{train,val,test}/
        labels/{train,val,test}/
        voc2007.yaml           (train: 2501, val: 2510, test: 4952)
        voc2007_trainval.yaml  (train: train+val = 5011, val: test = 4952)
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path

VOC_URLS = {
    "trainval": "https://github.com/ultralytics/assets/releases/download/v0.0.0/VOCtrainval_06-Nov-2007.zip",
    "test": "https://github.com/ultralytics/assets/releases/download/v0.0.0/VOCtest_06-Nov-2007.zip",
}

VOC_CLASSES = [
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor",
]


def download_file(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"[skip] Already downloaded: {dest.name}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    print(f"[download] {url} -> {dest}", flush=True)

    if shutil.which("curl"):
        subprocess.run(
            ["curl", "-fL", "-C", "-", "--progress-bar", "-o", str(tmp_dest), url],
            check=True,
        )
    else:
        def _reporthook(block_num: int, block_size: int, total_size: int) -> None:
            if total_size <= 0:
                return
            downloaded = min(block_num * block_size, total_size)
            pct = downloaded * 100.0 / total_size
            if block_num % 500 == 0 or downloaded >= total_size:
                mb_done = downloaded / (1024 * 1024)
                mb_tot = total_size / (1024 * 1024)
                print(f"  {dest.name}: {mb_done:.1f}/{mb_tot:.1f} MB ({pct:.1f}%)", flush=True)

        urllib.request.urlretrieve(url, tmp_dest, reporthook=_reporthook)

    tmp_dest.rename(dest)


def extract_zip(zip_path: Path, extract_to: Path) -> None:
    print(f"[extract] {zip_path.name} -> {extract_to}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_to)


def convert_box(size: tuple[int, int], box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """Convert VOC (xmin, xmax, ymin, ymax) to normalized YOLO (xc, yc, w, h)."""
    width, height = size
    dw = 1.0 / width
    dh = 1.0 / height
    xmin, xmax, ymin, ymax = box
    xc = ((xmin + xmax) / 2.0 - 1.0) * dw
    yc = ((ymin + ymax) / 2.0 - 1.0) * dh
    bw = (xmax - xmin) * dw
    bh = (ymax - ymin) * dh
    xc = min(max(xc, 0.0), 1.0)
    yc = min(max(yc, 0.0), 1.0)
    bw = min(max(bw, 0.0), 1.0)
    bh = min(max(bh, 0.0), 1.0)
    return xc, yc, bw, bh


def convert_xml_to_yolo(xml_path: Path, out_txt: Path, class_counts: Counter[str]) -> int:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    size_elem = root.find("size")
    assert size_elem is not None, f"Missing <size> in {xml_path}"
    w = int(size_elem.findtext("width", "0"))
    h = int(size_elem.findtext("height", "0"))

    lines: list[str] = []
    for obj in root.iter("object"):
        cls_name = obj.findtext("name")
        difficult = int(obj.findtext("difficult", "0"))
        if cls_name not in VOC_CLASSES or difficult == 1:
            continue
        cls_id = VOC_CLASSES.index(cls_name)
        bndbox = obj.find("bndbox")
        assert bndbox is not None, f"Missing <bndbox> in {xml_path}"
        xmin = float(bndbox.findtext("xmin", "0"))
        xmax = float(bndbox.findtext("xmax", "0"))
        ymin = float(bndbox.findtext("ymin", "0"))
        ymax = float(bndbox.findtext("ymax", "0"))
        xc, yc, bw, bh = convert_box((w, h), (xmin, xmax, ymin, ymax))
        if bw <= 0.0 or bh <= 0.0:
            continue
        lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        class_counts[cls_name] += 1

    out_txt.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines)


def write_yaml_configs(dataset_root: Path) -> None:
    names_block = "\n".join(f"  {i}: {name}" for i, name in enumerate(VOC_CLASSES))
    abs_root = dataset_root.resolve()

    # Standard train / val / test split
    yaml_std = f"""# PASCAL VOC 2007 (YOLO format) - Standard train / val / test splits
path: {abs_root}
train: images/train  # 2,501 images
val: images/val      # 2,510 images
test: images/test    # 4,952 images

names:
{names_block}
"""
    (dataset_root / "voc2007.yaml").write_text(yaml_std, encoding="utf-8")

    # Classic Active Learning / Benchmark split: trainval (5,011) vs test (4,952)
    yaml_trainval = f"""# PASCAL VOC 2007 (YOLO format) - Benchmark split (trainval=5,011 / test=4,952)
path: {abs_root}
train:
  - images/train  # 2,501 images
  - images/val    # 2,510 images
val: images/test  # 4,952 images

names:
{names_block}
"""
    (dataset_root / "voc2007_trainval.yaml").write_text(yaml_trainval, encoding="utf-8")


def prepare_voc2007(dataset_root: Path, keep_raw: bool = False) -> None:
    raw_dir = dataset_root / "_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    for split_key, url in VOC_URLS.items():
        zip_name = url.rsplit("/", 1)[-1]
        zip_path = raw_dir / zip_name
        download_file(url, zip_path)
        extract_zip(zip_path, raw_dir)

    voc_dir = raw_dir / "VOCdevkit" / "VOC2007"
    if not voc_dir.exists():
        raise FileNotFoundError(f"Expected VOC2007 directory at {voc_dir}")

    split_files = {
        "train": voc_dir / "ImageSets" / "Main" / "train.txt",
        "val": voc_dir / "ImageSets" / "Main" / "val.txt",
        "test": voc_dir / "ImageSets" / "Main" / "test.txt",
    }

    total_images = 0
    total_boxes = 0
    overall_counts: Counter[str] = Counter()

    for split, list_file in split_files.items():
        img_out_dir = dataset_root / "images" / split
        lbl_out_dir = dataset_root / "labels" / split
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)

        image_ids = [line.strip() for line in list_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        split_boxes = 0
        empty_labels = 0
        split_counts: Counter[str] = Counter()

        for img_id in image_ids:
            src_img = voc_dir / "JPEGImages" / f"{img_id}.jpg"
            src_xml = voc_dir / "Annotations" / f"{img_id}.xml"
            dst_img = img_out_dir / f"{img_id}.jpg"
            dst_lbl = lbl_out_dir / f"{img_id}.txt"

            shutil.copy2(src_img, dst_img)
            n_boxes = convert_xml_to_yolo(src_xml, dst_lbl, split_counts)
            split_boxes += n_boxes
            if n_boxes == 0:
                empty_labels += 1

        total_images += len(image_ids)
        total_boxes += split_boxes
        overall_counts.update(split_counts)
        print(
            f"[converted] {split:5s}: {len(image_ids):5d} images, "
            f"{split_boxes:6d} boxes (empty/background: {empty_labels})"
        )

    write_yaml_configs(dataset_root)

    if not keep_raw:
        print(f"[cleanup] Removing raw downloads/archives at {raw_dir}")
        shutil.rmtree(raw_dir)

    print("\n=== Dataset Ready ===")
    print(f"Root:         {dataset_root.resolve()}")
    print(f"Total images: {total_images}")
    print(f"Total boxes:  {total_boxes}")
    print(f"Classes:      {len(VOC_CLASSES)}")
    print("Top-5 most frequent classes:", overall_counts.most_common(5))
    print("Bottom-5 least frequent classes:", overall_counts.most_common()[-5:])


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and convert PASCAL VOC 2007 to YOLO format.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("datasets/voc2007"),
        help="Destination directory for YOLO-formatted VOC 2007 dataset (default: datasets/voc2007)",
    )
    parser.add_argument(
        "--keep-raw",
        action="store_true",
        help="Keep raw ZIP archives and VOCdevkit XML directory after conversion",
    )
    args = parser.parse_args()
    prepare_voc2007(args.out, keep_raw=args.keep_raw)


if __name__ == "__main__":
    main()
