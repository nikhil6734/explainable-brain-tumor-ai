"""Download and unpack public Brain MRI datasets for classification and segmentation."""

import argparse
from io import BytesIO
from pathlib import Path
import shutil
import zipfile

from huggingface_hub import HfApi, snapshot_download
import h5py
import numpy as np
import pandas as pd
from PIL import Image
import requests

from backend.config import PROJECT_ROOT


CLASS_LABELS = {
    0: "glioma",
    1: "meningioma",
    2: "notumor",
    3: "pituitary",
}

FIGSHARE_MAT_URLS = {
    1: "https://ndownloader.figshare.com/files/3381290",  # brainTumorDataPublic_1-766.zip
    2: "https://ndownloader.figshare.com/files/3381296",  # brainTumorDataPublic_767-1532.zip
    3: "https://ndownloader.figshare.com/files/3381293",  # brainTumorDataPublic_1533-2298.zip
    4: "https://ndownloader.figshare.com/files/3381302",  # brainTumorDataPublic_2299-3064.zip
}

FIGSHARE_LABEL_MAP = {
    1: "meningioma",
    2: "glioma",
    3: "pituitary",
}


def prepare_classification_dataset(output_dir: Path, clean: bool = False) -> None:
    """Download Cayanaaa/BrainTumorDatasets (multiclass) parquet files and extract JPEGs."""
    if clean and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    tree = list(
        api.list_repo_tree(
            "Cayanaaa/BrainTumorDatasets",
            repo_type="dataset",
            path_in_repo="multiclass",
        )
    )
    parquet_files = [item.path for item in tree if item.path.endswith(".parquet")]
    if not parquet_files:
        raise RuntimeError("No multiclass parquet files found in Cayanaaa/BrainTumorDatasets.")

    cache_dir = output_dir / "_hf_parquet"
    snapshot_download(
        repo_id="Cayanaaa/BrainTumorDatasets",
        repo_type="dataset",
        local_dir=str(cache_dir),
        allow_patterns=parquet_files,
    )

    counts = {"Training": 0, "Testing": 0}
    for rel_path in sorted(parquet_files):
        pq_path = cache_dir / rel_path
        split_folder = "Training" if "train" in pq_path.name.lower() else "Testing"
        df = pd.read_parquet(pq_path)

        for idx, row in df.iterrows():
            label_id = int(row["label"])
            class_name = CLASS_LABELS[label_id]
            img_info = row["image"]
            img_bytes = img_info["bytes"] if isinstance(img_info, dict) else img_info

            target_dir = output_dir / split_folder / class_name
            target_dir.mkdir(parents=True, exist_ok=True)
            img_name = f"{split_folder.lower()}_{class_name}_{counts[split_folder]:05d}.jpg"
            with Image.open(BytesIO(img_bytes)) as img:
                img.convert("RGB").save(target_dir / img_name, format="JPEG", quality=95)
            counts[split_folder] += 1

    shutil.rmtree(cache_dir, ignore_errors=True)
    print(f"Prepared classification dataset at {output_dir}: {counts}")


def prepare_figshare_segmentation_dataset(
    output_dir: Path,
    parts: tuple[int, ...] = (1,),
) -> None:
    """Download Jun Cheng Figshare .mat zips and extract aligned 2D MRI slices + binary tumor masks."""
    images_dir = output_dir / "images"
    masks_dir = output_dir / "masks"
    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    metadata_rows = []
    for part in parts:
        if part not in FIGSHARE_MAT_URLS:
            raise ValueError(f"Invalid Figshare part {part}; choose from 1..4.")
        url = FIGSHARE_MAT_URLS[part]
        zip_path = output_dir / f"figshare_part_{part}.zip"
        if not zip_path.exists():
            print(f"Downloading Figshare part {part} from {url} ...")
            with requests.get(url, stream=True, timeout=120) as resp:
                resp.raise_for_status()
                with open(zip_path, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)

        with zipfile.ZipFile(zip_path, "r") as zf:
            mat_members = [m for m in zf.namelist() if m.endswith(".mat")]
            for member in mat_members:
                mat_bytes = zf.read(member)
                stem = Path(member).stem
                with h5py.File(BytesIO(mat_bytes), "r") as hf:
                    cjdata = hf["cjdata"]
                    label_val = int(np.array(cjdata["label"]).squeeze())
                    pid_arr = np.array(cjdata["PID"]).squeeze()
                    pid = "".join(chr(int(c)) for c in np.atleast_1d(pid_arr) if int(c) != 0)
                    img_arr = np.array(cjdata["image"], dtype=np.float32)
                    mask_arr = np.array(cjdata["tumorMask"], dtype=np.uint8)

                # Normalize intensity to uint8 [0, 255]
                img_min, img_max = float(img_arr.min()), float(img_arr.max())
                if img_max > img_min:
                    img_u8 = ((img_arr - img_min) / (img_max - img_min) * 255.0).astype(np.uint8)
                else:
                    img_u8 = np.zeros_like(img_arr, dtype=np.uint8)
                mask_u8 = (mask_arr > 0).astype(np.uint8) * 255

                img_name = f"figshare_{stem}.png"
                Image.fromarray(img_u8, mode="L").save(images_dir / img_name)
                Image.fromarray(mask_u8, mode="L").save(masks_dir / img_name)
                metadata_rows.append(
                    {
                        "filename": img_name,
                        "patient_id": pid,
                        "tumor_type": FIGSHARE_LABEL_MAP.get(label_val, str(label_val)),
                        "tumor_pixels": int((mask_u8 > 0).sum()),
                    }
                )

    meta_df = pd.DataFrame(metadata_rows)
    meta_df.to_csv(output_dir / "metadata.csv", index=False)
    print(f"Prepared segmentation dataset at {output_dir}: {len(meta_df)} image-mask pairs.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and prepare Brain MRI datasets.")
    parser.add_argument(
        "--task",
        type=str,
        choices=("classification", "segmentation", "all"),
        default="classification",
    )
    parser.add_argument("--clean", action="store_true")
    parser.add_argument(
        "--figshare-parts",
        type=int,
        nargs="+",
        default=[1, 2],
        help="Figshare zip parts (1..4) to download for segmentation.",
    )
    args = parser.parse_args()

    if args.task in ("classification", "all"):
        prepare_classification_dataset(
            PROJECT_ROOT / "data" / "raw" / "classification",
            clean=args.clean,
        )
    if args.task in ("segmentation", "all"):
        prepare_figshare_segmentation_dataset(
            PROJECT_ROOT / "data" / "raw" / "segmentation",
            parts=tuple(args.figshare_parts),
        )


if __name__ == "__main__":
    main()
