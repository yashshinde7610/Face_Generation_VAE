import os
import random
import pickle
from PIL import Image
import numpy as np
import tqdm

# ================= USER SETTINGS =================
# Folder where your extracted images are located
# Example: if you have C:\Users\Yash Shinde\VAE\VAE-master\img_align_celeba\000001.jpg
# then set this:
IMAGE_FOLDER = r"C:\Users\Yash Shinde\VAE\VAE-master\data\celeba\img_align_celeba\img_align_celeba"


TARGET_SIZE = 64        # resize to 64x64
TOTAL_IMAGES = 35000    # limit dataset to 35k
FOLDS = 5               # 5 folds -> each ≈7k images
# =================================================

# Known corrupted files (same list as original)
CORRUPTED = {
    '195995.jpg','131065.jpg','118355.jpg','080480.jpg','039459.jpg',
    '153323.jpg','011793.jpg','156817.jpg','121050.jpg','198603.jpg',
    '041897.jpg','131899.jpg','048286.jpg','179577.jpg','024184.jpg',
    '016530.jpg'
}


def center_crop_and_resize_pil(img, crop_h=128, crop_w=None, resize_w=64):
    """Crop the center area and resize to desired output size."""
    if crop_w is None:
        crop_w = crop_h
    w, h = img.size
    top = int(round((h - crop_h) / 2.0)) + 15
    left = int(round((w - crop_w) / 2.0))
    top = max(0, min(h - crop_h, top))
    left = max(0, min(w - crop_w, left))
    cropped = img.crop((left, top, left + crop_w, top + crop_h))
    resized = cropped.resize((resize_w, resize_w), Image.BILINEAR)
    return resized


def main():
    if not os.path.exists(IMAGE_FOLDER):
        print(f"❌ Folder not found: {IMAGE_FOLDER}")
        print("Please extract the CelebA dataset here first.")
        return

    # Gather all .jpg files
    names = [f for f in os.listdir(IMAGE_FOLDER) if f.lower().endswith(".jpg")]
    names = [n for n in names if n not in CORRUPTED]
    random.shuffle(names)

    # Limit to 35k
    names = names[:TOTAL_IMAGES]
    print(f"✅ Found {len(names)} usable images in '{IMAGE_FOLDER}'")

    count_per_fold = len(names) // FOLDS
    print(f"Splitting into {FOLDS} folds ({count_per_fold} images each)")

    i = 0
    im = 0
    images = []

    for fname in tqdm.tqdm(names, desc="Processing CelebA"):
        path = os.path.join(IMAGE_FOLDER, fname)
        try:
            img = Image.open(path).convert("RGB")
        except Exception as e:
            print(f"⚠️ Skipping {fname}: {e}")
            continue

        img = center_crop_and_resize_pil(img, crop_h=128, crop_w=128, resize_w=TARGET_SIZE)
        arr = np.asarray(img, dtype=np.uint8)
        images.append(arr)
        im += 1

        # Save fold
        if im == count_per_fold:
            outname = f"data_fold_{i}.pkl"
            with open(outname, "wb") as f:
                pickle.dump(images, f)
            print(f"✅ Saved {outname} ({len(images)} images)")
            i += 1
            im = 0
            images = []

        if i >= FOLDS:
            break

    print("🎉 All folds created successfully!")
    print("Files:", [f"data_fold_{j}.pkl" for j in range(FOLDS)])


if __name__ == "__main__":
    main()
