# -*- coding: utf-8 -*-
"""
Extracts data/LOLv1.zip and automatically organizes it into the exact directory
layout expected by Options/Multinex_LOL-v1.yaml and Options/MultinexPlus_LOL-v1.yaml:
  data/LOLv1/Train/input   (485 low-light images)
  data/LOLv1/Train/target  (485 normal-light images)
  data/LOLv1/Test/input    (15 low-light images)
  data/LOLv1/Test/target   (15 normal-light images)
"""
import os
import shutil
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
ZIP_PATH = os.path.join(DATA_DIR, "LOLv1.zip")
TEMP_EXTRACT = os.path.join(DATA_DIR, "_lolv1_tmp")
FINAL_DIR = os.path.join(DATA_DIR, "LOLv1")


def count_imgs(folder: str) -> int:
    if not os.path.isdir(folder):
        return 0
    return sum(1 for f in os.listdir(folder) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')))


def find_pair_dirs(base: str):
    """Locate train (485) and test (15) low/high folder pairs regardless of zip nesting."""
    train_low = train_high = test_low = test_high = None
    for dirpath, dirnames, _ in os.walk(base):
        norm = dirpath.replace("\\", "/").lower()
        n = count_imgs(dirpath)
        if n == 485:
            if norm.endswith("/low") or norm.endswith("/input"):
                train_low = dirpath
            elif norm.endswith("/high") or norm.endswith("/target") or norm.endswith("/normal"):
                train_high = dirpath
        elif n == 15:
            if norm.endswith("/low") or norm.endswith("/input"):
                test_low = dirpath
            elif norm.endswith("/high") or norm.endswith("/target") or norm.endswith("/normal"):
                test_high = dirpath
    return train_low, train_high, test_low, test_high


def move_all_images(src: str, dst: str):
    os.makedirs(dst, exist_ok=True)
    for fname in os.listdir(src):
        if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
            shutil.move(os.path.join(src, fname), os.path.join(dst, fname))


def main():
    if not os.path.isfile(ZIP_PATH):
        raise FileNotFoundError(f"Missing {ZIP_PATH}")

    if os.path.exists(TEMP_EXTRACT):
        shutil.rmtree(TEMP_EXTRACT)

    print(f"Extracting {ZIP_PATH} ...")
    with zipfile.ZipFile(ZIP_PATH, 'r') as zf:
        zf.extractall(TEMP_EXTRACT)

    t_low, t_high, v_low, v_high = find_pair_dirs(TEMP_EXTRACT)
    if not all([t_low, t_high, v_low, v_high]):
        raise RuntimeError(f"Could not auto-detect 485/15 splits: {(t_low, t_high, v_low, v_high)}")

    print("Organizing into data/LOLv1/{Train,Test}/{input,target} ...")
    move_all_images(t_low, os.path.join(FINAL_DIR, "Train", "input"))
    move_all_images(t_high, os.path.join(FINAL_DIR, "Train", "target"))
    move_all_images(v_low, os.path.join(FINAL_DIR, "Test", "input"))
    move_all_images(v_high, os.path.join(FINAL_DIR, "Test", "target"))

    shutil.rmtree(TEMP_EXTRACT, ignore_errors=True)
    os.remove(ZIP_PATH)  # Remove zip archive after clean extraction to save disk space

    print(f"Done! Verified image counts:")
    print(f"  - Train/input  : {count_imgs(os.path.join(FINAL_DIR, 'Train', 'input'))}")
    print(f"  - Train/target : {count_imgs(os.path.join(FINAL_DIR, 'Train', 'target'))}")
    print(f"  - Test/input   : {count_imgs(os.path.join(FINAL_DIR, 'Test', 'input'))}")
    print(f"  - Test/target  : {count_imgs(os.path.join(FINAL_DIR, 'Test', 'target'))}")


if __name__ == "__main__":
    main()
