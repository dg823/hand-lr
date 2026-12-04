"""데이터를 left/right 폴더로 정리하고 train/val/test로 나눈다.

준비물
  data/HandInfo.csv
  data/Hands.zip 또는 압축을 푼 data/Hands/

결과
  data/split/11k/train|val|test/left|right/*.jpg   사람(id) 단위로 70/15/15
  data/split/mine/train|test/left|right/*.jpg      직접 촬영, 찍은 사람·날짜 단위
  data/split/split_ids.csv                         11k 피험자 id가 어느 쪽에 들어갔는지

실행
  python scripts/prepare_data.py
  python scripts/prepare_data.py --no-accessories   # 실험 6: 액세서리 없는 사진만
"""
import argparse
import csv
import random
import shutil
import zipfile
from collections import Counter
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def save_small(src, dst, size):
    """짧은 변을 size로 줄여 저장한다. 학습 때 Resize(256)을 하므로 미리 줄여 두면 빠르다."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    if size and min(im.size) > size:
        scale = size / min(im.size)
        im = im.resize((round(im.width * scale), round(im.height * scale)), Image.BICUBIC)
    im.save(dst, quality=92)


def find_hands_dir():
    for d in [DATA / "Hands", DATA / "Hands" / "Hands"]:
        if d.is_dir() and any(d.glob("*.jpg")):
            return d
    zip_path = DATA / "Hands.zip"
    if zip_path.exists():
        print("Hands.zip 압축 푸는 중...")
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(DATA)
        return find_hands_dir()
    raise SystemExit("data/Hands.zip 또는 data/Hands/ 가 없다. README의 '공개 데이터 받기'를 먼저 한다.")


def split_11k(args, out):
    info = pd.read_csv(DATA / "HandInfo.csv")
    if args.no_accessories:
        # 반지·시계, 매니큐어, 특이사항이 모두 없는 사진만 (7,338장)
        info = info[(info["accessories"] == 0) & (info["nailPolish"] == 0) & (info["irregularities"] == 0)]
    # aspectOfHand 예: "dorsal right", "palmar left"
    info["side"] = info["aspectOfHand"].str.split().str[1]

    ids = sorted(info["id"].unique())
    random.Random(args.seed).shuffle(ids)
    n_train = round(len(ids) * 0.70)
    n_val = round(len(ids) * 0.15)
    part_of = {}
    for i, pid in enumerate(ids):
        part_of[pid] = "train" if i < n_train else "val" if i < n_train + n_val else "test"

    hands = find_hands_dir()
    counts = Counter()
    for k, row in enumerate(info.itertuples(), start=1):
        part = part_of[row.id]
        save_small(hands / row.imageName, out / "11k" / part / row.side / row.imageName, args.size)
        counts[(part, row.side)] += 1
        if k % 1000 == 0:
            print(f"  11k {k}/{len(info)}")

    with open(out / "split_ids.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "split"])
        for pid in sorted(part_of):
            w.writerow([pid, part_of[pid]])

    print(f"11k: 피험자 {len(ids)}명, 사진 {len(info)}장")
    for part in ["train", "val", "test"]:
        print(f"  {part:5s} left {counts[(part, 'left')]:5d}  right {counts[(part, 'right')]:5d}")


def split_mine(args, out):
    # 파일명: 찍은사람_날짜_L01.jpg  → 찍은사람_날짜 단위로 train/test를 나눈다
    test_units = set(args.mine_test)
    counts = Counter()
    for side in ["left", "right"]:
        for src in sorted((DATA / "mine" / side).glob("*.jpg")):
            unit = "_".join(src.stem.split("_")[:2])
            who = unit.split("_")[0]
            part = "test" if (unit in test_units or who in test_units) else "train"
            save_small(src, out / "mine" / part / side / src.name, args.size)
            counts[(part, side)] += 1
    print(f"직접 촬영: test로 쓴 묶음 {sorted(test_units)}")
    for part in ["train", "test"]:
        print(f"  {part:5s} left {counts[(part, 'left')]:5d}  right {counts[(part, 'right')]:5d}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=int, default=320, help="짧은 변 크기, 0이면 원본 크기")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-accessories", action="store_true", help="액세서리·매니큐어·특이사항 없는 11k 사진만 사용")
    p.add_argument("--mine-test", nargs="+", default=["DG"],
                   help="직접 촬영 중 test로 뺄 사람 또는 사람_날짜 (예: DG, DH_20261203)")
    p.add_argument("--skip-11k", action="store_true", help="직접 촬영 사진만 정리")
    args = p.parse_args()

    out = DATA / ("split_noacc" if args.no_accessories else "split")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    if not args.skip_11k:
        split_11k(args, out)
    split_mine(args, out)
    print(f"완료: {out}")


if __name__ == "__main__":
    main()
