# YOLO 라벨 데이터 train/val 분할 도구
# Label Studio YOLO 내보내기 zip을 연속 촬영 묶음 단위 8:2로 나눠 dataset 폴더에 복사
import argparse
import os
import zipfile

SUBDIRS = ("images/train", "images/val", "labels/train", "labels/val")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zip", help="Label Studio에서 YOLO 형식으로 내보낸 zip 파일")
    ap.add_argument("--out", default="dataset")
    ap.add_argument("--block", type=int, default=10, help="연속 사진 몇 장을 한 묶음으로 볼지")
    ap.add_argument("--val-every", type=int, default=5, help="몇 묶음마다 1묶음을 val로 보낼지 (5 → 8:2)")
    ap.add_argument("--force", action="store_true", help="dataset 안의 기존 사진·라벨을 지우고 다시 나눔")
    args = ap.parse_args()

    for d in SUBDIRS:
        p = os.path.join(args.out, d)
        if not os.path.isdir(p):
            raise SystemExit(f"폴더가 없습니다: {p}")
        old = [f for f in os.listdir(p) if not f.startswith(".")]
        if old and not args.force:
            raise SystemExit(f"{p}에 파일이 {len(old)}개 있습니다. 다시 나누려면 --force를 붙이세요.")
        for f in old:
            os.remove(os.path.join(p, f))

    zf = zipfile.ZipFile(args.zip)
    names = set(zf.namelist())
    images = sorted(n for n in names if n.startswith("images/") and n.lower().endswith((".jpg", ".jpeg", ".png")))
    # 파일명이 촬영 시각 순서(cone_<ms>.jpg)라 정렬하면 연속 촬영 순서가 됨
    count = {"train": [0, 0], "val": [0, 0]}
    for i, img in enumerate(images):
        split = "val" if (i // args.block) % args.val_every == args.val_every - 1 else "train"
        stem = os.path.splitext(os.path.basename(img))[0]
        lbl = f"labels/{stem}.txt"
        text = zf.read(lbl) if lbl in names else b""  # 라벨 없음 = 콘 없는 사진
        with open(os.path.join(args.out, "images", split, os.path.basename(img)), "wb") as fp:
            fp.write(zf.read(img))
        with open(os.path.join(args.out, "labels", split, stem + ".txt"), "wb") as fp:
            fp.write(text)
        count[split][0] += 1
        count[split][1] += len([ln for ln in text.decode().splitlines() if ln.strip()])

    for s, (n, b) in count.items():
        print(f"{s}: 사진 {n}장, 콘 박스 {b}개")


if __name__ == "__main__":
    main()
