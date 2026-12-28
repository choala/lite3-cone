# HSV 기반 콘 라벨링 초안 생성 도구
# raw_images 사진의 콘 박스를 Label Studio 가져오기용 JSON(predictions)으로 저장
import argparse
import glob
import json
import os

import cv2

from cone_follower import GroundProjector, HSVDetector


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="raw_images", help="라벨링할 사진 폴더")
    ap.add_argument("--root", default=os.path.dirname(os.path.abspath(__file__)),
                    help="Label Studio LOCAL_FILES_DOCUMENT_ROOT와 같은 경로")
    ap.add_argument("--out", default="ls_tasks.json")
    ap.add_argument("--calib", default="calib.npz")
    ap.add_argument("--cam-height", type=float, default=0.365)
    ap.add_argument("--cam-pitch", type=float, default=-17.5)
    ap.add_argument("--cam-roll", type=float, default=8.5)
    ap.add_argument("--cam-yaw", type=float, default=0.0)
    ap.add_argument("--max-range", type=float, default=8.0, help="박스 아래 끝이 이보다 멀면 콘이 아닌 것으로 봄(m)")
    args = ap.parse_args()

    det = HSVDetector()
    files = sorted(glob.glob(os.path.join(args.images, "*.jpg")) + glob.glob(os.path.join(args.images, "*.png")))
    root = os.path.abspath(args.root)
    proj, tasks, n_box, n_skip = None, [], 0, 0

    for f in files:
        img = cv2.imread(f)
        h, w = img.shape[:2]
        if proj is None:
            proj = GroundProjector(w, h, args.cam_height, args.cam_pitch, calib=args.calib,
                                   roll_deg=args.cam_roll, yaw_deg=args.cam_yaw)
        result = []
        for x1, y1, x2, y2, _ in det(img):
            # 콘은 바닥 위 물체 → 박스 아래 끝이 지면에 닿아야 함 (책상 위 화분 등 제외)
            p = proj((x1 + x2) / 2, min(y2, h - 1))
            if p is None or p[0] > args.max_range:
                n_skip += 1
                continue
            result.append({
                "from_name": "label", "to_name": "image", "type": "rectanglelabels",
                "original_width": w, "original_height": h,
                "value": {"x": 100 * x1 / w, "y": 100 * y1 / h,
                          "width": 100 * (x2 - x1) / w, "height": 100 * (y2 - y1) / h,
                          "rotation": 0, "rectanglelabels": ["orange_cone"]},
            })
        n_box += len(result)
        rel = os.path.relpath(os.path.abspath(f), root)
        tasks.append({"data": {"image": f"/data/local-files/?d={rel}"},
                      "predictions": [{"model_version": "hsv", "result": result}]})

    with open(args.out, "w") as fp:
        json.dump(tasks, fp, ensure_ascii=False, indent=1)
    print(f"사진 {len(tasks)}장, 초안 박스 {n_box}개 (지면 밖이라 제외 {n_skip}개) → {args.out}")


if __name__ == "__main__":
    main()
