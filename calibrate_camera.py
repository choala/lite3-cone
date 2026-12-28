# 광각 카메라 보정 도구
# 체커보드 기반 fisheye 보정 및 calib.npz 저장
# 키 조작(capture): [SPACE] 체커보드 인식 시 저장 / [q] 종료, (calibrate 미리보기) 아무 키나 누르면 종료
import argparse
import glob
import os
import re
import time

import cv2
import numpy as np

CRIT = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-6)


def find_corners(gray, pattern):
    ok, corners = cv2.findChessboardCorners(
        gray, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK)
    if ok:
        corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), CRIT)
    return ok, corners


def capture(args):
    pattern = (args.cols, args.rows)
    os.makedirs(args.out, exist_ok=True)
    cap = cv2.VideoCapture(args.url, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise SystemExit(f"RTSP 연결 실패({args.url}): 로봇 WiFi 연결과 IP(192.168.1.120)를 확인하세요.")
    saved = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.05)
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = find_corners(gray, pattern)
        view = frame.copy()
        if found:
            cv2.drawChessboardCorners(view, pattern, corners, found)
        cv2.putText(view, f"saved={saved} board={'OK' if found else '-'}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0) if found else (0, 0, 255), 2)
        cv2.imshow("calib capture", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" ") and found:
            cv2.imwrite(os.path.join(args.out, f"calib_{int(time.time() * 1000)}.png"), frame)
            saved += 1
    cap.release()
    cv2.destroyAllWindows()


def calibrate(args):
    pattern = (args.cols, args.rows)
    objp = np.zeros((1, args.cols * args.rows, 3), np.float64)
    objp[0, :, :2] = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2) * args.square

    obj_pts, img_pts, used_files, size = [], [], [], None
    files = sorted(glob.glob(os.path.join(args.images, "*.png")) + glob.glob(os.path.join(args.images, "*.jpg")))
    for f in files:
        gray = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        size = gray.shape[::-1]
        ok, corners = find_corners(gray, pattern)
        if ok:
            obj_pts.append(objp)
            img_pts.append(corners.reshape(1, -1, 2).astype(np.float64))
            used_files.append(f)
    print(f"코너 검출 성공: {len(obj_pts)}/{len(files)}장")
    if len(obj_pts) < 10:
        raise SystemExit("유효 이미지가 10장 미만입니다. 더 촬영하세요.")

    if args.model == "fisheye":
        flags = (cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_CHECK_COND
                 | cv2.fisheye.CALIB_FIX_SKEW)
        excluded = []
        while True:
            # 보드가 너무 작거나 비스듬해 계산이 불안정한 사진은 OpenCV가 번호와 함께 오류를 냄 → 그 사진을 빼고 재시도
            try:
                rms, K, D, _, _ = cv2.fisheye.calibrate(obj_pts, img_pts, size, np.zeros((3, 3)),
                                                        np.zeros((4, 1)), flags=flags, criteria=CRIT)
                break
            except cv2.error as e:
                m = re.search(r"input array (\d+)", str(e))
                if not m:
                    raise
                i = int(m.group(1))
                excluded.append(used_files.pop(i))
                del obj_pts[i], img_pts[i]
                if len(obj_pts) < 10:
                    raise SystemExit("불안정한 사진을 제외하니 10장 미만입니다. 보드를 0.3~0.8m 거리에서 더 촬영하세요.")
        if excluded:
            print(f"계산이 불안정해 제외한 사진 {len(excluded)}장 (보드가 너무 작거나 비스듬함):")
            for f in excluded:
                print(f"  - {os.path.basename(f)}")
        print(f"보정에 사용: {len(obj_pts)}장")
    else:
        obj2 = [o.reshape(-1, 3).astype(np.float32) for o in obj_pts]
        img2 = [i.reshape(-1, 1, 2).astype(np.float32) for i in img_pts]
        rms, K, D, _, _ = cv2.calibrateCamera(obj2, img2, size, None, None)

    np.savez(args.out, K=K, D=D, fisheye=(args.model == "fisheye"), size=np.array(size))
    print(f"RMS 재투영 오차: {rms:.3f}px\nK=\n{K}\nD={D.ravel()}\n저장: {args.out}")

    # 보정 결과 미리보기 (첫 이미지 왜곡 보정)
    img = cv2.imread(files[0])
    if args.model == "fisheye":
        newK = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(K, D, size, np.eye(3), balance=0.5)
        und = cv2.fisheye.undistortImage(img, K, D, Knew=newK)
    else:
        und = cv2.undistort(img, K, D)
    cv2.imshow("original | undistorted (아무 키나 누르면 종료)", np.hstack([img, und]))
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("capture", "calibrate"):
        p = sub.add_parser(name)
        p.add_argument("--cols", type=int, default=9, help="체커보드 내부 코너 가로 개수")
        p.add_argument("--rows", type=int, default=6, help="체커보드 내부 코너 세로 개수")
    sub.choices["capture"].add_argument("--url", default="rtsp://192.168.1.120:8554/test")
    sub.choices["capture"].add_argument("--out", default="calib_images")
    sub.choices["calibrate"].add_argument("--images", default="calib_images")
    sub.choices["calibrate"].add_argument("--out", default="calib.npz")
    sub.choices["calibrate"].add_argument("--square", type=float, default=0.025, help="체커보드 한 칸 크기(m)")
    sub.choices["calibrate"].add_argument("--model", choices=["fisheye", "pinhole"], default="fisheye")
    args = ap.parse_args()
    capture(args) if args.cmd == "capture" else calibrate(args)


if __name__ == "__main__":
    main()
