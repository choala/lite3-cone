# 학습용 콘 이미지 수집 도구
# 로봇 광각 카메라 RTSP 프레임 저장
# 키 조작: [SPACE] 현재 프레임 저장 / [a] 자동 저장 켜기·끄기 / [q] 종료
import argparse
import os
import time

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="rtsp://192.168.1.120:8554/test")
    ap.add_argument("--out", default="raw_images", help="이미지 저장 폴더 (없으면 생성)")
    ap.add_argument("--every", type=int, default=10, help="자동 저장 시 N프레임마다 1장")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    cap = cv2.VideoCapture(args.url, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise SystemExit(f"RTSP 연결 실패({args.url}): 로봇 WiFi 연결과 IP(192.168.1.120)를 확인하세요.")

    auto, n, saved = False, 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.05)
            continue
        n += 1
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("a"):
            auto = not auto
        if key == ord(" ") or (auto and n % args.every == 0):
            path = os.path.join(args.out, f"cone_{int(time.time() * 1000)}.jpg")
            cv2.imwrite(path, frame)
            saved += 1
        view = frame.copy()
        cv2.putText(view, f"saved={saved} auto={'ON' if auto else 'off'}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("record", view)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
