# 형광 주황 콘 라인 추종 주행
# 콘을 좌측에 두고 한 줄 커브를 따라가는 Pure Pursuit 제어
# 화면 버튼: [START] 주행 시작 / [STOP] 정지 후 Manual 모드 복귀(다시 START 가능)
# 키 조작: [q] 종료(정지 후 Manual 모드 복귀) / Ctrl+C, 창 닫기도 동일
import argparse
import math
import os
import subprocess
import threading
import time

import cv2
import numpy as np

from lite3_udp import Lite3UDP


# ============================================================
# 카메라 프레임 그래버 (RTSP 버퍼 지연 제거: 항상 최신 프레임만 사용)
# ============================================================
class LatestFrame:
    def __init__(self, url):
        self.cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise SystemExit(f"RTSP 연결 실패({url}): 로봇 WiFi 연결과 IP(192.168.1.120)를 확인하세요.")
        self.frame, self.stamp = None, 0.0
        self.lock = threading.Lock()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            ok, f = self.cap.read()
            if ok:
                with self.lock:
                    self.frame, self.stamp = f, time.time()
            else:
                time.sleep(0.01)

    def get(self):
        with self.lock:
            return (None, 0.0) if self.frame is None else (self.frame.copy(), self.stamp)


# ============================================================
# 검출기: 결과는 [(x1, y1, x2, y2, conf), ...] 픽셀 좌표
# ============================================================
class HSVDetector:
    """학습 전 베이스라인/검증용. 형광 주황은 HSV에서 분리가 쉬움."""
    def __init__(self, lo=(3, 120, 120), hi=(22, 255, 255), min_area=150):
        self.lo, self.hi, self.min_area = np.array(lo), np.array(hi), min_area

    def __call__(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.lo, self.hi)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for c in cnts:
            if cv2.contourArea(c) < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(c)
            if h < 0.8 * w:          # 콘은 세로로 긴 편: 가로로 납작한 주황 물체 제거
                continue
            out.append((x, y, x + w, y + h, 1.0))
        return out


class YOLODetector:
    def __init__(self, weights, conf=0.5, imgsz=640):
        # 로봇 WiFi엔 인터넷이 없어 ultralytics의 불러오기 시 온라인 확인(DNS)이 2~3분 멈춤 → 확인 생략
        os.environ.setdefault("YOLO_OFFLINE", "1")
        from ultralytics import YOLO
        self.model, self.conf, self.imgsz = YOLO(weights), conf, imgsz

    def __call__(self, frame):
        r = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz, verbose=False)[0]
        return [(*b.xyxy[0].tolist(), float(b.conf[0])) for b in r.boxes]


# ============================================================
# 픽셀 -> 로봇 좌표 (X 전방, Y 왼쪽, 단위 m) : 평지 가정 지면 투영
# ============================================================
class GroundProjector:
    def __init__(self, w, h, cam_height, pitch_deg, hfov_deg=120.0, calib=None, roll_deg=0.0, yaw_deg=0.0):
        """pitch: +아래로 숙임 / roll: +화면 위쪽이 오른쪽으로 기움(시계방향) / yaw: +왼쪽을 봄."""
        self.h = cam_height
        # 카메라 좌표(x 오른쪽, y 아래, z 광축)에서 본 세계 '위' 방향
        e, r = math.radians(-pitch_deg), math.radians(roll_deg)   # e: 광축 상향각
        self.up = np.array([math.sin(r) * math.cos(e), -math.cos(r) * math.cos(e), math.sin(e)])
        f = np.array([0.0, 0.0, 1.0]) - self.up * math.sin(e)      # 광축의 수평 성분 = 카메라 전방
        self.fwd = f / np.linalg.norm(f)
        self.left = np.cross(self.up, self.fwd)                    # 카메라 기준 왼쪽
        self.cy, self.sy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
        self.fisheye, self.D = False, None
        if calib:                       # calibrate_camera.py 결과 (K, D, fisheye, size)
            d = np.load(calib)
            self.K, self.D = d["K"].astype(float).copy(), d["D"]
            self.fisheye = bool(d["fisheye"]) if "fisheye" in d else False
            if "size" in d:             # 보정 해상도와 스트림 해상도가 다르면 K 스케일 조정
                cw, ch = d["size"]
                self.K[0] *= w / cw
                self.K[1] *= h / ch
        else:                           # 보정 전 임시값 (정확도 낮음)
            fx = (w / 2) / math.tan(math.radians(hfov_deg) / 2)
            self.K = np.array([[fx, 0, w / 2], [0, fx, h / 2], [0, 0, 1]], float)

    def __call__(self, u, v):
        pt = np.array([[[u, v]]], np.float64)
        if self.D is None:
            x = (u - self.K[0, 2]) / self.K[0, 0]
            y = (v - self.K[1, 2]) / self.K[1, 1]
        elif self.fisheye:
            x, y = cv2.fisheye.undistortPoints(pt, self.K, self.D)[0, 0]
        else:
            x, y = cv2.undistortPoints(pt, self.K, self.D)[0, 0]
        ray = np.array([x, y, 1.0])
        denom = -float(ray @ self.up)
        if denom <= 1e-3:               # 수평선 위 -> 지면과 교차 안 함
            return None
        p = ray * (self.h / denom)      # 카메라 기준 지면 교차점
        F, L = float(p @ self.fwd), float(p @ self.left)
        # 카메라 방향(yaw)만큼 회전해 로봇 몸통 기준으로 변환 (X 전방, Y 왼쪽)
        return self.cy * F - self.sy * L, self.sy * F + self.cy * L


# ============================================================
# 목표점 계산 (콘 = 로봇 좌측 고정) + Pure Pursuit
# ============================================================
def left_of_line(p, line):
    """점 p가 콘 줄(양 끝을 3m씩 연장)에서 떨어진 거리 m. 진행 방향 왼쪽이면 +, 오른쪽이면 -."""
    ext = 3.0
    first, last = line[1] - line[0], line[-1] - line[-2]
    pts = [line[0] - ext * first / (np.linalg.norm(first) + 1e-6), *line,
           line[-1] + ext * last / (np.linalg.norm(last) + 1e-6)]
    best = None
    for a, b in zip(pts, pts[1:]):
        seg = b - a
        e = p - a - np.clip((p - a) @ seg / max(seg @ seg, 1e-9), 0.0, 1.0) * seg
        dist = np.linalg.norm(e)
        if best is None or dist < abs(best):
            best = dist if seg[0] * e[1] - seg[1] * e[0] > 0 else -dist
    return best


def order_cones(cones, line=None, max_gap=1.5, max_left=0.6):
    """보이는 콘을 가까운 콘부터 줄 순서로 연결. 진행 방향을 거꾸로 가거나 너무 먼 콘은 제외.
    line: 직전에 따라가던 콘 줄. 왼쪽 창문에 비친 콘(실제 줄보다 왼쪽에 나타남)을 거르는 데 사용."""
    pts = [np.array(c, float) for c in cones if c[0] > -0.2]
    near = pts if line is None else [p for p in pts if left_of_line(p, line) < max_left]
    if not near:
        return []
    chain = [min(near, key=np.linalg.norm)]
    rest = [p for p in pts if p is not chain[0]]
    heading = np.array([1.0, 0.0])

    def straight(p):                  # 지금 콘에서 줄 방향으로 곧게 이어지는 콘인지 (약 ±37°)
        d = p - chain[-1]
        return 0.3 < np.linalg.norm(d) <= max_gap and d @ heading >= 0.8 * np.linalg.norm(d)

    while rest:
        nxt = min(rest, key=lambda p: np.linalg.norm(p - chain[-1]))
        d = nxt - chain[-1]
        dist = np.linalg.norm(d)
        # 왼쪽으로 60° 넘게 꺾이는데 곧게 이어지는 콘이 따로 있으면(또는 방금 보였으면) 비친 콘으로 보고 제외
        if (dist <= max_gap and d @ heading < 0.5 * dist and heading[0] * d[1] - heading[1] * d[0] > 0
                and any(straight(p) for p in rest + (line or []))):
            rest = [p for p in rest if p is not nxt]
            continue
        if dist > max_gap or d @ heading < -0.2 * dist:   # 줄이 끊기거나 100° 이상 꺾이면 중단
            break
        heading = d / (dist + 1e-6)
        chain.append(nxt)
        rest = [p for p in rest if p is not nxt]
    return chain


def offset_path(chain, offset, extend, single_dir=None):
    """콘 줄을 진행 방향 오른쪽으로 offset만큼 옮긴 경로(점 목록). 끝은 마지막 방향으로 extend만큼 연장."""
    n = len(chain)
    if n == 1:
        # 콘 1개: 기억해 둔 줄 방향, 없으면 로봇 전방을 줄 방향으로 가정
        tangents = [np.array([1.0, 0.0]) if single_dir is None else np.asarray(single_dir, float)]
    else:
        tangents = []
        for i in range(n):
            t = chain[min(i + 1, n - 1)] - chain[max(i - 1, 0)]   # 앞뒤 콘으로 접선 추정
            tangents.append(t / (np.linalg.norm(t) + 1e-6))
    path = [c + offset * np.array([t[1], -t[0]]) for c, t in zip(chain, tangents)]
    path.insert(0, path[0] - extend * tangents[0])   # 화면 밖으로 빠진 지나온 콘 구간을 첫 방향으로 연장
    path.append(path[-1] + extend * tangents[-1])
    return path


def path_target(path, lookahead):
    """경로에서 로봇과 가장 가까운 지점부터 경로를 따라 lookahead만큼 앞의 점."""
    best, start = None, (0, path[0])
    for i in range(len(path) - 1):
        a, b = path[i], path[i + 1]
        seg = b - a
        s = float(np.clip(-(a @ seg) / max(seg @ seg, 1e-9), 0.0, 1.0))
        q = a + s * seg
        if best is None or np.linalg.norm(q) < best:
            best, start = np.linalg.norm(q), (i, q)
    i, q = start
    remain = lookahead
    while i < len(path) - 1:
        b = path[i + 1]
        d = np.linalg.norm(b - q)
        if d >= remain:
            return tuple(q + (b - q) * (remain / max(d, 1e-9)))
        remain -= d
        q, i = b, i + 1
    return tuple(path[-1])


def pick_target(cones, offset, lookahead, single_dir=None, line=None):
    """cones: [(X,Y)] 로봇 좌표. 콘 줄 오른쪽 offset 경로 위 lookahead 앞 지점을 목표점으로 반환.
    반환: (목표점, 줄 끝 방향, 연결한 콘 줄). 줄 끝 방향은 콘 2개 이상일 때만 계산(콘 1개일 때 쓰려고 기억)."""
    chain = order_cones(cones, line)
    if not chain:
        return None, None, chain
    end_dir = None
    if len(chain) >= 2:
        d = chain[-1] - chain[-2]
        end_dir = d / (np.linalg.norm(d) + 1e-6)
    path = offset_path(chain, offset, extend=lookahead + 1.0, single_dir=single_dir)
    return path_target(path, lookahead), end_dir, chain


def pure_pursuit(target, v_max, w_max, v_min=0.12):
    X, Y = target
    k = 2.0 * Y / max(X * X + Y * Y, 1e-6)    # 곡률 (+: 좌회전)
    v = max(min(v_min, v_max), v_max / (1.0 + 1.5 * abs(k)))   # 급커브 감속, 단 로봇이 실제로 걷는 최소 속도 유지
    return v, max(-w_max, min(w_max, v * k))  # 제자리 회전 없음: 항상 걸으면서 회전


# ============================================================
# 카메라 화면의 START / STOP 버튼 (오른쪽 위)
# ============================================================
class StartStopButton:
    W, H, MARGIN = 150, 50, 10

    def __init__(self, window, frame_w):
        self.x, self.y = frame_w - self.W - self.MARGIN, self.MARGIN
        self.clicked = False
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(window, self._on_mouse)

    def _on_mouse(self, event, x, y, flags, param):
        if (event == cv2.EVENT_LBUTTONDOWN
                and self.x <= x <= self.x + self.W and self.y <= y <= self.y + self.H):
            self.clicked = True

    def pop_click(self):
        clicked, self.clicked = self.clicked, False
        return clicked

    def draw(self, frame, running):
        label, color = ("STOP", (0, 0, 200)) if running else ("START", (0, 150, 0))
        cv2.rectangle(frame, (self.x, self.y), (self.x + self.W, self.y + self.H), color, -1)
        cv2.rectangle(frame, (self.x, self.y), (self.x + self.W, self.y + self.H), (255, 255, 255), 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
        cv2.putText(frame, label, (self.x + (self.W - tw) // 2, self.y + (self.H + th) // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)


def play_on_robot(ip, name, delay=0.0):
    """로봇의 ~/cone_audio/<name>.wav를 delay초 뒤 내장 스피커로 재생. 기다리지 않고 바로 반환하며,
    반환값의 poll()이 None이 아니면 재생이 끝난 것(실패 포함)."""
    return subprocess.Popen(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", f"ysc@{ip}",
                             f"sleep {delay}; aplay -q -D plughw:0,0 cone_audio/{name}.wav"],
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, start_new_session=True)


def window_open(window):
    try:
        return cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:                 # macOS는 닫힌 창을 조회하면 예외 발생
        return False


# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot-ip", default="192.168.1.120")
    ap.add_argument("--rtsp", default=None, help="기본: rtsp://<robot-ip>:8554/test")
    ap.add_argument("--detector", choices=["hsv", "yolo"], default="yolo")
    ap.add_argument("--weights", default="runs/detect/train/weights/best.pt")
    ap.add_argument("--conf", type=float, default=0.3, help="YOLO 신뢰도 임계값")
    ap.add_argument("--calib", default="calib.npz", help="calibrate_camera.py 결과 .npz")
    ap.add_argument("--cam-height", type=float, default=0.365, help="카메라 지면 높이 m (실측)")
    ap.add_argument("--cam-pitch", type=float, default=-17.5, help="카메라 상하 각도 deg (+아래로 숙임, −위로 들림)")
    ap.add_argument("--cam-roll", type=float, default=8.5, help="카메라 기울기 deg (+화면 위쪽이 오른쪽으로 기움)")
    ap.add_argument("--cam-yaw", type=float, default=0.0, help="카메라 좌우 방향 deg (+왼쪽, −오른쪽을 봄)")
    ap.add_argument("--offset", type=float, default=0.35, help="콘 줄과의 횡방향 거리 m")
    ap.add_argument("--lookahead", type=float, default=1.2, help="경로를 따라 이만큼 앞의 점을 목표로 m")
    ap.add_argument("--max-range", type=float, default=6.0, help="이보다 먼 콘은 무시 m")
    ap.add_argument("--v-max", type=float, default=0.7)
    ap.add_argument("--v-min", type=float, default=0.4, help="커브에서도 유지할 최소 전진 속도 m/s")
    ap.add_argument("--w-max", type=float, default=1.0)
    ap.add_argument("--gait", choices=["slow", "medium"], default="medium",
                    help="평지 보행 기어. slow는 실측 약 0.3 m/s에서 더 빨라지지 않음 → 빠르게 달릴 땐 medium")
    ap.add_argument("--yaw-sign", type=float, default=-1.0,
                    help="0x0141의 +가 좌회전이면 1, 우회전이면 -1 (실측: -1)")
    ap.add_argument("--log", default=None, help="주행 기록 CSV 경로 (기본: run_<시각>.csv)")
    ap.add_argument("--control", choices=["velocity", "axis"], default="velocity",
                    help="velocity: Navigation 모드 속도명령 / axis: Move 모드 축명령")
    ap.add_argument("--lost-timeout", type=float, default=1.0)
    ap.add_argument("--dir-memory", type=float, default=6.0,
                    help="콘이 1개만 보일 때 직전 줄 방향을 기억해 쓰는 시간 s (0: 끔, 정면으로 가정)")
    ap.add_argument("--end-timeout", type=float, default=2.0,
                    help="콘을 한 번 따라간 뒤 이 시간(s) 동안 콘이 없으면 코스 종료로 보고 정지 후 START 대기로 전환 (0: 끔)")
    ap.add_argument("--dry-run", action="store_true", help="명령 전송 없이 인식/계산만")
    args = ap.parse_args()

    cam = LatestFrame(args.rtsp or f"rtsp://{args.robot_ip}:8554/test")
    det = YOLODetector(args.weights, args.conf) if args.detector == "yolo" else HSVDetector()

    frame = None
    while frame is None:
        frame, _ = cam.get()
        time.sleep(0.05)
    H, W = frame.shape[:2]
    proj = GroundProjector(W, H, args.cam_height, args.cam_pitch, calib=args.calib,
                           roll_deg=args.cam_roll, yaw_deg=args.cam_yaw)

    use_axis = args.control == "axis"
    robot = None                      # 출발할 때 연결 (대기 중과 시작 음성 재생 중에는 로봇에 아무 명령도 보내지 않음)
    running, start_ok_t = False, 0.0
    guiding = False                   # 안내 중 여부: STOP 후 재출발할 때 시작 음성을 반복하지 않기 위함
    speech, speech_t = None, 0.0      # 재생 중인 시작 음성과 재생을 시작한 시각
    window = "cone_follower"
    button = StartStopButton(window, W)

    log_path = args.log or time.strftime("run_%Y%m%d_%H%M%S.csv")
    log = open(log_path, "w")
    log.write("t,cones,tgt_x,tgt_y,v_cmd,w_cmd,v_f,w_f,state,dir_x,dir_y,cone_xy\n")
    print(f"주행 기록: {log_path}")
    print("대기 중: 카메라 화면의 START 버튼을 누르면 주행을 시작합니다.")

    t_start = time.time()
    last_seen, v_f, w_f = 0.0, 0.0, 0.0
    tracked = False                   # 콘을 한 번이라도 따라갔는지 (출발 전 대기와 코스 종료 구분)
    line_dir, line_dir_t, prev_t = None, 0.0, None   # 기억한 줄 방향(로봇 좌표)과 저장 시각
    line, line_t = None, 0.0          # 직전에 따라가던 콘 줄(로봇 좌표, 콘 2개 이상)과 본 시각
    period = 1.0 / 20.0               # 축 명령은 20Hz 이상 필요
    try:
        while True:
            t0 = time.time()
            driving = running and (robot is not None or args.dry_run)   # 시작 음성이 끝나고 실제로 주행 중인지
            # 기억한 줄 방향은 로봇이 돈 만큼 반대로 돌려 로봇 좌표로 유지 (실주행에서만, 회전 명령≈실제 회전)
            if line_dir is not None and robot and prev_t is not None:
                a = -w_f * (t0 - prev_t)
                line_dir = np.array([math.cos(a) * line_dir[0] - math.sin(a) * line_dir[1],
                                     math.sin(a) * line_dir[0] + math.cos(a) * line_dir[1]])
            # 기억한 콘 줄도 로봇이 움직인 만큼 옮기고, 1초가 지나면 버림
            if line is not None and t0 - line_t > 1.0:
                line = None
            if line is not None and robot and prev_t is not None:
                a, fwd = -w_f * (t0 - prev_t), np.array([v_f * (t0 - prev_t), 0.0])
                rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
                line = [rot @ (p - fwd) for p in line]
            prev_t = t0
            use_dir = None
            if (line_dir is not None and args.dir_memory > 0
                    and t0 - line_dir_t < args.dir_memory and line_dir[0] > 0):
                use_dir = line_dir
            frame, stamp = cam.get()
            cones, target, end_dir = [], None, None
            if frame is None or t0 - stamp > 0.5:      # 영상 끊김 = 정지
                v, w, state = 0.0, 0.0, "no_video"
            else:
                for x1, y1, x2, y2, cf in det(frame):
                    p = proj((x1 + x2) / 2, y2)         # 박스 하단 중앙 = 콘이 지면에 닿는 점
                    if p and p[0] < args.max_range:
                        cones.append(p)
                        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                        cv2.putText(frame, f"{p[0]:.1f},{p[1]:.1f}", (int(x1), int(y1) - 5),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                target, end_dir, chain = pick_target(cones, args.offset, args.lookahead, use_dir, line)
                if len(chain) >= 2:
                    line, line_t = chain, t0
                if end_dir is not None:
                    line_dir, line_dir_t = end_dir, t0
                if not driving:
                    v, w, state = 0.0, 0.0, "ready"             # START 대기 또는 시작 음성 재생 중: 인식 결과만 표시
                elif target:
                    last_seen, tracked = t0, True
                    v, w = pure_pursuit(target, args.v_max, args.w_max, args.v_min)
                    state = "track"
                elif t0 - last_seen < args.lost_timeout:
                    v, w, state = v_f * 0.5, w_f * 0.5, "lost"   # 잠깐 놓치면 전진·회전 모두 감속
                else:
                    v, w, state = 0.0, 0.0, "stop"              # 완전히 놓치면 정지

            # 저역통과 필터로 명령을 부드럽게
            v_f = 0.7 * v_f + 0.3 * v
            w_f = 0.7 * w_f + 0.3 * w

            tx, ty = target if target else ("", "")
            if driving:               # 대기 구간은 기록하지 않음
                log.write(f"{t0 - t_start:.3f},{len(cones)},{tx if tx == '' else f'{tx:.3f}'},"
                          f"{ty if ty == '' else f'{ty:.3f}'},{v:.3f},{w:.3f},{v_f:.3f},{w_f:.3f},{state},"
                          + (f"{use_dir[0]:.3f},{use_dir[1]:.3f}," if use_dir is not None and len(cones) == 1 else ",,")
                          + " ".join(f"{x:.2f}:{y:.2f}" for x, y in cones) + "\n")

            if robot:
                if use_axis:   # 축 명령의 +turn은 우회전이므로 좌회전(+w)을 음수로 변환
                    robot.send_axis(v_f / 1.0, -w_f / 1.5)
                else:
                    robot.send_velocity(v_f, args.yaw_sign * w_f)

            if frame is not None:
                tgt = None if not target else tuple(round(float(a), 2) for a in target)
                cv2.putText(frame, f"cones={len(cones)} v={v_f:.2f} w={w_f:.2f} tgt={tgt}",
                            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                button.draw(frame, running)
                cv2.imshow(window, frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                if not window_open(window):   # 창을 닫으면 버튼도 없으므로 종료
                    break
            # 코스 종료: 따라가던 콘이 end-timeout 동안 안 보이면 STOP과 똑같이 처리 (리모컨 조작과 명령이 겹치지 않게)
            course_end = (robot and args.end_timeout > 0 and tracked
                          and state == "stop" and t0 - last_seen > args.end_timeout)
            clicked = button.pop_click()
            if clicked or course_end:
                if running:
                    if course_end:
                        print(f"콘이 {args.end_timeout:.0f}초 동안 보이지 않아 코스 종료로 판단: "
                              "정지 후 Manual 모드로 복귀합니다. START로 다시 출발할 수 있습니다.")
                    else:
                        print("STOP: 정지 후 Manual 모드로 복귀합니다.")
                    if robot:
                        robot.release(use_axis)
                        robot = None
                    if course_end:
                        play_on_robot(args.robot_ip, "arrive", delay=1.5)   # 걸음이 완전히 멈춘 뒤 재생
                        guiding = False
                    running, speech = False, None
                    start_ok_t = time.time() + (2.5 if course_end else 1.0)         # STOP 더블클릭이나 자동 정지 직후의 클릭으로 재출발하지 않게
                elif time.time() >= start_ok_t:
                    if not args.dry_run and not guiding:
                        print("START: 시작 음성이 끝나면 출발합니다.")
                        speech, speech_t = play_on_robot(args.robot_ip, "start"), time.time()
                    else:
                        print("START: 주행을 시작합니다.")
                    running = True
                # 이전 주행/대기 중의 상태를 지우고 새로 시작
                v_f, w_f, last_seen, tracked = 0.0, 0.0, 0.0, False
                line_dir, line, prev_t = None, None, None
            # 시작 음성이 끝나면 로봇에 연결해 출발 (재생에 실패하거나 15초가 넘으면 음성 없이 출발)
            if (running and robot is None and not args.dry_run
                    and (speech is None or speech.poll() is not None or time.time() - speech_t > 15.0)):
                robot = Lite3UDP(args.robot_ip)
                robot.start_heartbeat()
                robot.prepare_axis_control(args.gait) if use_axis else robot.prepare_velocity_control(args.gait)
                guiding, speech = True, None
                continue
            time.sleep(max(0.0, period - (time.time() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        if robot:
            robot.release(use_axis)
        log.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
