# Jueying Lite3 모션 호스트 UDP 통신 모듈
# 하트비트·모드 전환·속도/축 명령 송신
import socket
import struct
import threading
import time

# ---- 명령 코드 (매뉴얼 1.2절) ----
HEARTBEAT = 0x21040001          # 최소 2Hz
STAND_SIT_TOGGLE = 0x21010202   # 앉기<->서기 토글 (자동 송신 금지)
SOFT_ESTOP = 0x21020C0E         # 소프트 비상정지
MOVE_MODE = 0x21010D06
POSE_MODE = 0x21010D05
GAIT_FLAT_SLOW = 0x21010300
GAIT_FLAT_MEDIUM = 0x21010307
GAITS = {"slow": GAIT_FLAT_SLOW, "medium": GAIT_FLAT_MEDIUM}   # 평지 보행 기어
NAV_MODE = 0x21010C03           # 속도 명령을 따르는 모드
MANUAL_MODE = 0x21010C02        # 조종기 명령을 따르는 모드
AI_OPTIONS = 0x21012109         # 값 0x00 = 모든 AI 옵션 끄기

# 축 명령 (Move 모드)
AXIS_LEFT_RIGHT = 0x21010131    # +: 오른쪽 이동
AXIS_FWD_BACK = 0x21010130      # +: 전진
AXIS_TURN = 0x21010135          # +: 우회전
AXIS_DEADZONE = {AXIS_LEFT_RIGHT: 12553, AXIS_FWD_BACK: 6553, AXIS_TURN: 9553}

# 속도 명령 (Navigation 모드, 복합 명령, double)
VEL_X = 0x0140                  # m/s   [-1.0, 1.0]
VEL_Y = 0x0145                  # m/s   [-0.5, 0.5]
VEL_YAW = 0x0141                # rad/s [-1.5, 1.5] (부호는 실기에서 확인)


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


class Lite3UDP:
    def __init__(self, ip="192.168.1.120", port=43893):
        self.addr = (ip, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._hb_stop = threading.Event()
        self._hb_thread = None

    # ---------- 저수준 송신 ----------
    def simple(self, code, value=0):
        """단순 명령: value는 축 명령처럼 음수가 될 수 있어 signed로 패킹."""
        self.sock.sendto(struct.pack("<IiI", code, int(value), 0), self.addr)

    def complex_double(self, code, value):
        payload = struct.pack("<d", float(value))
        self.sock.sendto(struct.pack("<III", code, len(payload), 1) + payload, self.addr)

    # ---------- 하트비트 ----------
    def start_heartbeat(self, hz=5.0):
        def loop():
            while not self._hb_stop.is_set():
                self.simple(HEARTBEAT)
                time.sleep(1.0 / hz)
        self._hb_thread = threading.Thread(target=loop, daemon=True)
        self._hb_thread.start()

    def stop_heartbeat(self):
        self._hb_stop.set()

    # ---------- 모드 준비 ----------
    def prepare_velocity_control(self, gait="slow"):
        """로봇이 이미 서 있는 상태에서 호출 (서기는 앱/조종기로). gait: slow / medium."""
        for code, val in ((AI_OPTIONS, 0x00),      # 기본 AI(자동정지/추종)와 충돌 방지
                          (MOVE_MODE, 0),
                          (GAITS[gait], 0),
                          (NAV_MODE, 0)):
            self.simple(code, val)
            time.sleep(0.1)

    def prepare_axis_control(self, gait="slow"):
        self.simple(AI_OPTIONS, 0x00)
        time.sleep(0.1)
        self.simple(MOVE_MODE)
        time.sleep(0.1)
        self.simple(GAITS[gait])
        time.sleep(0.1)

    # ---------- 이동 명령 ----------
    def send_velocity(self, vx, wz, vy=0.0):
        """Navigation 모드 속도 명령 (m/s, rad/s)."""
        self.complex_double(VEL_X, _clamp(vx, -1.0, 1.0))
        self.complex_double(VEL_Y, _clamp(vy, -0.5, 0.5))
        self.complex_double(VEL_YAW, _clamp(wz, -1.5, 1.5))

    def send_axis(self, fwd, turn_right, right=0.0):
        """Move 모드 축 명령. 입력은 [-1, 1] 정규화 값이며 데드존 바깥으로 매핑."""
        for code, u in ((AXIS_FWD_BACK, fwd), (AXIS_TURN, turn_right), (AXIS_LEFT_RIGHT, right)):
            u = _clamp(u, -1.0, 1.0)
            if abs(u) < 1e-3:
                val = 0
            else:
                dz = AXIS_DEADZONE[code]
                val = int((1 if u > 0 else -1) * (dz + abs(u) * (32767 - dz)))
            self.simple(code, val)

    def stop(self, use_axis=False):
        for _ in range(3):
            if use_axis:
                self.send_axis(0, 0, 0)
            else:
                self.send_velocity(0, 0, 0)
            time.sleep(0.05)

    def release(self, use_axis=False):
        """종료 처리: 정지 → Manual 모드 복귀 → 하트비트 중단."""
        self.stop(use_axis)
        self.simple(MANUAL_MODE)
        self.stop_heartbeat()
