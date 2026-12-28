# Lite3 Venture Cone Tracking

> Jueying Lite3 Venture가 바닥에 놓인 형광 주황색 콘 라인을 로봇 왼쪽에 두고 따라 걷게 하는 프로그램

## 📁 프로젝트 파일 구성

| 파일 | 설명 |
|---|---|
| `cone_follower.py` | Cone Tracking 주행 메인 프로그램 (콘 인식, 경로 계산, START/STOP 버튼, 음성 안내) |
| `lite3_udp.py` | Lite3 Venture와 UDP로 통신하는 모듈 (모드 전환, 속도 명령 전송) |
| `calibrate_camera.py` | 체커보드로 광각 카메라를 보정하는 도구 |
| `calib.npz` | 카메라 보정 결과 |
| `record_dataset.py` | Lite3 Venture 카메라로 학습용 사진을 모으는 도구 |
| `prelabel_hsv.py` | 색상으로 콘을 찾아 Label Studio용 라벨 초안을 만드는 도구 |
| `split_dataset.py` | 라벨링한 데이터를 학습용과 검증용으로 나누는 도구 |
| `cone.yaml` | YOLO 학습용 데이터셋 설정 |
| `runs/detect/train/weights/best.pt` | 학습된 콘 인식 YOLO 모델 |
| `requirements.txt` | 필요한 Python 패키지와 버전 목록 |

## 설치 방법

1. 저장소 내려받기

   ```bash
   git clone https://github.com/choala/lite3-cone.git
   ```

2. 폴더로 이동

   ```bash
   cd lite3-cone
   ```

3. 가상환경 만들기

   ```bash
   python3 -m venv .venv
   ```

4. 필요한 패키지 설치

   ```bash
   .venv/bin/pip install -r requirements.txt
   ```

## 실행 방법

1. 노트북을 Lite3 Venture의 Wi-Fi에 연결

2. 콘 라인이 왼쪽에 오도록 Lite3 Venture를 세우고, 조종기로 일으켜 서 있는 상태로 준비

3. `lite3-cone` 폴더에서 프로그램 실행

   ```bash
   .venv/bin/python cone_follower.py
   ```

4. 카메라 화면의 START 버튼을 눌러 출발 (시작 음성이 끝나면 주행 시작)

5. 멈추려면 STOP 버튼 클릭 (다시 START를 누르면 재출발)

6. 콘이 2초 동안 보이지 않으면 코스가 끝난 것으로 보고 자동으로 정지한 뒤 도착 음성 재생

7. 종료하려면 카메라 화면에서 `q` 키 입력

> **주의:** 장애물을 피하는 기능이 없으므로 주행 중에는 항상 조종기를 준비합니다.
