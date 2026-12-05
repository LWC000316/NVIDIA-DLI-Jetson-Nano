# NVIDIA DLI Jetson Nano — YOLOv5 도로 표지판 실시간 탐지

**자율주행·운전자 보조 시스템(ADAS)의 핵심 기능인 교통표지판 인식(TSR)을 직접 구현한 개인 프로젝트입니다.**
고속도로 주행 영상을 직접 촬영해 데이터셋을 만들고, YOLOv5로 학습해 NVIDIA Jetson Nano에서 실시간 탐지까지 진행했습니다.

| 항목 | 내용 |
|---|---|
| 기간 | 2024.11 |
| 역할 | 1인 전담 — 데이터 수집 · 라벨링 · 학습 · 평가 · 엣지 기기 시연 |
| 모델 | YOLOv5n (파라미터 176만 개, 4.1 GFLOPs), 사전학습 가중치에서 파인튜닝 |
| 데이터 | 직접 촬영한 고속도로 주행 영상 → 학습 888장 / 검증 267장 (객체 683개), 클래스 1개(`sign`) |
| 환경 | Google Colab (GPU) 학습 → NVIDIA Jetson Nano 추론 |
| 관련 과정 | NVIDIA DLI *Getting Started with AI on Jetson Nano* (2024.11 수료) |

---

## 결과

| 지표 (검증 267장) | 값 |
|---|---|
| Precision / Recall | 1.000 / 1.000 |
| mAP50 | **0.995** |
| mAP50-95 | **0.902** |
| 추론 속도 (Colab, 입력 512) | 장당 약 60ms |

<img src="https://github.com/user-attachments/assets/66ee029e-6b99-41cb-a815-d82a5921ad92" width="100%">

<img src="https://github.com/user-attachments/assets/a1919dad-ab5d-48a6-a4a9-39dde76a5c12" width="49%"> <img src="https://github.com/user-attachments/assets/18da92cc-ae8a-4dfe-b049-a858a8ea77f2" width="49%">

### 결과 해석과 한계
학습이 끝난 뒤 학습에 쓰지 않은 **별도 주행 영상 20개**에 모델을 적용해 탐지 결과를 확인했습니다.
이후 결과를 다시 검토하면서, 데이터가 **같은 주행 영상에서 뽑은 연속 프레임**이라 무작위로 나누면 학습용과 검증용에 거의 같은 장면이 함께 들어갈 수 있다는 점을 확인했습니다. 이 경우 검증 점수가 실제 성능보다 높게 나옵니다.
그래서 다음 단계로 **영상 단위로 학습 / 검증 / 테스트를 나눠 재평가**할 계획입니다.

---

## 탐지 영상

- [테스트 영상 탐지 결과 (YouTube)](https://youtu.be/D4pHk0_oL5w)
- [Jetson Nano 실시간 탐지 (YouTube)](https://youtu.be/C-sSawc2YxE)
- [원본 주행 영상 (YouTube)](https://youtu.be/28CcGXX3-3A)

https://github.com/user-attachments/assets/c13e3c1f-cea9-4594-849c-3d9fb3b3830f

---

## 진행 과정

### 1. 데이터 수집
고속도로 주행 영상을 촬영하고, YOLOv5 입력에 맞게 640×640 해상도로 변환했습니다.

### 2. 라벨링
[DarkLabel](https://github.com/darkpgmr/DarkLabel)로 영상을 프레임 단위 이미지로 나누고, 표지판에 바운딩 박스를 그려 YOLO 형식 라벨을 만들었습니다. 탐지 대상이 하나라 클래스는 `sign` 하나로 두었습니다.

<img src="https://github.com/user-attachments/assets/fd294b2c-770e-481c-87a4-0191cdfe628e" width="80%">

### 3. 학습 / 검증 분할
라벨링한 이미지 중 약 30%를 무작위로 검증 세트로 옮겼습니다 (학습 888장 / 검증 267장).

### 4. 학습
```bash
git clone https://github.com/ultralytics/yolov5
cd yolov5 && pip install -r requirements.txt

python train.py --img 512 --batch 16 --epochs 300 \
  --data data.yaml --weights yolov5n.pt --cache
```
| 옵션 | 값 | 이유 |
|---|---|---|
| `--weights` | `yolov5n.pt` | Jetson Nano에서 실시간으로 돌리기 위해 가장 가벼운 모델 선택 |
| `--img` | 512 | 정확도와 속도의 절충 |
| `--epochs` | 300 | 작은 데이터셋에서 충분히 수렴하도록 (약 1.4시간) |

### 5. 탐지
```bash
python detect.py --weights runs/train/exp/weights/best.pt \
  --img 512 --conf 0.1 --source <테스트 영상>
```
학습에 쓰지 않은 주행 영상 20개에 적용해 결과 영상을 만들고, 같은 가중치를 Jetson Nano에 올려 실시간 탐지를 확인했습니다.

전체 과정은 [`yolov5_training.ipynb`](yolov5_training.ipynb)에 있습니다.

---

## 한계와 다음 단계

- **데이터 분할:** 연속 프레임을 무작위로 나눠 검증 점수가 높게 나왔을 가능성이 있습니다 → 영상 단위 분할로 재평가
- **날씨:** 흐린 날은 안정적이었지만 폭우에서는 성능이 떨어졌습니다 → 다양한 날씨 영상 추가
- **클래스:** 표지판 종류를 구분하지 않습니다 → 속도 제한 · 방향 안내 등 종류별 클래스로 확장
- **최적화:** ONNX · TensorRT 변환과 양자화로 Jetson Nano 추론 속도를 더 끌어올릴 계획입니다
