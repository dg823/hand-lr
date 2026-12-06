# 왼손·오른손 분류 앱

손 사진을 넣으면 **왼손인지 오른손인지** 알려주는 로컬 웹앱이다.
컴퓨터비전응용(2026) 팀 프로젝트, 6조 신동현·이동건.

- 기획서: https://claude.ai/artifact/W5QnA8RHiH857VxBHAYMLS
- 기획 발표 자료: [docs/기획발표.pptx](docs/기획발표.pptx)
- 최종 발표 자료: [docs/최종발표.pptx](docs/최종발표.pptx) (발표 5분 + 데모 2분, 발표자 노트 포함)
- 최종 발표·즉석 촬영 데모: 2026년 12월 7일

## 왜 이 문제인가

왼손과 오른손은 서로의 거울상이다. 색이나 질감이 아니라 엄지의 위치, 손바닥인지 손등인지 같은 **구조**를 봐야 구분할 수 있다. 위치 관계를 학습하는 CNN을 시험하기 좋은 과제다.

## 기능

- 사진 업로드 또는 웹캠 촬영
- 판정 결과(왼손 / 오른손)와 확률 표시
- 확률이 낮으면(예: 60% 미만) 손을 화면 가운데에 크게 다시 찍도록 안내

## 목표

| 지표 | 목표 |
| --- | --- |
| 직접 촬영 test 정확도 (데모 기준) | 95% 이상 |
| 11k Hands test 정확도 | 95% 이상 |
| 사진 1장 추론 시간 (CPU) | 1초 이내 |

## 소프트웨어 구성

서버 없이 노트북 한 대에서 도는 Gradio 웹앱이다.

1. **입력**: 사진 업로드 또는 웹캠 (`mirror_webcam=False`로 좌우 반전을 끈다)
2. **전처리**: 학습과 같은 Resize(256) → CenterCrop(224) → Normalize(0.5, 0.5)
3. **모델**: 학습한 가중치(`models/best.pt`)로 추론, softmax로 확률 계산
4. **출력**: 판정과 확률 막대

```
hand-lr/
  app.py                 # Gradio 웹앱
  scripts/prepare_data.py  # 데이터를 left/right 폴더로 정리하고 사람 단위로 분할
  docs/                  # 발표 자료
  notebooks/             # 실험 노트북
  results/               # 학습곡선, 비교표, 혼동행렬
  models/best.pt         # 최종 가중치 (GitHub Release로 배포, 저장소에는 올리지 않음)
  models/best.json       # 최종 모델 설정
  data/mine/             # 팀원이 직접 찍은 손 사진 (저장소에 포함)
  data/                  # 그 밖의 데이터: 11k Hands, 분할 결과 (저장소에 올리지 않음)
```

## 데이터

| 데이터 | 양 | 배경 | 역할 |
| --- | --- | --- | --- |
| 직접 촬영 | 100장 (2명 × 양손 × 손등·손바닥) | 집·강의실 등 여러 곳 | 50장은 학습, 50장은 데모 기준 최종 test |
| [11k Hands](https://sites.google.com/view/11khands) | 11,076장 (189명) | 흰 배경 | 기본 학습 데이터 |

### 직접 촬영 방법

- 스마트폰 **후면 카메라**로 찍는다. 전면 카메라는 사진이 좌우 반전돼 저장될 수 있다.
- 손이 화면 가운데에 크게 오게, 손등·손바닥 모두, 손가락 모양·각도·배경·조명을 바꿔 가며 찍는다.
- `data/mine/left`, `data/mine/right`로 나누고, 찍은 사람·날짜를 파일명에 남긴다.
- 직접 찍은 사진은 팀원 동의하에 저장소에 함께 올린다. 누구나 같은 데이터로 결과를 다시 확인할 수 있다.
- test 50장은 다른 날·다른 장소에서 따로 찍고, 최종 평가 전까지 쓰지 않는다.

### 공개 데이터 받기

- **11k Hands**: 프로젝트 페이지에서 이미지 zip(632MB)과 `HandInfo.csv`를 받는다. `aspectOfHand` 열(dorsal/palmar + left/right)이 라벨이다. 학술 목적으로만 이용할 수 있다.

### 분할

같은 사람의 손이 train과 test에 함께 들어가지 않게 한다. 11k는 `id`(피험자) 기준으로 70 / 15 / 15%, 직접 촬영은 찍은 사람·날짜 단위로 나눈다.

`data/`에 `Hands.zip`과 `HandInfo.csv`를 넣고 실행한다. 짧은 변을 320으로 줄여 `data/split/`에 저장한다.

```
python scripts/prepare_data.py
python scripts/prepare_data.py --no-accessories   # 실험 6용, data/split_noacc/
```

| 묶음 | train | val | test |
| --- | --- | --- | --- |
| 11k (left / right) | 3,788 / 4,064 (132명) | 884 / 929 (28명) | 699 / 712 (29명) |
| 직접 촬영 (left / right) | DH 25 / 25 | | DG 25 / 25 |

결과 폴더는 `ImageFolder`로 바로 읽는다. 라벨은 left = 0, right = 1이다.

> 11k 사진은 손가락이 **아래**를 향하고, 직접 찍은 사진은 **위**를 향한다. 회전(`RandomRotation`, 180도 회전)은 왼손·오른손을 바꾸지 않으므로 증강에 써도 된다. 상하 반전만 하면 거울상이 되어 라벨이 바뀐다.

## 실험

| 실험 | 우선순위 | 비교 조건 |
| --- | --- | --- |
| 1. 모델 선택 | 필수 | 직접 만든 CNN vs ResNet-18 vs VGG-19-BN (파인튜닝 / 전이학습) |
| 2. 좌우 반전 증강 | 필수 | 반전 없음 / RandomHorizontalFlip / 반전 + 라벨 교환 |
| 3. 학습 데이터 구성 | 필수 | 11k만 / 11k + 직접 촬영 50장 → 둘 다 직접 촬영 test로 평가 |
| 4. CNN 구조 | 선택 | conv1 채널 16 / 32 / 48, 커널 3 / 5 / 7 |
| 5. 튜닝 기법 | 선택 | Momentum / Adam, Dropout·BN |
| 6. 액세서리 | 선택 | 전체 11k vs 액세서리 없는 7,338장 |

> 주의: 이미지 분류에서 흔히 쓰는 좌우 반전 증강 `transforms.RandomHorizontalFlip()`은 왼손 사진을 오른손 모양으로 바꿔 라벨을 망가뜨린다. 실험 2 말고는 쓰지 않는다.

### 공통 설정

- 배치 32, SGD(Momentum 0.9) lr 0.001, 5 에폭, 혼합 정밀도(AMP), RTX 4060 Ti
- 증강: 회전(180도 이내)과 색 변화. 11k는 손가락이 아래, 직접 촬영은 위를 향하기 때문이다
- 평가: 11k test(피험자 29명, 1,411장)와 직접 촬영 test(DG 50장, 학습에 한 번도 안 씀)
- 노트북: `notebooks/exp1_model.ipynb` ~ `exp6_accessories.ipynb`, 공통 코드는 `notebooks/common.py`

> 직접 촬영 test는 50장이라 1장이 2%p다. 같은 설정을 다시 돌려도 ±10%p 정도 흔들렸다(VGG-19-BN 파인튜닝: 90% → 78%). 몇 %p 차이보다 **큰 차이**만 믿는다.

### 실험 1. 모델 선택

| 모델 | 11k test | 직접 촬영 test | 학습 시간 |
| --- | --- | --- | --- |
| 직접 만든 CNN (lr 0.001, 5 에폭) | 52.9% | 44% | 1.8분 |
| 직접 만든 CNN (lr 0.01, 20 에폭) | 49.3% | 50% | 5.3분 |
| ResNet-18 파인튜닝 | 99.4% | 68% | 0.6분 |
| ResNet-18 전이학습 | 59.7% | 54% | 0.6분 |
| **VGG-19-BN 파인튜닝** | **99.7%** | **78%** | 5.0분 |
| VGG-19-BN 전이학습 | 68.4% | 38% | 1.9분 |

- **파인튜닝만 된다.** 전이학습은 60~70%에 그쳤다. ImageNet 모델은 좌우 반전 증강으로 학습돼 특징이 왼쪽·오른쪽을 잘 구분하지 않기 때문으로 보인다. 앞쪽 층까지 다시 학습해야 거울상을 구분하는 특징이 생긴다
- **처음부터 학습한 CNN은 20 에폭에도 거의 찍기 수준**이었다. 훈련 정확도가 50%에서 60%로 천천히 오르는 중이라 훨씬 오래 학습해야 한다. 사전학습의 효과가 가장 크다
- 11k test는 99%인데 직접 촬영 test는 68~78%다. 흰 배경 11k와 실제 사진의 차이(배경, 조명, 손 모양)가 크다

### 실험 2. 좌우 반전 증강 (VGG-19-BN 파인튜닝)

| 방법 | 11k test | 직접 촬영 test |
| --- | --- | --- |
| 반전 없음 | 99.7% | 78% |
| RandomHorizontalFlip (라벨 그대로) | 92.5% | 60% |
| **반전 + 라벨 교환** | **99.8%** | **80%** |

- 흔히 쓰는 `RandomHorizontalFlip`은 절반을 **틀린 라벨**로 만들어 정확도가 크게 떨어졌다
- 뒤집으면서 라벨도 바꾸면 데이터가 두 배가 되는 효과가 있다. 반전 없음보다 약간 좋거나 비슷하다

### 실험 3. 학습 데이터 구성 (VGG-19-BN 파인튜닝, 반전 + 라벨 교환)

| 학습 데이터 | 11k test | 직접 촬영 test |
| --- | --- | --- |
| 11k만 | 99.8% | 80% |
| **11k + 직접 촬영 50장(DH)** | **100%** | **84%** |

- 실제 사진 50장만 더해도 다른 사람(DG)의 사진에서 정확도가 올랐다

### 실험 4. CNN 구조 (직접 만든 CNN, lr 0.01, 20 에폭)

| 설정 | 11k test | 직접 촬영 test |
| --- | --- | --- |
| 채널 16, 커널 3 | 49.8% | 44% |
| 채널 32, 커널 3 | 49.3% | 50% |
| 채널 48, 커널 3 | 63.7% | 50% |
| 채널 32, 커널 5 | 49.7% | 50% |
| 채널 32, 커널 7 | 51.2% | 50% |

- 채널 48만 11k에서 조금 배우기 시작했다. 20 에폭으로는 구조 차이보다 **학습 부족**이 더 크다

### 실험 5. 튜닝 기법 (직접 만든 CNN, 20 에폭)

| 설정 | 11k test | 직접 촬영 test |
| --- | --- | --- |
| Momentum + Dropout + BN | 49.3% | 50% |
| Adam | 49.5% | 50% |
| Dropout 제거 | 64.7% | 54% |
| BN 제거 | 50.5% | 50% |

- 학습이 덜 된 상태라 Dropout을 빼야 더 빨리 배웠다. Dropout은 과학습 대책이라 아직 과학습 전인 모델에는 오히려 방해가 된다

### 실험 6. 액세서리 (VGG-19-BN 파인튜닝)

| 학습 데이터 | 11k test | 직접 촬영 test |
| --- | --- | --- |
| 11k 전체 (7,852장) | 99.7% | 78% |
| 액세서리·매니큐어 없는 사진만 (5,374장) | 99.6% | 86% |

- 사진이 30% 적은데도 직접 촬영 test는 비슷하거나 더 좋았다. 반지·시계 대신 손 모양을 보게 된 것으로 볼 수 있지만, 위 주의처럼 흔들림 범위 안이다

### 최종 모델

VGG-19-BN 파인튜닝 + 반전·라벨 교환 + 11k와 직접 촬영 50장(DH), **10 에폭** (`notebooks/final_model.ipynb`)

| 지표 | 목표 | 결과 |
| --- | --- | --- |
| 직접 촬영 test (DG 50장) | 95% | **94%** (50장 중 47장) |
| 11k test | 95% | **99.7%** |
| CPU 추론 시간 | 1초 이내 | **0.1초** |

틀린 3장은 모두 오른손 손등에서 손가락 2~3개만 펴거나 주먹을 쥔 사진이다(`results/final_wrong_mine.png`). 11k에는 손을 편 사진만 있어서 이런 손 모양을 배우지 못했다. 데모에서는 **손을 활짝 펴고** 찍는다.

| 11k test | 직접 촬영 test |
| --- | --- |
| ![](results/final_cm_11k.png) | ![](results/final_cm_mine.png) |

## 실행 방법

```
python -m venv venv
venv\Scripts\activate
pip install numpy matplotlib pandas torch torchvision torchinfo jupyter ipykernel gradio
```

최종 가중치는 [Releases](https://github.com/dg823/hand-lr/releases)에서 `best.pt`(약 530MB)를 받아 `models/`에 넣는다. 불러오는 방법:

```python
import torch, torch.nn as nn
from torchvision import models, transforms

net = models.vgg19_bn()
net.classifier[6] = nn.Linear(4096, 2)
net.avgpool = nn.Identity()          # 학습 때와 똑같이 바꿔야 가중치가 맞는다
net.load_state_dict(torch.load('models/best.pt', map_location='cpu', weights_only=True))
net.eval()

transform = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224),
    transforms.ToTensor(), transforms.Normalize(0.5, 0.5)])
# 출력 0 = 왼손, 1 = 오른손
prob = torch.softmax(net(transform(img.convert('RGB')).unsqueeze(0)), 1)[0]
```

휴대폰 사진은 `PIL.ImageOps.exif_transpose(img)`로 회전 정보를 먼저 바로잡는다.

앱 실행 (`app.py`와 `models/best.pt`가 준비된 뒤):

```
python app.py
```

브라우저에서 터미널에 나오는 로컬 주소(기본 http://127.0.0.1:7860)를 연다.

## 데모 화면

앱이 완성되면 스크린샷을 넣는다.

## 참고

- Afifi, 11K Hands ([arXiv 1711.04322](https://arxiv.org/abs/1711.04322))