# 왼손·오른손 이진분류

손 이미지 한 장을 보고 왼손(left)인지 오른손(right)인지 분류한다. 흰 배경의 11k Hands로 학습·비교하고, 배경이 다양한 HaGRID로 실제 환경에서도 되는지 확인한다. 컴퓨터비전응용 수업 8~12장에서 배운 모델과 튜닝 기법을 같은 데이터에서 비교한다.

- 기획서: https://claude.ai/artifact/W5QnA8RHiH857VxBHAYMLS
- 목표: 피험자 단위로 나눈 test 정확도 95% 이상

## 데이터

[11k Hands](https://sites.google.com/view/11khands) (Afifi, 2019): 190명, 11,076장, 1600×1200 px.
`HandInfo.csv`의 `aspectOfHand` 열(dorsal/palmar + left/right)을 라벨로 쓴다.

데이터는 저장소에 올리지 않는다. 프로젝트 페이지에서 이미지 zip과 `HandInfo.csv`를 받아 `data/`에 둔다.

```
data/
  Hands/            # 원본 이미지 (압축 해제)
  HandInfo.csv
  hands/            # 분할 스크립트가 만드는 ImageFolder 구조
    train/left  train/right
    val/left    val/right
    test/left   test/right
```

분할은 `id`(피험자) 기준 70 / 15 / 15%로, 같은 사람이 train과 test에 함께 들어가지 않게 한다.

### HaGRID (배경 다양, 일반화 확인용)

[HaGRID](https://github.com/hukenovs/hagrid) v1 (CC BY-SA 4.0 변형): 사람마다 다른 장소에서 찍은 손 제스처 사진.
주석의 `leading_hand`(left/right)를 라벨로, `bboxes`로 손 영역만 잘라 쓴다. v2 README의 주석 설명에는 `leading_hand`가 없어서 [Hagrid_v1 브랜치](https://github.com/hukenovs/hagrid/tree/Hagrid_v1)의 자료를 받는다.

- 기본: v1 `subsample`(약 1,800장, 2.5GB) + `ann_subsample`(1.2MB)
- 확장: [HaGRID Sample 30k 384p](https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p) (31,833장)

잘라낸 손은 `data/hagrid/left`, `data/hagrid/right`에 저장하고 `user_id` 기준으로 분할한다. 잘라낸 사진 50장 정도를 직접 보고 좌우 라벨이 맞는지 확인한다.

## 실험

| 실험 | 수업 | 비교 조건 |
| --- | --- | --- |
| A | 8·9장 | 전결합(MLP) vs CNN |
| B | 9장 | conv1 채널 수 16 / 32 / 48 |
| C | 9장 | 커널 크기 3 / 5 / 7 |
| D | 10장 | 층 늘리기 → Momentum / Adam → Dropout·BN → 데이터 증강 |
| E | 10장 응용 | 좌우 반전 없음 / 반전 / 반전 + 라벨 교환 |
| F | 11·12장 | ResNet-18 / VGG-19-BN × 파인튜닝 / 전이학습 |
| G (선택) | 12장 응용 | 액세서리 없는 데이터, 손등/손바닥별 비교 |
| H | 12장 응용 | 11k만 학습 vs 11k + HaGRID 학습 → HaGRID test로 평가 |

> 주의: 교재 코드의 `transforms.RandomHorizontalFlip()`은 왼손을 오른손으로 바꿔 라벨을 망가뜨린다. 실험 E 말고는 쓰지 않는다.

## 폴더

- `scripts/` 데이터 분할 등 파이썬 스크립트
- `notebooks/` 실험 노트북 (실험별 .ipynb)
- `results/` 학습곡선, 비교표, 혼동행렬 이미지

## 환경

```
python -m venv venv
venv\Scripts\activate
pip install numpy matplotlib torch torchvision torchinfo jupyter ipykernel pandas
git clone https://github.com/wikibook/pythonlibs.git
```
