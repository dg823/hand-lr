"""실험 노트북들이 함께 쓰는 코드: 데이터, 모델, 학습(fit), 평가.

게임 등 다른 프로그램과 GPU를 나눠 쓰도록
- 혼합 정밀도(AMP)로 메모리를 줄이고
- 배치 32로 고정하고
- VRAM 상한(VRAM_LIMIT_GB)을 건다.
"""
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, ConcatDataset
from torchvision import models

ROOT = Path(__file__).resolve().parent.parent
SPLIT = ROOT / "data" / "split"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
RESULTS.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

CLASSES = ["left", "right"]   # ImageFolder 라벨: left = 0, right = 1
BATCH_SIZE = 32
VRAM_LIMIT_GB = 7.5

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def setup_device():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        torch.cuda.set_per_process_memory_fraction(min(1.0, VRAM_LIMIT_GB / total))
        torch.backends.cudnn.benchmark = True
    try:  # CPU 우선순위를 낮춰 게임이 먼저 돌게 한다
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass
    return device


def torch_seed(seed=123):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)


# 전처리: README와 같은 Resize(256) → CenterCrop(224) → Normalize(0.5, 0.5)
# 11k는 손가락이 아래, 직접 찍은 사진은 위를 향하므로 회전 증강을 쓴다.
# 회전은 왼손·오른손을 바꾸지 않는다. 좌우 반전은 라벨을 바꾸므로 쓰지 않는다.
def make_transforms(flip=False):
    train = [
        transforms.Resize(256),
        transforms.RandomRotation(180),
        transforms.CenterCrop(224),
        transforms.ColorJitter(0.3, 0.3, 0.3),
    ]
    if flip:
        train.append(transforms.RandomHorizontalFlip(p=0.5))
    train += [transforms.ToTensor(), transforms.Normalize(0.5, 0.5)]
    test = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(0.5, 0.5),
    ]
    return transforms.Compose(train), transforms.Compose(test)


class FlipSwap(torch.utils.data.Dataset):
    """실험 2용: 절반 확률로 좌우 반전하고 라벨도 바꾼다. 왼손을 뒤집으면 오른손 모양이 되기 때문이다."""

    def __init__(self, root, transform):
        self.base = datasets.ImageFolder(root)
        self.transform = transform

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        img, label = self.base[i]
        if torch.rand(1).item() < 0.5:
            img = transforms.functional.hflip(img)
            label = 1 - label
        return self.transform(img), label


def make_loaders(use_mine_train=False, flip="none", split_dir=SPLIT, num_workers=4):
    """flip: none(반전 없음), flip(반전만, 라벨 그대로), flip_swap(반전 + 라벨 교환)"""
    tf_train, tf_test = make_transforms(flip == "flip")

    def train_folder(root):
        if flip == "flip_swap":
            return FlipSwap(root, tf_train)
        return datasets.ImageFolder(root, transform=tf_train)

    train_set = train_folder(split_dir / "11k" / "train")
    if use_mine_train:
        train_set = ConcatDataset([train_set, train_folder(SPLIT / "mine" / "train")])
    val_set = datasets.ImageFolder(split_dir / "11k" / "val", transform=tf_test)
    test_11k = datasets.ImageFolder(split_dir / "11k" / "test", transform=tf_test)
    test_mine = datasets.ImageFolder(SPLIT / "mine" / "test", transform=tf_test)

    kw = dict(batch_size=BATCH_SIZE, num_workers=num_workers, pin_memory=True,
              persistent_workers=num_workers > 0)
    return (DataLoader(train_set, shuffle=True, **kw),
            DataLoader(val_set, shuffle=False, **kw),
            DataLoader(test_11k, shuffle=False, **kw),
            DataLoader(test_mine, shuffle=False, **kw))


class CNN(nn.Module):
    """직접 만든 CNN: (합성곱 → BN → ReLU) × 2 → MaxPool 블록 4개 → 적응형 평균 풀링 → 선형"""

    def __init__(self, n_output=2, n_hidden=32, kernel_size=3, bn=True, dropout=True):
        super().__init__()
        pad = kernel_size // 2
        norm = (lambda c: nn.BatchNorm2d(c)) if bn else (lambda c: nn.Identity())
        layers, c_in = [], 3
        for c_out in [n_hidden, n_hidden * 2, n_hidden * 4, n_hidden * 8]:
            layers += [nn.Conv2d(c_in, c_out, kernel_size, padding=pad), norm(c_out), nn.ReLU(inplace=True),
                       nn.Conv2d(c_out, c_out, kernel_size, padding=pad), norm(c_out), nn.ReLU(inplace=True),
                       nn.MaxPool2d(2, 2)]
            c_in = c_out
        self.features = nn.Sequential(*layers)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(nn.Dropout(0.5) if dropout else nn.Identity(), nn.Linear(c_in, n_output))

    def forward(self, x):
        x = self.avgpool(self.features(x))
        return self.classifier(x.view(x.shape[0], -1))


def make_model(name, n_output=2, **cnn_kwargs):
    """name: cnn, resnet18_ft, resnet18_tl, vgg19bn_ft, vgg19bn_tl (ft 파인튜닝, tl 전이학습)
    반환: (모델, 학습할 파라미터)"""
    if name == "cnn":
        net = CNN(n_output, **cnn_kwargs)
        return net, net.parameters()

    if name.startswith("resnet18"):
        net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        if name.endswith("_tl"):
            for p in net.parameters():
                p.requires_grad = False
        net.fc = nn.Linear(net.fc.in_features, n_output)       # 최종 레이어 교체
        return net, (net.fc.parameters() if name.endswith("_tl") else net.parameters())

    if name.startswith("vgg19bn"):
        net = models.vgg19_bn(weights=models.VGG19_BN_Weights.IMAGENET1K_V1)
        if name.endswith("_tl"):
            for p in net.parameters():
                p.requires_grad = False
        in_features = net.classifier[6].in_features
        net.classifier[6] = nn.Linear(in_features, n_output)  # 최종 레이어 교체
        net.avgpool = nn.Identity()                            # 224 입력 → 이미 7x7
        return net, (net.classifier[6].parameters() if name.endswith("_tl") else net.parameters())

    raise ValueError(name)


def fit(net, optimizer, criterion, num_epochs, train_loader, test_loader, device, history):
    """수업의 fit과 같고, 혼합 정밀도(AMP)만 추가했다."""
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    base_epochs = len(history)
    for epoch in range(base_epochs, num_epochs + base_epochs):
        start = time.time()
        train_loss = train_acc = val_loss = val_acc = 0

        net.train()
        count = 0
        for inputs, labels in train_loader:
            count += len(labels)
            inputs, labels = inputs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad()
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                outputs = net(inputs)
                loss = criterion(outputs, labels)
            train_loss += loss.item() * len(labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_acc += (outputs.argmax(1) == labels).sum().item()
        avg_train_loss, avg_train_acc = train_loss / count, train_acc / count

        avg_val_loss, avg_val_acc = evaluate(net, criterion, test_loader, device)
        print(f"Epoch [{epoch+1}/{num_epochs+base_epochs}], loss: {avg_train_loss:.5f} acc: {avg_train_acc:.5f} "
              f"val_loss: {avg_val_loss:.5f}, val_acc: {avg_val_acc:.5f}  ({time.time()-start:.0f}초)", flush=True)
        item = np.array([epoch + 1, avg_train_loss, avg_train_acc, avg_val_loss, avg_val_acc])
        history = np.vstack((history, item))
    return history


@torch.no_grad()
def evaluate(net, criterion, loader, device, return_preds=False):
    net.eval()
    total_loss = correct = count = 0
    preds, trues = [], []
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            outputs = net(inputs)
            loss = criterion(outputs, labels)
        total_loss += loss.item() * len(labels)
        p = outputs.argmax(1)
        correct += (p == labels).sum().item()
        count += len(labels)
        preds.append(p.cpu()); trues.append(labels.cpu())
    if return_preds:
        return total_loss / count, correct / count, torch.cat(trues).numpy(), torch.cat(preds).numpy()
    return total_loss / count, correct / count


def evaluate_history(history, title="", save_path=None):
    print(f"초기상태 : 손실 : {history[0,3]:.5f}  정확도 : {history[0,4]:.5f}")
    print(f"최종상태 : 손실 : {history[-1,3]:.5f}  정확도 : {history[-1,4]:.5f}")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(history[:, 0], history[:, 1], "b", label="훈련")
    ax[0].plot(history[:, 0], history[:, 3], "k", label="검증")
    ax[0].set_xlabel("반복 횟수"); ax[0].set_ylabel("손실"); ax[0].set_title(f"학습 곡선(손실) {title}"); ax[0].legend()
    ax[1].plot(history[:, 0], history[:, 2], "b", label="훈련")
    ax[1].plot(history[:, 0], history[:, 4], "k", label="검증")
    ax[1].set_xlabel("반복 횟수"); ax[1].set_ylabel("정확도"); ax[1].set_title(f"학습 곡선(정확도) {title}"); ax[1].legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120)
    plt.show()


def run_experiment(name, loaders, device, num_epochs=5, lr=0.001, tag=None, opt="sgd", cnn_kwargs=None):
    """모델 하나를 학습하고 11k test, 직접 촬영 test 정확도를 돌려준다.
    opt: sgd(Momentum 0.9) 또는 adam"""
    tag = tag or name
    train_loader, val_loader, test_11k, test_mine = loaders
    torch_seed()
    net, params = make_model(name, **(cnn_kwargs or {}))
    net = net.to(device)
    criterion = nn.CrossEntropyLoss()
    if opt == "adam":
        optimizer = optim.Adam(params, lr=lr)
    else:
        optimizer = optim.SGD(params, lr=lr, momentum=0.9)
    history = np.zeros((0, 5))

    start = time.time()
    history = fit(net, optimizer, criterion, num_epochs, train_loader, val_loader, device, history)
    minutes = (time.time() - start) / 60
    evaluate_history(history, tag, RESULTS / f"{tag}_curve.png")

    _, acc_11k = evaluate(net, criterion, test_11k, device)
    _, acc_mine = evaluate(net, criterion, test_mine, device)
    torch.save(net.state_dict(), MODELS / f"{tag}.pt")
    peak = torch.cuda.max_memory_allocated() / 1024**3 if device.type == "cuda" else 0
    torch.cuda.reset_peak_memory_stats() if device.type == "cuda" else None
    print(f"[{tag}] 11k test {acc_11k:.4f} / 직접 촬영 test {acc_mine:.4f} / {minutes:.1f}분 / 최대 VRAM {peak:.2f}GB")
    return dict(tag=tag, model=name, val_acc=history[-1, 4], test_11k=acc_11k, test_mine=acc_mine,
                minutes=round(minutes, 1), vram_gb=round(peak, 2))


def plot_confusion(trues, preds, title, save_path=None):
    """혼동행렬: 행은 정답, 열은 예측"""
    cm = np.zeros((2, 2), dtype=int)
    for t, p in zip(trues, preds):
        cm[t, p] += 1
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["왼손", "오른손"]); ax.set_xlabel("예측")
    ax.set_yticks([0, 1]); ax.set_yticklabels(["왼손", "오른손"]); ax.set_ylabel("정답")
    ax.set_title(title)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120)
    plt.show()
    return cm
