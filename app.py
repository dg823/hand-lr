"""왼손·오른손 분류 앱 (Gradio, 로컬 실행)

실행
  python app.py
브라우저에서 http://127.0.0.1:7860 을 연다.

준비물
  models/best.pt   GitHub Release v1.0에서 받는다 (README '실행 방법')
  models/best.json 모델 설정 (저장소에 포함)

전처리는 학습과 똑같이 맞춘다.
  scripts/prepare_data.py : EXIF 회전 보정 → RGB → 짧은 변 320으로 축소 → JPEG(92) 저장
  notebooks/common.py     : Resize(256) → CenterCrop(224) → ToTensor → Normalize(0.5, 0.5)
"""
import argparse
import io
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "models" / "best.pt"
CONFIG = ROOT / "models" / "best.json"

LABELS_KO = ["왼손", "오른손"]   # 출력 0 = left, 1 = right
LOW_CONF = 0.60                  # 이보다 낮으면 다시 찍도록 안내
PREP_SIZE = 320                  # prepare_data.py의 --size 기본값

TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(0.5, 0.5),
])


def load_model():
    if not WEIGHTS.exists():
        raise SystemExit(
            "models/best.pt가 없다. https://github.com/dg823/hand-lr/releases 에서 받아 models/에 넣는다.")
    net = models.vgg19_bn()
    net.classifier[6] = nn.Linear(4096, 2)
    net.avgpool = nn.Identity()  # 학습 때와 똑같이 바꿔야 가중치가 맞는다
    net.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    net.eval()
    return net


def load_image(src):
    """파일 경로 또는 PIL 이미지 → 학습 데이터와 같은 상태의 RGB 이미지"""
    im = src if isinstance(src, Image.Image) else Image.open(src)
    im = ImageOps.exif_transpose(im).convert("RGB")  # 휴대폰 사진 회전 보정
    if min(im.size) > PREP_SIZE:
        scale = PREP_SIZE / min(im.size)
        im = im.resize((round(im.width * scale), round(im.height * scale)), Image.BICUBIC)
    # 학습 이미지는 JPEG(quality 92)로 다시 저장된 것이라 똑같이 한 번 거친다.
    # 경계에 있는 사진은 이 차이로도 판정이 바뀐다 (직접 촬영 test 45/50 → 47/50, 노트북 결과와 일치)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=92)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


@torch.no_grad()
def predict_probs(net, im):
    """RGB 이미지 → [왼손 확률, 오른손 확률]"""
    x = TRANSFORM(im).unsqueeze(0)
    return torch.softmax(net(x), 1)[0].tolist()


CSS = """
.gradio-container { max-width: 1080px !important; margin: 0 auto !important; }
footer { display: none !important; }

/* 상단 소개 */
#hero {
  padding: 28px 32px; border-radius: 20px; margin-bottom: 8px;
  background: linear-gradient(135deg, #2563eb 0%, #7c3aed 55%, #ea580c 100%);
  color: #fff;
}
#hero h1 { margin: 0 0 6px; font-size: 2rem; font-weight: 800; letter-spacing: -0.02em; color: #fff; }
#hero p { margin: 0; font-size: 1.02rem; opacity: 0.92; color: #fff; }
#hero .chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 16px; }
#hero .chip {
  background: rgba(255,255,255,0.18); border: 1px solid rgba(255,255,255,0.35);
  padding: 5px 12px; border-radius: 999px; font-size: 0.88rem; color: #fff;
}

/* 결과 카드 */
.result-card {
  border-radius: 18px; padding: 26px 24px; text-align: center;
  border: 2px solid var(--border-color-primary); min-height: 250px;
  display: flex; flex-direction: column; justify-content: center; gap: 10px;
}
.result-card .badge {
  width: 84px; height: 84px; border-radius: 50%; margin: 0 auto;
  display: flex; align-items: center; justify-content: center;
  font-size: 2.6rem; font-weight: 800; color: #fff;
}
.result-card .verdict { font-size: 2.3rem; font-weight: 800; letter-spacing: -0.02em; }
.result-card .conf { font-size: 1.05rem; opacity: 0.8; }
.result-card .hint { font-size: 0.98rem; line-height: 1.5; }
.result-card.left  { border-color: #2563eb; background: rgba(37,99,235,0.07); }
.result-card.left .badge { background: #2563eb; }
.result-card.left .verdict { color: #2563eb; }
.result-card.right { border-color: #ea580c; background: rgba(234,88,12,0.07); }
.result-card.right .badge { background: #ea580c; }
.result-card.right .verdict { color: #ea580c; }
.result-card.unsure { border-color: #64748b; border-style: dashed; background: rgba(100,116,139,0.08); }
.result-card.unsure .badge { background: #64748b; }
.result-card.empty { border-style: dashed; opacity: 0.75; }
.result-card.empty .badge { background: var(--neutral-400); font-size: 2.2rem; }

/* 왼손·오른손 확률 막대 */
.split-bar { display: flex; height: 14px; border-radius: 999px; overflow: hidden; margin: 6px 8px 0; }
.split-bar .l { background: #2563eb; }
.split-bar .r { background: #ea580c; }
.split-legend { display: flex; justify-content: space-between; font-size: 0.88rem; margin: 2px 8px 0; opacity: 0.85; }
.result-card .meta { font-size: 0.8rem; opacity: 0.6; margin-top: 4px; }

#info-foot { text-align: center; font-size: 0.85rem; opacity: 0.65; margin-top: 10px; }
"""


def result_html(probs=None, flip=False, ms=None):
    """결과 카드 HTML. probs가 없으면 빈 카드"""
    if probs is None:
        return ('<div class="result-card empty"><div class="badge">?</div>'
                '<div class="hint">사진을 올리거나 웹캠으로 찍으면<br>여기에 결과가 나와요.</div></div>')
    k = int(probs[1] > probs[0])
    conf = probs[k]
    bar = (f'<div class="split-bar"><div class="l" style="width:{probs[0]*100:.1f}%"></div>'
           f'<div class="r" style="width:{probs[1]*100:.1f}%"></div></div>'
           f'<div class="split-legend"><span>왼손 {probs[0]*100:.1f}%</span>'
           f'<span>오른손 {probs[1]*100:.1f}%</span></div>')
    meta = f"추론 {ms:.0f} ms · CPU" + (" · 웹캠 좌우 반전 보정 켜짐" if flip else "")
    if conf < LOW_CONF:
        return (f'<div class="result-card unsure"><div class="badge">!</div>'
                f'<div class="verdict">잘 모르겠어요</div>'
                f'<div class="hint">손을 <b>활짝 펴서</b> 화면 <b>가운데에 크게</b> 오도록<br>다시 찍어 주세요.</div>'
                f'{bar}<div class="meta">{meta}</div></div>')
    cls, letter = ("left", "L") if k == 0 else ("right", "R")
    return (f'<div class="result-card {cls}"><div class="badge">{letter}</div>'
            f'<div class="verdict">{LABELS_KO[k]}</div>'
            f'<div class="conf">확신도 {conf*100:.1f}%</div>'
            f'{bar}<div class="meta">{meta}</div></div>')


def make_theme():
    import gradio as gr
    return gr.themes.Soft(
        primary_hue="indigo", neutral_hue="slate", radius_size="lg",
        font=["Pretendard", "Malgun Gothic", "Apple SD Gothic Neo", "system-ui", "sans-serif"])


def build_ui(net, config, webcam_flip=True):
    import gradio as gr

    def classify(path, flip=False):
        if path is None:
            return result_html(), None
        im = load_image(path)
        if flip:  # 거울상으로 들어온 웹캠 화면을 실제 손 방향으로 되돌린다
            im = ImageOps.mirror(im)
        start = time.time()
        probs = predict_probs(net, im)
        ms = (time.time() - start) * 1000
        # 모델이 실제로 보는 224×224 영역을 함께 보여준다
        crop = transforms.CenterCrop(224)(transforms.Resize(256)(im))
        return result_html(probs, flip, ms), crop

    def classify_photo(path):
        return classify(path, False)

    def classify_webcam(path, flip):
        return classify(path, flip)

    acc_mine = config.get("test_mine")
    acc_11k = config.get("test_11k")
    info = "VGG-19-BN 파인튜닝"
    if acc_mine is not None and acc_11k is not None:
        info += f" · 직접 촬영 test {acc_mine*100:.0f}% · 11k Hands test {acc_11k*100:.1f}%"

    with gr.Blocks(title="왼손·오른손 분류") as demo:
        gr.HTML(
            '<div id="hero">'
            '<h1>✋ 왼손일까, 오른손일까?</h1>'
            '<p>손 사진 한 장으로 왼손인지 오른손인지 알려 드려요. 손등도 손바닥도 괜찮아요.</p>'
            '<div class="chips">'
            '<span class="chip">🖐 손가락을 활짝 펴기</span>'
            '<span class="chip">🎯 화면 가운데에 크게</span>'
            '<span class="chip">📱 휴대폰은 후면 카메라로</span>'
            '</div></div>')
        with gr.Row(equal_height=False):
            with gr.Column(scale=6):
                with gr.Tabs():
                    with gr.Tab("📷 웹캠"):
                        # 노트북 웹캠은 드라이버가 화면을 거울처럼 뒤집어 보내는 경우가 많다.
                        # 거울상은 왼손·오른손이 바뀌므로 서버에서 다시 뒤집는다. 카메라마다 달라 켜고 끌 수 있게 둔다.
                        cam = gr.Image(type="filepath", sources=["webcam"], show_label=False, height=400,
                                       webcam_options=gr.WebcamOptions(mirror=False))
                        flip = gr.Checkbox(value=webcam_flip, label="웹캠 좌우 반전 보정",
                                           info="판정이 계속 반대로 나오면 이 설정을 바꿔 보세요. "
                                                "오른쪽 '모델이 보는 화면'의 손 모양이 실제 손과 같아야 합니다.")
                    with gr.Tab("🖼 사진 올리기"):
                        photo = gr.Image(type="filepath", sources=["upload", "clipboard"],
                                         show_label=False, height=400)
                        examples = sorted((ROOT / "data" / "mine" / "left").glob("DG_*.jpg"))[:2] + \
                            sorted((ROOT / "data" / "mine" / "right").glob("DG_*.jpg"))[:2]
                        if examples:
                            gr.Examples([[str(p)] for p in examples], inputs=photo,
                                        label="예시 사진 (팀원이 직접 촬영)")
                clear = gr.ClearButton(value="🔄 다시 하기", variant="secondary")
            with gr.Column(scale=5):
                result = gr.HTML(result_html())
                seen = gr.Image(label="모델이 보는 화면 (224×224)", height=230, interactive=False,
                                buttons=[])
        gr.HTML(f'<div id="info-foot">컴퓨터비전응용 2026 · 6조 · {info}</div>')

        outs = [result, seen]
        clear.add([photo, cam, seen])
        clear.click(lambda: result_html(), None, result)
        photo.change(classify_photo, photo, outs, api_name="classify_photo")
        cam.change(classify_webcam, [cam, flip], outs, api_name="classify_webcam")
        flip.change(classify_webcam, [cam, flip], outs, api_name=False)  # 설정을 바꾸면 바로 다시 판정
    return demo


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--no-browser", action="store_true", help="브라우저 자동으로 열지 않기")
    p.add_argument("--no-webcam-flip", action="store_true",
                   help="웹캠 좌우 반전 보정을 기본으로 끈다 (화면이 거울처럼 나오지 않는 카메라)")
    p.add_argument("--share", action="store_true", help="외부 접속용 임시 공개 링크 (기본은 로컬만)")
    args = p.parse_args()

    torch.set_num_threads(max(1, torch.get_num_threads()))
    print("모델 불러오는 중...")
    net = load_model()
    config = json.loads(CONFIG.read_text(encoding="utf-8")) if CONFIG.exists() else {}
    predict_probs(net, Image.new("RGB", (224, 224)))  # 첫 추론 지연을 미리 없앤다
    demo = build_ui(net, config, webcam_flip=not args.no_webcam_flip)
    demo.launch(theme=make_theme(), css=CSS, server_name="127.0.0.1", server_port=args.port, share=args.share, inbrowser=not args.no_browser)


if __name__ == "__main__":
    main()
