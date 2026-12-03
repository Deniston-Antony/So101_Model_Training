"""Build task GIFs, a keyframe gallery and the camera-strip figure from captured frames."""
import json
import sys
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SRC = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
INK, INK2, SURF = (25, 25, 25), (102, 102, 102), (255, 255, 255)
GOOD = (0, 108, 16)  # success text green (status palette, text step)

LABELS = {"obj_arm": "Reach an object", "dual": "Two arms, two goals", "pick": "Pick up",
          "place": "Pick and place", "push": "Push", "stack": "Stack", "give": "Hand over",
          "dual_pick": "Two-arm pick"}
ORDER = ["obj_arm", "dual", "pick", "place", "push", "stack", "give", "dual_pick"]
summ = {s["group"]: s for s in json.loads((SRC / "summary.json").read_text())}
W, H = 400, 250


def caption(img: Image.Image, title: str, text: str, ok: bool | None, width: int) -> Image.Image:
    f_t, f_x = ImageFont.truetype(FONT_B, 15), ImageFont.truetype(FONT, 13)
    lines = textwrap.wrap(f"“{text}”", width=width // 7 - 2)[:3]
    bar = 30 + 17 * len(lines)
    c = Image.new("RGB", (img.width, img.height + bar), SURF)
    d = ImageDraw.Draw(c)
    d.text((8, 6), title, font=f_t, fill=INK)
    if ok is not None:
        tag = "✓ success" if ok else "✗ not reached"
        tw = d.textlength(tag, font=f_x)
        d.text((img.width - tw - 8, 8), tag, font=f_x, fill=GOOD if ok else (220, 60, 61))
    for i, ln in enumerate(lines):
        d.text((8, 28 + 17 * i), ln, font=f_x, fill=INK2)
    c.paste(img, (0, bar))
    return c


for g in ORDER:
    s = summ[g]
    files = sorted((SRC / g).glob("f*.jpg"))
    step = 1 if len(files) < 60 else 2
    seq = files[::step] + [files[-1]] * 8           # hold the final frame
    frames = [caption(Image.open(f).resize((W, H), Image.LANCZOS), LABELS[g], s["text"], s["success"], W)
              for f in seq]
    q = [fr.quantize(colors=64, method=Image.FASTOCTREE, dither=Image.NONE) for fr in frames]
    q[0].save(OUT / f"task_{g}.gif", save_all=True, append_images=q[1:], duration=100 * step, loop=0,
              optimize=True)

# keyframe gallery: one row per task, start -> end
tw, th = 300, 188
f_t, f_x = ImageFont.truetype(FONT_B, 16), ImageFont.truetype(FONT, 14)
row_h = th + 44
gal = Image.new("RGB", (4 * tw + 3 * 6, len(ORDER) * row_h), SURF)
d = ImageDraw.Draw(gal)
for r, g in enumerate(ORDER):
    s = summ[g]
    y = r * row_h
    d.text((4, y + 6), LABELS[g], font=f_t, fill=INK)
    x0 = 8 + d.textlength(LABELS[g], font=f_t) + 12
    d.text((x0, y + 8), textwrap.shorten(f"“{s['text']}”", 120), font=f_x, fill=INK2)
    for k in range(4):
        im = Image.open(SRC / g / f"key{k}.png").resize((tw, th), Image.LANCZOS)
        gal.paste(im, (k * (tw + 6), y + 34))
gal.save(OUT / "task_gallery.jpg", quality=85)

# camera strip with labels
strip = Image.open(SRC / "place" / "strip_mid.png")
lab = Image.new("RGB", (strip.width, strip.height + 26), SURF)
lab.paste(strip, (0, 26))
d = ImageDraw.Draw(lab)
gw = int(strip.height * 4 / 3)
ww = (strip.width - gw - 8) // 2
for x, t in [(0, "global camera (128×96)"), (gw + 4, "left wrist (64×64)"),
             (gw + 8 + ww, "right wrist (64×64)")]:
    d.text((x + 4, 5), t, font=ImageFont.truetype(FONT, 14), fill=INK)
lab.save(OUT / "cameras.png")
for p in sorted(OUT.iterdir()):
    print(p.name, round(p.stat().st_size / 1024), "KB")
