"""Measure the two entries to target 4 in the last 960 ms of the A/B replays."""
import argparse
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np


def measure(folder, traces, stem):
    meta = json.loads((folder / (stem + ".json")).read_text())
    choice = json.loads((folder / (meta["name"] + "_choice.json")).read_text())
    path = traces / (stem + ".npz")
    assert meta["loop_sha"] == choice["loop_sha"]
    assert sha256(path.read_bytes()).hexdigest() == meta["motion_sha"]
    assert meta["active"] and meta["seconds"] == 3600 and meta["targets"] == 5
    layout = meta["layout"]
    assert len(layout) == 48
    ticks = [i for i, a in enumerate(layout) if a == 3 and layout[i-1] != a]
    assert ticks == [24, 40]
    # Pos/rot arrays include an extra, repeated end frame for the renderer.
    with np.load(path, allow_pickle=False) as trace:
        xyz = trace["pos1"][:-1, 24] * 1000
        quat = trace["rot1"][:-1, 24]
    assert len(xyz) == int((meta["seconds"]-meta["tail_start"])*200)+1
    times = meta["seconds"] - 0.96 + np.array(ticks)*0.02
    ids = np.rint((times-meta["tail_start"])*200).astype(int)
    np.testing.assert_allclose(ids/200+meta["tail_start"], times, rtol=0, atol=1e-9)
    w, x, y, z = quat[ids].T
    # The simulator's cylinder points along local +x. Ignore end labels for angle.
    axis = np.c_[1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y)]
    np.testing.assert_allclose(np.linalg.norm(axis, axis=1), 1.0, atol=1e-10, rtol=0)
    angle = np.arccos(np.clip(abs(axis[0] @ axis[1]), 0, 1))
    return dict(seed=meta["seed"], loop_sha=meta["loop_sha"], motion_sha=meta["motion_sha"],
                sec_since_switch=times.tolist(), ticks=ticks, pen_center_mm=xyz[ids].tolist(),
                pen_axis=axis.tolist(), preceding_20ms_dz_mm=(xyz[ids, 2]-xyz[ids-4, 2]).tolist(),
                centers_3d_mm=float(np.linalg.norm(xyz[ids[0]]-xyz[ids[1]])),
                axes_3d_deg=float(np.degrees(angle)))


def render(data, target):
    from PIL import Image, ImageDraw, ImageFont
    s = 2
    img = Image.new("RGB", (1920*s, 1080*s), "#101a24")
    d = ImageDraw.Draw(img)
    white, muted, rule = "#f5f7f5", "#b6cbda", "#354b5e"
    mint, amber = "#6ce3cd", "#ffb76c"
    default = "C:/Windows/Fonts/msyhbd.ttc" if os.name == "nt" else "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"

    @lru_cache(None)
    def font(n):
        return ImageFont.truetype(os.getenv("EP07_FONT", default), n*s,
                                   index=int(os.getenv("EP07_FONT_INDEX", "0" if os.name == "nt" else "2")))

    def label(x, y, text, n, ink=white, anchor="lm", maxw=1760):
        kw = dict(font=font(n), anchor=anchor)
        box = d.textbbox((x*s, y*s), text, **kw)
        assert min(box) >= 0 and box[2] < img.width and box[3] < img.height and box[2]-box[0] <= s*maxw, (text, box)
        d.text((x*s, y*s), text, fill=ink, **kw)

    def line(a, b, ink, width):
        d.line([(round(x*s), round(y*s)) for x,y in (a,b)], fill=ink, width=width*s)

    def dot(p, r, ink):
        x, y = p
        d.ellipse(((x-r)*s,(y-r)*s,(x+r)*s,(y+r)*s), fill=ink)

    label(90, 90, "同一个手势，笔在什么位置？", 59)
    label(92, 165, "Where is the pen each time pose 4 begins?", 34, muted)
    label(1830, 89, "五手势 A  /  Five poses, version A", 32, white, "rm")
    label(1830, 157, f"MuJoCo   ·   #{data['seed']}", 30, muted, "rm")
    line((90, 220), (1830, 220), rule, 2)
    label(94, 276, "笔轴俯视投影  /  Pen axes viewed from above", 30, muted)
    # Same top-down projection for both lines. Plot 230 mm axes without rod thickness.
    centers = np.array(data["pen_center_mm"])[:, :2]
    vectors = np.array(data["pen_axis"])[:, :2]
    origin = np.array([531, 645])
    scale = np.array([3.6, -3.6])
    points = origin + (centers-centers.mean(axis=0))*scale
    for p, v, ink in zip(points, vectors, [mint, amber]):
        a, b = p - v*115*scale, p + v*115*scale
        line(a, b, ink, 12)
        dot(a, 6, ink)
        dot(b, 6, ink)
    for p, ink in zip(points, [mint, amber]):
        dot(p, 16, "#101a24")
        dot(p, 11, ink)
    label(114, 634, "①", 44, mint)
    label(822, 898, "②", 44, amber)
    label(96, 990, "圆点为笔心  /  Dots mark pen centers", 27, muted)
    line((1015, 265), (1015, 990), rule, 2)
    label(1080, 281, "同一组 22 个目标角  /  Same 22 joint targets", 31, white, maxw=761)
    for j, (ink, seq, t) in enumerate(zip([mint, amber], ["3  →  4  →  5", "5  →  4  →  1"], data["sec_since_switch"])):
        y = 385+105*j
        label(1080, y, "①" if j == 0 else "②", 42, ink)
        label(1165, y, seq, 42, ink, maxw=340)
        label(1820, y, f"{int(t//60):02d}:{t%60:05.2f}", 40, ink, "rm")
    label(1080, 587, "换表后计时  /  Time since the switch", 28, muted)
    line((1080, 650), (1825, 650), rule, 2)
    for i, (title, en, value) in enumerate([
        ("两次笔心的空间距离", "3D center displacement", f"{data['centers_3d_mm']:.1f} mm"),
        ("两次笔轴的空间夹角", "3D angle between axes", f"{data['axes_3d_deg']:.1f}°")]):
        y = 746+159*i
        label(1080, y, title, 35)
        label(1081, y+54, en, 27, muted)
        label(1827, y+21, value, 52, white, "rm", maxw=340)
    img.resize((1920, 1080), Image.Resampling.LANCZOS).save(target)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--results", type=Path, default=Path("results"))
    cli.add_argument("--traces", type=Path, default=Path("."))
    cli.add_argument("--plot-only", action="store_true")
    args = cli.parse_args()
    path = args.results / "two_fours.json"
    if args.plot_only:
        data = json.loads(path.read_text())
    else:
        data = {k: measure(args.results, args.traces, stem)
                for k, stem in [("A", "five_race_film"), ("B", "five_race2_extra_film")]}
        path.write_text(json.dumps(data, indent=2)+"\n", encoding="utf-8")
    render(data["A"], path.with_suffix(".png"))


if __name__ == "__main__":
    main()
