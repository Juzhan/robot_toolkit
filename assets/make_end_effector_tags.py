#!/usr/bin/env python3
"""Printable sparse AprilTag sheets for the robot end-effector.

The sheets target the same ``DICT_APRILTAG_36h11`` family as the AprilGrid
half of the fixed Hybrid v3 board or the standalone AprilGrid Tag6-150 board.

``small`` preset (default, Hybrid v3):
  Page 1: IDs 24-27, 30 mm black square.
  Page 2: IDs 28-31, 20 mm black square.

``large`` preset (Hybrid v3):
  Page 1: IDs 16-19, 50 mm black square.
  Page 2: IDs 20-23, 30 mm black square.

``tag6`` preset (Tag6-150 AprilGrid, which occupies IDs 0-35):
  Page 1: IDs 36-39, 30 mm black square.
  Page 2: IDs 40-43, 20 mm black square.

Sizes are the black marker square edge (the ArUco ``markerLength`` /
AprilTag tag size), not the outer white quiet zone. Solid vector geometry
only, exact millimetre sizes.
"""
import argparse
from dataclasses import dataclass

import cv2
import numpy as np
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

PAGE_W, PAGE_H = 210.0, 297.0
FONT = "WQY"
FONT_PATH = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
pdfmetrics.registerFont(TTFont(FONT, FONT_PATH, subfontIndex=0))

D36 = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
BLACK = (0.0, 0.0, 0.0)
WHITE = (1.0, 1.0, 1.0)
CUT = (0.55, 0.55, 0.55)


def marker_matrix(dictionary, marker_id, cells):
    side = cells * 40
    img = cv2.aruco.generateImageMarker(dictionary, marker_id, side, borderBits=1)
    step = side / cells
    return np.array(
        [[1 if img[int((r + 0.5) * step), int((c + 0.5) * step)] > 127 else 0
          for c in range(cells)] for r in range(cells)],
        dtype=np.uint8,
    )


@dataclass(frozen=True)
class TagSet:
    page_title: str
    marker_side: float
    margin: float
    ids: tuple[int, ...]
    note: str
    columns: int = 2

    @property
    def outer(self):
        return self.marker_side + 2 * self.margin


PRESETS = {
    "small": (
        TagSet("末端 AprilTag 标签 · 30 mm（适配固定板 V3）", 30.0, 7.0,
               (24, 25, 26, 27), "30 mm 页 24–27，20 mm 页 28–31"),
        TagSet("末端 AprilTag 标签 · 紧凑 20 mm（适配固定板 V3）", 20.0, 5.0,
               (28, 29, 30, 31), "30 mm 页 24–27，20 mm 页 28–31"),
    ),
    "large": (
        TagSet("末端 AprilTag 标签 · 大号 50 mm（适配固定板 V3）", 50.0, 12.0,
               (16, 17, 18, 19), "50 mm 页 16–19，30 mm 页 20–23"),
        TagSet("末端 AprilTag 标签 · 紧凑 30 mm（适配固定板 V3）", 30.0, 8.0,
               (20, 21, 22, 23), "50 mm 页 16–19，30 mm 页 20–23"),
    ),
    "tag6": (
        TagSet("末端 AprilTag 标签 · 30 mm（适配固定板 Tag6-150）", 30.0, 7.0,
               (36, 37, 38, 39), "30 mm 页 36–39，20 mm 页 40–43"),
        TagSet("末端 AprilTag 标签 · 紧凑 20 mm（适配固定板 Tag6-150）", 20.0, 5.0,
               (40, 41, 42, 43), "30 mm 页 36–39，20 mm 页 40–43"),
    ),
}


class Sheet:
    def __init__(self, path, preset):
        self.c = canvas.Canvas(path, pagesize=(PAGE_W * mm, PAGE_H * mm))
        self.preset = preset
        pages = " and ".join(
            f"{int(tag.marker_side)} mm IDs {tag.ids[0]}-{tag.ids[-1]}"
            for tag in PRESETS[preset]
        )
        self.c.setTitle(f"End-effector AprilTag 36h11 tags ({preset})")
        self.c.setAuthor("DSH")
        self.c.setSubject(f"Sparse AprilTag tags: {pages}, A4 portrait")

    def rect(self, x, y, w, h, rgb=BLACK):
        self.c.setFillColorRGB(*rgb)
        self.c.rect(x * mm, y * mm, w * mm, h * mm, stroke=0, fill=1)

    def text(self, x, y, s, size, align="left"):
        self.c.setFillColorRGB(0, 0, 0)
        self.c.setFont(FONT, size)
        if align == "right":
            self.c.drawRightString(x * mm, y * mm, s)
        elif align == "center":
            self.c.drawCentredString(x * mm, y * mm, s)
        else:
            self.c.drawString(x * mm, y * mm, s)

    def fit_text(self, x, y, s, size, max_w, align="left"):
        while size > 4.5 and pdfmetrics.stringWidth(s, FONT, size) > max_w * mm:
            size -= 0.1
        self.text(x, y, s, size, align)

    def draw_marker(self, x, y, side, matrix, eps=0.012):
        self.rect(x, y, side, side)
        cells = matrix.shape[0]
        step = side / cells
        for r in range(cells):
            for c in range(cells):
                if matrix[r, c]:
                    self.rect(
                        x + c * step - eps,
                        y + (cells - 1 - r) * step - eps,
                        step + 2 * eps,
                        step + 2 * eps,
                        WHITE,
                    )

    def draw_tag(self, x, y, tagset, marker_id, label=None):
        outer = tagset.outer
        self.draw_marker(
            x + tagset.margin,
            y + tagset.margin,
            tagset.marker_side,
            marker_matrix(D36, marker_id, 8),
        )
        self.c.saveState()
        self.c.setStrokeColorRGB(*CUT)
        self.c.setLineWidth(0.25 * mm)
        self.c.setDash(1.4 * mm, 1.4 * mm)
        self.c.rect(x * mm, y * mm, outer * mm, outer * mm, stroke=1, fill=0)
        self.c.restoreState()
        label = label or f"ID {marker_id} · {tagset.marker_side:g} mm"
        self.fit_text(x + outer / 2, y - 4.2, label, 8.6, outer, "center")

    def header(self, tagset):
        self.text(15, 287.2, tagset.page_title, 14)
        self.text(195, 287.2, "v1 · 2026-12-14", 7.5, "right")

        self.c.setStrokeColorRGB(0, 0, 0)
        self.c.setLineWidth(0.4 * mm)
        self.c.rect(15 * mm, 266.5 * mm, 180 * mm, 12.5 * mm, stroke=1, fill=0)
        self.fit_text(
            18, 275.3,
            "打印：A4 纵向 · 缩放 100% / 实际大小 · 关闭「适应页面 / Fit to page」",
            8.8, 174,
        )
        ids = f"{tagset.ids[0]}–{tagset.ids[-1]}"
        board = "Tag6-150 的 ID 0–35" if self.preset == "tag6" else "V3 的 ID 0–15"
        self.fit_text(
            18, 270.4,
            f"DICT_APRILTAG_36h11 · ID {ids} · 黑方块边长 {tagset.marker_side:.1f} mm"
            f" · 与固定板 {board} 不冲突",
            8.0, 174,
        )

    def tag_grid(self, tagset):
        outer = tagset.outer
        gap_x = 14.0 if tagset.marker_side >= 40 else (18.0 if tagset.marker_side >= 25 else 22.0)
        gap_y = 24.0
        rows = (len(tagset.ids) + tagset.columns - 1) // tagset.columns
        block_h = rows * outer + (rows - 1) * gap_y + 8.0
        top = 260.0 - max(0.0, (260.0 - 70.0 - block_h) / 2.0)
        # Center each row horizontally; support one or two columns.
        for index, marker_id in enumerate(tagset.ids):
            row, col = divmod(index, tagset.columns)
            in_row = min(tagset.columns, len(tagset.ids) - row * tagset.columns)
            row_w = in_row * outer + (in_row - 1) * gap_x
            x = (PAGE_W - row_w) / 2 + col * (outer + gap_x)
            y = top - outer - row * (outer + gap_y)
            self.draw_tag(x, y, tagset, marker_id)

    def ruler(self, x0, y0, length=100.0):
        self.rect(x0, y0, length, 0.8)
        self.rect(x0, y0 - 0.6, 0.3, 3.2)
        self.rect(x0 + length - 0.3, y0 - 0.6, 0.3, 3.2)
        for i in range(10, int(length), 10):
            self.rect(x0 + i - 0.1, y0 + 0.8, 0.2, 1.8)
        for i, label in ((0, "0"), (length / 2, f"{length / 2:g}"), (length, f"{length:g}")):
            self.text(x0 + i, y0 - 5.4, label, 6.2, "center")
        self.fit_text(x0, y0 - 10.5, "100 mm 校验尺（两端外沿 = 100.0 mm）", 7.8, length)

    def footer(self, tagset):
        self.ruler(24, 55)
        self.c.setStrokeColorRGB(0.55, 0.55, 0.55)
        self.c.setLineWidth(0.25 * mm)
        self.c.line(130 * mm, 38 * mm, 130 * mm, 70 * mm)

        x = 134
        lines = (
            "打印后检查：",
            f"黑方块边长 = {tagset.marker_side:.1f} mm",
            "100 mm 尺 = 100.0 mm",
            "沿虚线裁剪，保留白边",
            "贴刚性平板，勿弯折",
        )
        for i, line in enumerate(lines):
            size = 8.0 if i == 0 else 7.4
            self.fit_text(x, 63.5 - i * 5.2, line, size, 60)

        ids = f"{tagset.ids[0]}–{tagset.ids[-1]}"
        if self.preset == "tag6":
            board_note = ("固定板 Tag6-150（AprilGrid 6×6）：标签 16.5 mm / 间距 4.95 mm / "
                          "DICT_APRILTAG_36h11 ID 0–35。")
            overlap_note = "与 Tag6-150 板 ID 不重叠，可混用。"
        else:
            board_note = ("固定板 V3（hybrid_v3）：ChArUco 5×6 / 方格 24 mm / DICT_5X5_100 ID 0–14；"
                          "AprilGrid 4×4 / 标签 24 mm / DICT_APRILTAG_36h11 ID 0–15。")
            overlap_note = "与 V3 板 ID 不重叠，可混用。"
        notes = (
            board_note,
            f"末端标签：DICT_APRILTAG_36h11；本页 ID {ids}（{tagset.marker_side:.0f} mm 黑方块）；"
            f"{tagset.note}，{overlap_note}",
            "OpenCV/AprilTag 的 marker length 取黑方块边长，不含白边；若实测 100 mm 尺为 M mm，"
            "全部尺寸 × M/100，最好修正打印设置重打。",
            "贴在法兰/夹爪底座等刚体上，建议 3–4 个非共面分布；不要贴在会开合的手指上。",
        )
        for i, note in enumerate(notes):
            self.fit_text(15, 30.0 - i * 4.7, note, 7.4, 180)

    def page(self, tagset):
        self.c.setFillColorRGB(1, 1, 1)
        self.c.rect(0, 0, PAGE_W * mm, PAGE_H * mm, stroke=0, fill=1)
        self.header(tagset)
        self.tag_grid(tagset)
        self.footer(tagset)
        self.c.showPage()

    def build(self, preset):
        for tagset in PRESETS[preset]:
            self.page(tagset)
        self.c.save()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=sorted(PRESETS), default="small")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    family = "tag6" if args.preset == "tag6" else "hybrid_v3"
    out = args.out or f"EndEffector_AprilTag36h11_{family}_{args.preset}.pdf"
    Sheet(out, args.preset).build(args.preset)
    print("wrote", out)
