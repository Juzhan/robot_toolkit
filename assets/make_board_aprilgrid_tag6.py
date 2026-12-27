#!/usr/bin/env python3
"""Code-generated AprilGrid calibration board: 6 x 6 AprilTag 36h11, 150 mm.

Recreates the geometry of the LIZHI Tag6-150-16.5mm style target (pure
AprilGrid, Kalibr convention) as exact vector geometry, not from a photo:

- 6 x 6 AprilTags, DICT_APRILTAG_36h11, IDs 0-35 row-major from bottom-left
  (x to the right, y up), each marker upright in the page orientation.
- Black tag square edge 16.5 mm (8 x 8 modules including the 1-module border).
- White gap between neighbouring tags 4.95 mm; 4.95 mm black corner squares at
  all 7 x 7 grid vertices (they touch the tag corners diagonally).
- Tag centre pitch 21.45 mm; pattern extent 133.65 mm.
- Board face 150 x 150 mm with 8.175 mm white margin around the pattern.

Outputs:
- A4 portrait sheet with the 150 mm board at 100 % scale, crop line, 100 mm
  verification ruler and printing notes.
- Optional exact 150 x 150 mm page (``--exact-out``) with only the board.

The PDFs contain solid vector rectangles for every module, so any raster size
stays crisp. Requires ``cv2`` (marker bit matrices), ``reportlab`` and the
WQY Zen Hei font used by the other board scripts.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

FONT = "WQY"
FONT_PATH = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
pdfmetrics.registerFont(TTFont(FONT, FONT_PATH, subfontIndex=0))

D36 = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
BLACK = (0.0, 0.0, 0.0)
WHITE = (1.0, 1.0, 1.0)
GRAY = (0.45, 0.45, 0.45)
LIGHT = (0.72, 0.72, 0.72)

PAGE_W, PAGE_H = 210.0, 297.0


@dataclass(frozen=True)
class AprilGridSpec:
    """Millimetre geometry of the 6 x 6 AprilGrid board."""

    tags_x: int = 6
    tags_y: int = 6
    tag_size: float = 16.5
    spacing: float = 4.95
    corner_size: float = 4.95
    board_size: float = 150.0
    id_start: int = 0

    @property
    def pitch(self) -> float:
        return self.tag_size + self.spacing

    @property
    def margin(self) -> float:
        extent = (self.tags_x - 1) * self.pitch + self.tag_size + self.spacing
        return (self.board_size - extent) / 2.0

    @property
    def modules(self) -> int:
        return 8  # AprilTag 36h11: 6 data bits + 1-module black border on each side


SPEC = AprilGridSpec()


def marker_matrix(dictionary, marker_id: int, cells: int = 8) -> np.ndarray:
    """Binary module matrix, row 0 = top of the upright marker; 1 = white module."""
    side = cells * 40
    image = cv2.aruco.generateImageMarker(dictionary, marker_id, side, borderBits=1)
    step = side / cells
    return np.array(
        [[1 if image[int((row + 0.5) * step), int((col + 0.5) * step)] > 127 else 0
          for col in range(cells)] for row in range(cells)],
        dtype=np.uint8,
    )


class BoardCanvas:
    def __init__(self, path: str | Path, *, page_w: float, page_h: float, title: str,
                 subject: str, exact: bool = False):
        self.c = canvas.Canvas(str(path), pagesize=(page_w * mm, page_h * mm))
        self.page_w, self.page_h = page_w, page_h
        self.exact = exact
        self.c.setTitle(title)
        self.c.setAuthor("DSH / robot_toolkit")
        self.c.setSubject(subject)
        self.c.setCreator("assets/make_board_aprilgrid_tag6.py")

    def rect(self, x, y, w, h, rgb=BLACK):
        self.c.setFillColorRGB(*rgb)
        self.c.rect(x * mm, y * mm, w * mm, h * mm, stroke=0, fill=1)

    def line(self, x0, y0, x1, y1, width=0.2, rgb=BLACK, dash=None):
        self.c.saveState()
        self.c.setStrokeColorRGB(*rgb)
        self.c.setLineWidth(width * mm)
        if dash:
            self.c.setDash([value * mm for value in dash])
        self.c.line(x0 * mm, y0 * mm, x1 * mm, y1 * mm)
        self.c.restoreState()

    def text(self, x, y, value, size, align="left", rgb=BLACK):
        self.c.setFillColorRGB(*rgb)
        self.c.setFont(FONT, size)
        if align == "right":
            self.c.drawRightString(x * mm, y * mm, value)
        elif align == "center":
            self.c.drawCentredString(x * mm, y * mm, value)
        else:
            self.c.drawString(x * mm, y * mm, value)

    def fit_text(self, x, y, value, size, max_w, align="left", rgb=BLACK):
        while size > 4.0 and pdfmetrics.stringWidth(value, FONT, size) > max_w * mm:
            size -= 0.1
        self.text(x, y, value, size, align, rgb)

    def draw_marker(self, cx: float, cy: float, tag_size: float, matrix: np.ndarray):
        """Black square centred on (cx, cy) with white data modules."""
        self.rect(cx - tag_size / 2, cy - tag_size / 2, tag_size, tag_size, BLACK)
        cells = matrix.shape[0]
        step = tag_size / cells
        eps = 0.008  # overlap adjacent white modules by a hairline to avoid anti-alias seams
        left = cx - tag_size / 2
        top = cy + tag_size / 2
        for row in range(cells):
            for col in range(cells):
                if not matrix[row, col]:
                    continue
                x = left + col * step - eps
                y = top - (row + 1) * step - eps
                self.rect(x, y, step + 2 * eps, step + 2 * eps, WHITE)

    def draw_board(self, x0: float, y0: float, *, spec: AprilGridSpec = SPEC,
                   labels: bool = True, boundary_marks: bool = False):
        """Draw the 6 x 6 AprilGrid inside the square whose lower-left is (x0, y0)."""
        size = spec.board_size
        centre_x = x0 + size / 2
        centre_y = y0 + size / 2
        pitch = spec.pitch

        # 7 x 7 black corner squares at every grid vertex (outer vertices included).
        for row in range(spec.tags_y + 1):
            for col in range(spec.tags_x + 1):
                vx = centre_x + (col - (spec.tags_x / 2)) * pitch
                vy = centre_y + (row - (spec.tags_y / 2)) * pitch
                self.rect(vx - spec.corner_size / 2, vy - spec.corner_size / 2,
                          spec.corner_size, spec.corner_size, BLACK)

        # 6 x 6 tags, ID = row * tags_x + col, bottom-left = ID 0, x right, y up.
        for row in range(spec.tags_y):
            for col in range(spec.tags_x):
                marker_id = spec.id_start + row * spec.tags_x + col
                cx = centre_x + (col - (spec.tags_x - 1) / 2) * pitch
                cy = centre_y + (row - (spec.tags_y - 1) / 2) * pitch
                self.draw_marker(cx, cy, spec.tag_size, marker_matrix(D36, marker_id, spec.modules))

        if boundary_marks:
            # Light dashed 150 mm cut line just outside the pattern (it is the board edge).
            self.c.saveState()
            self.c.setStrokeColorRGB(*LIGHT)
            self.c.setLineWidth(0.18 * mm)
            self.c.setDash([1.2 * mm, 1.2 * mm])
            self.c.rect(x0 * mm, y0 * mm, size * mm, size * mm, stroke=1, fill=0)
            self.c.restoreState()
            for x, y, sx, sy in ((x0, y0, -1, -1), (x0 + size, y0, 1, -1),
                                 (x0, y0 + size, -1, 1), (x0 + size, y0 + size, 1, 1)):
                self.line(x + sx * 2.0, y, x + sx * 5.0, y, 0.25, GRAY)
                self.line(x, y + sy * 2.0, x, y + sy * 5.0, 0.25, GRAY)

        if labels:
            self._board_margin_labels(x0, y0, spec)

    def _board_margin_labels(self, x0: float, y0: float, spec: AprilGridSpec):
        """Small axis marker and spec text inside the 8.175 mm bottom margin."""
        baseline = y0 + 2.65
        # Axis icon at bottom-left, mirroring the original board's x -> / y up marker.
        ax, ay = x0 + 4.2, y0 + 3.1
        self.line(ax, ay, ax + 5.2, ay, 0.22, BLACK)
        self.line(ax, ay, ax, ay + 4.4, 0.22, BLACK)
        # Arrow heads.
        self.c.setFillColorRGB(*BLACK)
        self.c.setStrokeColorRGB(*BLACK)
        for points in (((ax + 5.2, ay), (ax + 4.4, ay + 0.55), (ax + 4.4, ay - 0.55)),
                       ((ax, ay + 4.4), (ax - 0.55, ay + 3.6), (ax + 0.55, ay + 3.6))):
            path = self.c.beginPath()
            path.moveTo(points[0][0] * mm, points[0][1] * mm)
            path.lineTo(points[1][0] * mm, points[1][1] * mm)
            path.lineTo(points[2][0] * mm, points[2][1] * mm)
            path.close()
            self.c.drawPath(path, stroke=0, fill=1)
        self.text(ax + 6.4, ay - 0.7, "x", 4.6)
        self.text(ax - 1.5, ay + 4.3, "y", 4.6)

        spec_text = ("AprilGrid 6×6 · DICT_APRILTAG_36h11 ID 0–35 · "
                     f"tag {spec.tag_size:g} mm · spacing {spec.spacing:g} mm · "
                     f"corner {spec.corner_size:g} mm")
        self.fit_text(x0 + 12.0, baseline, spec_text, 5.4, 118.0)
        self.fit_text(x0 + spec.board_size - 3.0, baseline,
                      f"{spec.board_size:g} × {spec.board_size:g} mm", 5.4, 24.0, "right")

    def ruler(self, x0: float, y: float, length: float = 100.0):
        """100 mm scale bar; the outer edges of the end ticks are exactly ``length`` apart."""
        self.rect(x0, y, length, 0.8, BLACK)
        # End ticks sit inside the 100 mm span so their outer edges are exactly 100.0 mm apart.
        self.rect(x0, y - 2.0, 0.3, 4.6, BLACK)
        self.rect(x0 + length - 0.3, y - 2.0, 0.3, 4.6, BLACK)
        for value in range(10, int(length), 10):
            self.rect(x0 + value - 0.1, y + 0.8, 0.2, 1.8, BLACK)
        for value, label in ((0.0, "0"), (length / 2, f"{length / 2:g}"), (length, f"{length:g}")):
            self.text(x0 + value, y - 5.6, label, 6.8, "center")
        self.fit_text(x0, y + 4.0,
                      f"{length:g} mm 校验尺（两端外沿 = {length:.1f} mm）",
                      7.8, 100.0)

    def save(self):
        self.c.showPage()
        self.c.save()


def build_a4(path: str | Path, spec: AprilGridSpec = SPEC):
    """A4 portrait sheet with the 150 mm board at 100 % plus ruler and notes."""
    x0, y0 = (PAGE_W - spec.board_size) / 2, 108.0
    sheet = BoardCanvas(
        path, page_w=PAGE_W, page_h=PAGE_H,
        title=f"AprilGrid 6x6 calibration board, {spec.board_size:g} mm",
        subject=(f"DICT_APRILTAG_36h11 IDs 0-35, tag {spec.tag_size:g} mm, "
                 f"spacing {spec.spacing:g} mm, board {spec.board_size:g} x {spec.board_size:g} mm, A4 100%"),
    )
    c = sheet.c
    c.setFillColorRGB(1, 1, 1)
    c.rect(0, 0, PAGE_W * mm, PAGE_H * mm, stroke=0, fill=1)

    sheet.text(15, 286.0, "AprilGrid 6×6 标定板 · 150 × 150 mm", 15.0)
    sheet.text(195, 286.0, "v1 · 2026-12-25", 7.5, "right")
    sheet.fit_text(15, 279.6,
                   "DICT_APRILTAG_36h11 · ID 0–35（左下为 0，x 向右、y 向上）· "
                   "标签 16.5 mm · 间距 4.95 mm · 角点块 4.95 mm",
                   8.2, 180.0)

    # Print instructions box.
    c.saveState()
    c.setStrokeColorRGB(*BLACK)
    c.setLineWidth(0.35 * mm)
    c.rect(15 * mm, 262.0 * mm, 180 * mm, 11.5 * mm, stroke=1, fill=0)
    c.restoreState()
    sheet.fit_text(18, 268.9,
                   "打印：A4 纵向 · 缩放 100% / 实际大小 · 关闭「适应页面 / Fit to page」",
                   8.4, 174.0)
    sheet.fit_text(18, 264.2,
                   "印后先量下方 100 mm 校验尺；误差 > 0.2 mm 请改打印设置重打，不要用缩放过的纸标定。",
                   7.6, 174.0)

    sheet.draw_board(x0, y0, spec=spec, labels=True, boundary_marks=True)

    # 100 mm verification ruler below the board.
    sheet.ruler(55.0, 88.0, 100.0)

    notes = (
        "规格：6 × 6 枚 AprilTag，DICT_APRILTAG_36h11，ID 0–35；每枚标签黑方块 16.5 mm，"
        "8 × 8 模块（模块 2.0625 mm，含 1 模块黑边）。",
        "间距：相邻标签黑边相距 4.95 mm；7 × 7 网格顶点均有 4.95 mm 黑色角点块（与标签角对角相接）；"
        "标签中心距 21.45 mm；",
        "板面：150 × 150 mm，图案外沿 133.65 mm，四周白边 8.175 mm；浅灰虚线即 150 mm 裁切边。",
        "方向：页面正放（文字可读）时左下角为 ID 0，同一行向右 ID 递增，向上换行；"
        "每枚标签的像素方向与 OpenCV 生成结果一致。",
        "使用：沿虚线裁下，平整贴在刚性平板（亚克力 / 铝板 / 木板）上，避免弯曲、翘边与强反光；"
        "不要用会覆盖角点块的透明胶带。",
        "代码生成：assets/make_board_aprilgrid_tag6.py（OpenCV 生成位图矩阵 + ReportLab 矢量绘制），"
        "不是照片描摹；与 Hybrid v3 板（ChArUco + 4×4 AprilGrid）不是同一规格。",
    )
    for index, text in enumerate(notes):
        sheet.fit_text(15, 74.0 - index * 5.1, text, 7.4, 180.0)
    sheet.text(15, 14.0, "robot_toolkit · AprilGrid tag6 · 150 mm · A4 100%", 6.6, rgb=GRAY)
    sheet.text(195, 14.0, "1 / 1", 6.6, "right", rgb=GRAY)
    sheet.save()


def build_exact(path: str | Path, spec: AprilGridSpec = SPEC):
    """Exact 150 x 150 mm page with only the board (for print shops)."""
    sheet = BoardCanvas(
        path, page_w=spec.board_size, page_h=spec.board_size,
        title=f"AprilGrid 6x6 calibration board, {spec.board_size:g} mm exact",
        subject=(f"DICT_APRILTAG_36h11 IDs 0-35, tag {spec.tag_size:g} mm, "
                 f"spacing {spec.spacing:g} mm, exact {spec.board_size:g} x {spec.board_size:g} mm page"),
        exact=True,
    )
    c = sheet.c
    c.setFillColorRGB(1, 1, 1)
    c.rect(0, 0, spec.board_size * mm, spec.board_size * mm, stroke=0, fill=1)
    sheet.draw_board(0.0, 0.0, spec=spec, labels=True, boundary_marks=False)
    sheet.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="AprilGrid_Tag6_150mm_16.5mm_A4.pdf")
    parser.add_argument("--exact-out", default="",
                        help="optional path for an exact 150 x 150 mm page")
    args = parser.parse_args()
    build_a4(args.out)
    print("wrote", args.out)
    if args.exact_out:
        build_exact(args.exact_out)
        print("wrote", args.exact_out)
