#!/usr/bin/env python3
"""A4 portrait four-in-one calibration sampler.

A: ChArUco 5x6 (16 mm squares / 12 mm markers)
B: AprilGrid 4x4 (16 mm tags / 4.8 mm gaps)
C: checkerboard 6x5 (14 mm squares)
D: symmetric circle grid 7x7 (13 mm pitch / 5 mm dots)
"""
import argparse
import cv2
import numpy as np
from reportlab.pdfgen import canvas
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

PAGE_W, PAGE_H = 210.0, 297.0
FONT = "WQY"
pdfmetrics.registerFont(TTFont(FONT, "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", subfontIndex=0))

D5 = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
D36 = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)

# --- layout (mm, PDF coordinates: origin bottom-left) ----------------------
A_LEFT, A_TOP = 18.5, 261.0
A_COLS, A_ROWS = 5, 6
A_SQUARE, A_MARKER = 16.0, 12.0

B_LEFT, B_TOP = 109.5, 248.0
B_COLS, B_ROWS = 6, 5
B_SQUARE = 14.0

C_LEFT, C_TOP = 19.3, 138.2
C_COLS, C_ROWS = 4, 4
C_TAG, C_GAP = 16.0, 4.8
C_PITCH = C_TAG + C_GAP

D_LEFT, D_TOP = 110.0, 140.5
D_N = 7
D_PITCH, D_RADIUS = 13.0, 2.5

BLACK = (0.0, 0.0, 0.0)
WHITE = (1.0, 1.0, 1.0)


def marker_matrix(dictionary, marker_id, cells):
    side = cells * 40
    img = cv2.aruco.generateImageMarker(dictionary, marker_id, side, borderBits=1)
    step = side / cells
    return np.array(
        [[1 if img[int((r + 0.5) * step), int((c + 0.5) * step)] > 127 else 0
          for c in range(cells)] for r in range(cells)],
        dtype=np.uint8,
    )


class Board:
    def __init__(self, path):
        self.c = canvas.Canvas(path, pagesize=(PAGE_W * mm, PAGE_H * mm))
        self.c.setTitle("Four-in-one calibration sampler A4 portrait v4")
        self.c.setAuthor("DSH")
        self.c.setSubject("ChArUco + AprilGrid + checkerboard + circle grid, 210 x 297 mm")

    def rect(self, x, y, w, h, rgb=BLACK):
        self.c.setFillColorRGB(*rgb)
        self.c.rect(x * mm, y * mm, w * mm, h * mm, stroke=0, fill=1)

    def circle(self, x, y, r):
        self.c.setFillColorRGB(*BLACK)
        self.c.circle(x * mm, y * mm, r * mm, stroke=0, fill=1)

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

    def draw_marker(self, x, y, side, cells, matrix, eps=0.010):
        self.rect(x, y, side, side)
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

    def charuco(self):
        mid = 0
        for r in range(A_ROWS):
            for col in range(A_COLS):
                x = A_LEFT + col * A_SQUARE
                y = A_TOP - (r + 1) * A_SQUARE
                if (r + col) % 2 == 0:
                    self.rect(x, y, A_SQUARE, A_SQUARE)
                else:
                    mat = marker_matrix(D5, mid, 7)
                    self.draw_marker(x + (A_SQUARE - A_MARKER) / 2,
                                     y + (A_SQUARE - A_MARKER) / 2,
                                     A_MARKER, 7, mat)
                    mid += 1
        assert mid == 15

    def aprilgrid(self):
        for r in range(C_ROWS):
            for col in range(C_COLS):
                mid = r * C_COLS + col
                x = C_LEFT + col * C_PITCH
                y = C_TOP - (r + 1) * C_TAG - r * C_GAP
                mat = marker_matrix(D36, mid, 8)
                self.draw_marker(x, y, C_TAG, 8, mat)

    def checkerboard(self):
        for r in range(B_ROWS):
            for col in range(B_COLS):
                if (r + col) % 2 == 0:          # top-left square is black
                    x = B_LEFT + col * B_SQUARE
                    y = B_TOP - (r + 1) * B_SQUARE
                    self.rect(x, y, B_SQUARE, B_SQUARE)

    def circlegrid(self):
        for r in range(D_N):
            for c in range(D_N):
                cx = D_LEFT + D_RADIUS + c * D_PITCH
                cy = D_TOP - D_RADIUS - r * D_PITCH
                self.circle(cx, cy, D_RADIUS)

    def header(self):
        self.text(15, 287.0, "四合一相机标定板 v4 · A4 纵向 210 × 297 mm", 14)
        self.text(195, 287.0, "v4 · 2026-12-10", 7.5, "right")

        self.c.setStrokeColorRGB(0, 0, 0)
        self.c.setLineWidth(0.4 * mm)
        self.c.rect(15 * mm, 275.0 * mm, 180 * mm, 9.0 * mm, stroke=1, fill=0)
        self.fit_text(18, 280.6,
                      "打印：A4 纵向 · 缩放 100% / 实际大小 · 关闭「适应页面 / Fit to page」",
                      9.0, 174)
        self.fit_text(18, 277.2,
                      "四个图案互相独立；先量 100 mm 校验尺，尺寸不符按 M/100 修正",
                      8.0, 174)

    def labels(self):
        for s, x, y in (("A", 15.5, 262.0), ("B", 105.5, 250.0),
                        ("C", 15.5, 139.5), ("D", 106.0, 142.0)):
            self.text(x, y, s, 11.5)

    def ruler(self):
        x0, y0 = 15.0, 23.0
        self.rect(x0, y0, 100.0, 0.8)
        self.rect(x0, y0 - 0.6, 0.3, 3.2)
        self.rect(x0 + 99.7, y0 - 0.6, 0.3, 3.2)
        for i in range(10, 100, 10):
            self.rect(x0 + i - 0.1, y0 + 0.8, 0.2, 1.8)
        for i, lab in ((0, "0"), (50, "50"), (100, "100")):
            self.text(x0 + i, 19.0, lab, 6.2, "center")
        self.fit_text(x0, 15.2,
                      "100 mm 校验尺：两端外沿 = 100.0 mm",
                      7.8, 100)

    def footer(self):
        rows = (
            "A  ChArUco 5×6 · 16 mm 方格 · 12 mm 码边 · ID 0-14",
            "B  AprilGrid 4×4 · 16 mm 标签 · 4.8 mm 间距 · ID 0-15",
            "C  棋盘格 6×5 · 14 mm 方格（内角 5×4）",
            "D  对称圆点阵 7×7 · 13 mm 间距 · 圆点 Ø5 mm",
        )
        for i, s in enumerate(rows):
            self.fit_text(15, 41.0 - i * 4.0, s, 8.5, 180)

        self.text(120, 24.0, "若实测 M：尺寸 × M/100", 7.5)
        self.text(120, 20.0, "例 M=96 → ×0.96", 7.5)
        self.text(120, 16.0, "四个图案分别标定", 7.5)

    def build(self):
        self.c.setFillColorRGB(1, 1, 1)
        self.c.rect(0, 0, PAGE_W * mm, PAGE_H * mm, stroke=0, fill=1)
        self.header()
        self.charuco()
        self.aprilgrid()
        self.checkerboard()
        self.circlegrid()
        self.labels()
        self.ruler()
        self.footer()
        self.c.showPage()
        self.c.save()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default="FourInOne_Calibration_A4_v4.pdf")
    args = ap.parse_args()
    Board(args.out).build()
    print("wrote", args.out)
