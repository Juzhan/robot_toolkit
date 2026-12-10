#!/usr/bin/env python3
"""Large-cell variant of the A4 hybrid calibration board (ChArUco 5x6 + AprilGrid 4x4).

Solid vector geometry only, exact millimetre sizes.
"""
import argparse
import cv2
import numpy as np
from reportlab.pdfgen import canvas
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

PAGE_W, PAGE_H = 297.0, 210.0
FONT = "WQY"
pdfmetrics.registerFont(TTFont(FONT, "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", subfontIndex=0))

D5 = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
D36 = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)

# --- layout (mm, PDF coordinates: origin bottom-left) ----------------------
CHARUCO_LEFT, CHARUCO_TOP = 18.0, 185.0
CHARUCO_COLS, CHARUCO_ROWS = 5, 6
SQUARE = 24.0
MARKER = 18.0

APRIL_LEFT, APRIL_TOP = 162.0, 180.0
APRIL_COLS, APRIL_ROWS = 4, 4
TAG = 24.0
TAG_GAP = 7.2
PITCH = TAG + TAG_GAP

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
        self.c.setTitle("Hybrid calibration board A4 v3 large (ChArUco 5x6 + AprilGrid 4x4)")
        self.c.setAuthor("DSH")
        self.c.setSubject("Exact-size printable calibration target, 297 x 210 mm, 24 mm cells")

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
        while size > 5 and pdfmetrics.stringWidth(s, FONT, size) > max_w * mm:
            size -= 0.1
        self.text(x, y, s, size, align)

    def draw_marker(self, x, y, side, cells, matrix, eps=0.012):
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
        for r in range(CHARUCO_ROWS):
            for col in range(CHARUCO_COLS):
                x = CHARUCO_LEFT + col * SQUARE
                y = CHARUCO_TOP - (r + 1) * SQUARE
                if (r + col) % 2 == 0:          # top-left square is black
                    self.rect(x, y, SQUARE, SQUARE)
                else:
                    mat = marker_matrix(D5, mid, 7)
                    self.draw_marker(x + (SQUARE - MARKER) / 2,
                                     y + (SQUARE - MARKER) / 2,
                                     MARKER, 7, mat)
                    mid += 1
        assert mid == 15

    def aprilgrid(self):
        for r in range(APRIL_ROWS):
            for col in range(APRIL_COLS):
                mid = r * APRIL_COLS + col
                x = APRIL_LEFT + col * PITCH
                y = APRIL_TOP - (r + 1) * TAG - r * TAG_GAP
                mat = marker_matrix(D36, mid, 8)
                self.draw_marker(x, y, TAG, 8, mat)

    def header(self):
        self.text(18, 199.4, "双图案相机标定板 · 大格版 v3  |  A4 横向 297 × 210 mm", 15)
        self.text(279.6, 199.4, "v3 · 2026-12-10", 7.5, "right")

        self.c.setStrokeColorRGB(0, 0, 0)
        self.c.setLineWidth(0.45 * mm)
        self.c.rect(18 * mm, 187.2 * mm, 261.6 * mm, 9.6 * mm, stroke=1, fill=0)
        self.fit_text(21, 193.6,
                      "打印：A4 横向 · 缩放 100% / 实际大小 · 关闭「适应页面 / Fit to page」",
                      9.2, 255.6)
        self.fit_text(21, 189.4,
                      "纸张必须 A4；左右各量 100 mm 校验尺，不符就按右下说明修正或重打",
                      8.0, 255.6)

    def ruler(self, x0, caption):
        y0 = 23.2
        self.rect(x0, y0, 100.0, 0.8)
        self.rect(x0, y0 - 0.6, 0.3, 3.2)
        self.rect(x0 + 99.7, y0 - 0.6, 0.3, 3.2)
        for i in range(10, 100, 10):
            self.rect(x0 + i - 0.1, y0 + 0.8, 0.2, 1.8)
        for i, lab in ((0, "0"), (50, "50"), (100, "100")):
            self.text(x0 + i, 19.1, lab, 6.2, "center")
        self.fit_text(x0, 15.4, caption, 7.8, 100)

    def footer(self):
        self.text(18, 37.0, "ChArUco：5 × 6 方格 · 方格 24 mm · 码边 18 mm", 9.2)
        self.text(18, 32.8, "DICT_5X5_100 · ID 0-14 · 白格内行优先", 8.2)
        self.text(18, 28.6, "OpenCV: CharucoBoard(5, 6, 0.024, 0.018)", 7.8)

        self.text(162, 57.0, "AprilGrid：4 × 4 · tag36h11 · ID 0-15（行优先）", 9.2)
        self.text(162, 52.8, "标签 24 mm · 间距 7.2 mm · tagSpacing 0.30", 8.2)
        self.text(162, 48.6, "两图案左上角：右 144 mm / 下 5 mm", 8.2)
        self.text(162, 43.5, "若实测 M：全部尺寸（含偏移）× M/100", 8.0)
        self.text(162, 38.8, "例 M=96.0 → 23.04 / 17.28 / 6.91 mm", 7.6)
        self.text(162, 34.2, "打印后粘到刚性平板，勿弯折纸张", 7.6)

    def build(self):
        self.c.setFillColorRGB(1, 1, 1)
        self.c.rect(0, 0, PAGE_W * mm, PAGE_H * mm, stroke=0, fill=1)
        self.header()
        self.charuco()
        self.aprilgrid()
        self.ruler(18, "100 mm 校验尺（左）：两端外沿 = 100.0 mm")
        self.ruler(162, "100 mm 校验尺（右）：与左侧对照")
        self.footer()
        self.c.showPage()
        self.c.save()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default="Hybrid_Calibration_A4_v3_large.pdf")
    args = ap.parse_args()
    Board(args.out).build()
    print("wrote", args.out)
