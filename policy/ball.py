"""Wrist-camera ball-on-blade geometry: the detector, paddle-face overlap, skin and overlay helpers.

The wrist camera and the paddle are rigid on the gripper, so the ball's position on the blade follows
from one wrist RGB frame and a fixed camera->blade transform: the orange blob's centred ray meets the
plane ``ball_radius_m`` above the blade (a ball resting or rolling) or a plane at its apparent-size
height when clearly airborne.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

# Reference-detector defaults (so101-pingpong-balance perception, narrowed for the red paddle face:
# the ball is hue 19-27, saturation 170+).
DEFAULT_HSV_LO = (10, 150, 110)
DEFAULT_HSV_HI = (32, 255, 255)
DEFAULT_ELLIPSE_CENTRE = (-0.0046, 0.0)
DEFAULT_ELLIPSE_RADII = (0.083, 0.0765)

KERNEL = np.ones((3, 3), np.uint8)
ROI_MARGIN_M = 0.03       # search region: the blade disc plus this, from face to flight height
BLADE_EDGE_M = 0.01       # a ball centre may lie this far past the playing surface
FLIGHT_MAX_M = 0.15       # search for a falling/thrown ball up to this height above the face
RESTING_MARGIN_M = 0.02   # a size-ranged centre this close to the face is taken as resting on it
MIN_AREA_PX = 40
MIN_FILL = 0.2
MAX_ASPECT = 2.5
RADIUS_RATIO_RANGE = (0.7, 1.5)
MIN_AREA_RATIO = 0.2
MIN_LIFT_CLEARANCE_M = 0.015


def view_angle_deg(T_camera_blade) -> float:
    """Acute angle between the blade normal and the camera ray to the blade centre.

    0 deg is a face-on blade; 90 deg is edge-on, where the ball cannot be located on the blade.
    """
    T = np.asarray(T_camera_blade, float)
    normal = T[:3, 2]
    normal = normal / max(np.linalg.norm(normal), 1e-12)
    ray = T[:3, 3]
    ray = ray / max(np.linalg.norm(ray), 1e-12)
    cosine = float(np.clip(abs(normal @ ray), 0.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def skin_pixels(rgb, hsv_lo=DEFAULT_HSV_LO, hsv_hi=DEFAULT_HSV_HI) -> int:
    """Skin-coloured pixels in the whole wrist image (a hand near the paddle)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = [hsv[..., i].astype(int) for i in range(3)]
    orange = cv2.dilate(cv2.inRange(hsv, np.asarray(hsv_lo, np.uint8), np.asarray(hsv_hi, np.uint8)),
                        np.ones((9, 9), np.uint8)) > 0
    skin = ((h >= 6) & (h <= 25) & (s >= 30) & (s <= 150) & (v >= 70) & ~orange).astype(np.uint8)
    return int(np.count_nonzero(cv2.morphologyEx(skin, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))))


def face_iou(rgb, K, T_camera_blade, face="red", *, ellipse_centre=DEFAULT_ELLIPSE_CENTRE,
             ellipse_radii=DEFAULT_ELLIPSE_RADII, hsv_lo=DEFAULT_HSV_LO, hsv_hi=DEFAULT_HSV_HI,
             wrist_skin_rows: bool = True) -> float:
    """Overlap (IoU) of the paddle face in the wrist image with the calibrated blade ellipse.

    The camera and the paddle both ride on the link, so this does not depend on the arm pose: a drop
    means the paddle moved in the gripper since calibration. ``face``: the mount file's side, ``red``
    or ``dark`` (dark unsaturated pixels near the calibrated outline, since the desk and shadows are
    dark too).
    """
    K = np.asarray(K, float)
    T = np.asarray(T_camera_blade, float)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = [hsv[..., i].astype(int) for i in range(3)]
    cx, cy = ellipse_centre
    rx, ry = ellipse_radii

    def outline_points():
        points = []
        for angle in np.linspace(0, 2 * math.pi, 90, endpoint=False):
            point = T @ np.array([cx + rx * math.cos(angle), cy + ry * math.sin(angle), 0.0, 1.0])
            points.append((K @ point[:3])[:2] / point[2])
        return points

    if face == "dark":
        expected = np.zeros(rgb.shape[:2], np.uint8)
        cv2.fillPoly(expected, [np.round(np.array(outline_points())).astype(np.int32)], 1)
        near = cv2.dilate(expected, np.ones((61, 61), np.uint8))
        red = ((v < 120) & (s < 70)).astype(np.uint8) & near
    else:
        # Redness rather than an absolute saturation/value band: the red rubber stays red when
        # the wrist camera overexposes it (s ~100, v ~250) and when exposure is turned down.
        redness = rgb[..., 0].astype(int) - np.maximum(rgb[..., 1], rgb[..., 2]).astype(int)
        red = (((h <= 8) | (h >= 170)) & (redness > 20) & (v >= 60)).astype(np.uint8)
    red = cv2.morphologyEx(red, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(red)
    if count < 2:
        return 0.0
    red = (labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    contours = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    red = np.zeros_like(red)
    cv2.drawContours(red, contours, -1, 1, -1)  # fill the ball and sticker holes
    orange = cv2.inRange(hsv, np.asarray(hsv_lo, np.uint8), np.asarray(hsv_hi, np.uint8)) > 0
    rows = np.arange(rgb.shape[0])[:, None]
    skin = (h >= 6) & (h <= 25) & (s >= 30) & (s <= 150) & (v >= 70)  # a hand over the face is not the paddle moving
    occluder = orange | skin
    if wrist_skin_rows:  # the wrist camera's dark grip band at the bottom of the frame
        occluder = occluder | ((s < 70) & (v > 140) & (rows > 300))
    grip = cv2.dilate(occluder.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
    disc = np.zeros(rgb.shape[:2], np.uint8)
    cv2.fillPoly(disc, [np.round(np.array(outline_points())).astype(np.int32)], 1)
    disc, face_mask = disc > 0, red > 0
    union = np.count_nonzero((disc | face_mask) & ~grip)
    return float(np.count_nonzero(disc & face_mask & ~grip) / union) if union else 0.0


class WristBallDetector:
    """Ball on the blade from one wrist RGB frame, with a fixed camera->blade transform."""

    def __init__(self, K, T_camera_blade, shape, blade_radius_m: float, ball_radius_m: float,
                 hsv_lo=DEFAULT_HSV_LO, hsv_hi=DEFAULT_HSV_HI, *,
                 roi_margin_m: float = ROI_MARGIN_M, flight_max_m: float = FLIGHT_MAX_M,
                 resting_margin_m: float = RESTING_MARGIN_M, blade_edge_m: float = BLADE_EDGE_M,
                 min_area_px: int = MIN_AREA_PX, min_fill: float = MIN_FILL, max_aspect: float = MAX_ASPECT,
                 radius_ratio_range=(0.7, 1.5), min_area_ratio: float = MIN_AREA_RATIO,
                 min_lift_clearance_m: float = MIN_LIFT_CLEARANCE_M,
                 ellipse_centre=DEFAULT_ELLIPSE_CENTRE, ellipse_radii=DEFAULT_ELLIPSE_RADII,
                 rest_height_m: float | None = None):
        self.K = np.asarray(K, float)
        self.T = np.asarray(T_camera_blade, float)
        # Physical height of a resting ball centre in this blade frame (face offset + ball radius);
        # None keeps the ball_radius plane. Resting detections are still reported at z = ball_radius.
        self.rest_height = None if rest_height_m is None else float(rest_height_m)
        self.blade_radius = float(blade_radius_m)
        self.ball_radius = float(ball_radius_m)
        self.hsv_lo = np.asarray(hsv_lo, np.uint8)
        self.hsv_hi = np.asarray(hsv_hi, np.uint8)
        self.roi_margin_m = float(roi_margin_m)
        self.flight_max_m = float(flight_max_m)
        self.resting_margin_m = float(resting_margin_m)
        self.blade_edge_m = float(blade_edge_m)
        self.min_area_px = int(min_area_px)
        self.min_fill = float(min_fill)
        self.max_aspect = float(max_aspect)
        self.radius_ratio_range = tuple(radius_ratio_range)
        self.min_area_ratio = float(min_area_ratio)
        self.min_lift_clearance_m = float(min_lift_clearance_m)
        self.ellipse_centre = tuple(ellipse_centre)
        self.ellipse_radii = tuple(ellipse_radii)
        height, width = shape
        self.focal = (self.K[0, 0] + self.K[1, 1]) / 2
        centre = self.T @ np.array([0.0, 0.0, self.ball_radius, 1.0])
        if centre[2] <= 0.05:
            raise ValueError("the blade is not in front of the wrist camera")
        # Region: the blade disc (plus margin) from the face to flight_max_m above it, projected.
        ring = []
        for angle in np.linspace(0, 2 * math.pi, 48, endpoint=False):
            for lift in (0.0, self.ball_radius, self.flight_max_m):
                r = self.blade_radius + self.roi_margin_m
                point = self.T @ np.array([r * math.cos(angle), r * math.sin(angle), lift, 1.0])
                if point[2] > 0.02:
                    ring.append((self.K @ point[:3])[:2] / point[2])
        self.roi = np.zeros((height, width), np.uint8)
        hull = cv2.convexHull(np.round(np.array(ring)).astype(np.int32))
        cv2.fillConvexPoly(self.roi, hull, 255)
        self.hull = hull
        inner = []
        for angle in np.linspace(0, 2 * math.pi, 64, endpoint=False):
            point = self.T @ np.array([0.85 * self.blade_radius * math.cos(angle),
                                       0.85 * self.blade_radius * math.sin(angle), 0, 1])
            inner.append((self.K @ point[:3])[:2] / point[2])
        self.inner = np.zeros((height, width), np.uint8)
        cv2.fillPoly(self.inner, [np.round(np.array(inner)).astype(np.int32)], 255)

    def view_angle_deg(self) -> float:
        return view_angle_deg(self.T)

    def detect(self, rgb) -> dict:
        """The ball's centre in the blade frame, resting or in the air.

        Its range along the pixel ray comes from its apparent size (enclosing circle of the orange
        blob, robust to the specular highlight that bites into the blob); a centre within
        ``resting_margin_m`` of the face is replaced by the ray's crossing of the plane
        ``ball_radius`` above the face, which is far more precise for a ball on the blade.
        """
        mask = cv2.inRange(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), self.hsv_lo, self.hsv_hi)
        mask = cv2.morphologyEx(cv2.bitwise_and(mask, self.roi), cv2.MORPH_OPEN, KERNEL)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if count <= 1:
            return {"status": "not_seen"}
        best = None
        for k in range(1, count):
            area = float(stats[k, cv2.CC_STAT_AREA])
            width, height = stats[k, cv2.CC_STAT_WIDTH], stats[k, cv2.CC_STAT_HEIGHT]
            if (area < self.min_area_px or area / (width * height) < self.min_fill
                    or max(width, height) > self.max_aspect * min(width, height)):
                continue
            x0, y0 = stats[k, cv2.CC_STAT_LEFT], stats[k, cv2.CC_STAT_TOP]
            blob = (labels[y0:y0 + height, x0:x0 + width] == k).astype(np.uint8)
            contour = max(cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
            (cx, cy), radius_px = cv2.minEnclosingCircle(contour)
            cx, cy = cx + x0, cy + y0
            ray = np.array([(cx - self.K[0, 2]) / self.K[0, 0], (cy - self.K[1, 2]) / self.K[1, 1], 1.0])
            ray /= np.linalg.norm(ray)
            ranged = np.linalg.inv(self.T) @ np.r_[ray * self.focal * self.ball_radius / max(radius_px, 1.0), 1.0]
            # Size ranging is noisy (a partial blob reads far): it only decides the height, and only
            # when clearly airborne; the in-plane position always comes from the ray meeting the
            # horizontal plane at that height, which keeps it continuous.
            lift = float(ranged[2]) if ranged[2] > self.ball_radius + self.resting_margin_m else self.ball_radius
            resting = lift == self.ball_radius
            centre = self.on_blade((cx, cy), self.rest_height if resting and self.rest_height else lift)
            if centre is None:
                continue
            if resting:
                centre[2] = self.ball_radius
            if (math.hypot(centre[0], centre[1]) > self.blade_radius + self.blade_edge_m
                    or not self.ball_radius - self.min_lift_clearance_m <= centre[2] <= self.flight_max_m):
                continue
            # A ball, not a speck or a sliver: its outline and filled area match a ball there.
            depth = (self.T @ np.r_[centre, 1.0])[2]
            expected_px = self.focal * self.ball_radius / max(depth, 0.05)
            ratio_low, ratio_high = self.radius_ratio_range
            if not (ratio_low <= radius_px / expected_px <= ratio_high
                    and area / (math.pi * expected_px ** 2) >= self.min_area_ratio):
                continue
            if best is None or area > best[0]:
                best = (area, (cx, cy), radius_px, centre, ranged[:3])
        if best is None:
            return {"status": "no_ball_over_blade"}
        area, (cx, cy), radius_px, centre, ranged = best
        expected = math.pi * (self.focal * self.ball_radius
                              / max((self.T @ np.r_[centre, 1.0])[2], 0.05)) ** 2
        return {"status": "seen", "pixel": [float(cx), float(cy)], "radius_px": float(radius_px), "area_px": area,
                "area_ratio": float(area / expected), "on_blade_m": centre.tolist(),
                "ranged_height_m": float(ranged[2])}

    def face_coverage(self, rgb, face: str = "anything") -> float:
        """Share of the trained blade disc (85 % radius) that shows the paddle face.

        ``face``: ``dark`` (dark unsaturated face), ``red`` (red rubber, robust to overexposure)
        or ``anything`` (the larger of the two, since a paddle can be held either side up).
        """
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        inner = self.inner > 0
        if not inner.any():
            return 0.0
        dark = (hsv[..., 2] < 110) & (hsv[..., 1] < 90)
        hue, saturation, value = [hsv[..., i].astype(int) for i in range(3)]
        redness = rgb[..., 0].astype(int) - np.maximum(rgb[..., 1], rgb[..., 2]).astype(int)
        red = (((hue <= 8) | (hue >= 170)) & (redness > 20) & (value >= 60))
        if face == "dark":
            return float(dark[inner].mean())
        if face == "red":
            return float(red[inner].mean())
        return float((dark | red)[inner].mean())

    def occluders(self, rgb) -> int:
        """Skin-coloured pixels over the blade face (a hand placing or holding the ball)."""
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        ball = cv2.dilate(cv2.inRange(hsv, self.hsv_lo, self.hsv_hi), np.ones((9, 9), np.uint8)) > 0
        hue, saturation, value = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        skin = ((hue >= 6) & (hue <= 25) & (saturation >= 35) & (saturation <= 150) & (value >= 70)
                & ~ball & (self.inner > 0))
        return int(np.count_nonzero(cv2.morphologyEx(skin.astype(np.uint8), cv2.MORPH_OPEN,
                                                     np.ones((5, 5), np.uint8))))

    def face_iou(self, rgb, face="red"):
        return face_iou(rgb, self.K, self.T, face, ellipse_centre=self.ellipse_centre,
                        ellipse_radii=self.ellipse_radii, hsv_lo=self.hsv_lo, hsv_hi=self.hsv_hi)

    def on_blade(self, pixel, lift=None):
        """Ray through ``pixel`` meets the plane ``lift`` above the face; blade-frame point."""
        if lift is None:
            lift = self.ball_radius
        u, v = pixel
        ray = np.array([(u - self.K[0, 2]) / self.K[0, 0], (v - self.K[1, 2]) / self.K[1, 1], 1.0])
        inverse = np.linalg.inv(self.T)
        origin, direction = inverse[:3, 3], inverse[:3, :3] @ ray
        if abs(direction[2]) < 1e-3:
            return None
        distance = (lift - origin[2]) / direction[2]
        if not math.isfinite(distance) or distance <= 0:
            return None
        return origin + distance * direction

    def overlay(self, rgb, result=None):
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        cv2.polylines(image, [self.hull], True, (255, 255, 0), 1)
        for angle in np.linspace(0, 2 * math.pi, 64, endpoint=False):
            point = self.T @ np.array([self.blade_radius * math.cos(angle), self.blade_radius * math.sin(angle), 0, 1])
            pixel = np.round((self.K @ point[:3])[:2] / point[2]).astype(int)
            cv2.circle(image, tuple(int(x) for x in pixel), 1, (0, 255, 0), -1)
        centre = self.T @ np.array([0.0, 0.0, self.ball_radius, 1.0])
        cv2.drawMarker(image, tuple(int(x) for x in np.round((self.K @ centre[:3])[:2] / centre[2])),
                       (0, 255, 0), cv2.MARKER_CROSS, 16, 2)
        if result and result.get("status") == "seen":
            cv2.circle(image, tuple(int(x) for x in np.round(result["pixel"])),
                       int(math.sqrt(result["area_px"] / math.pi)), (0, 0, 255), 2)
        return image


class RgbdBallDetector:
    """Ball on the blade from any calibrated RGB-D camera with the blade pose known at capture.

    Unlike :class:`WristBallDetector` (one fixed camera->blade transform), a fixed external camera
    sees the moving blade, so ``set_pose(T_camera_blade)`` must be called with the blade pose at the
    frame's capture time (FK(q_capture) @ T_tcp_blade) before ``detect(rgb, depth)``. The ball's
    3-D centre comes from the depth at the orange blob (the visible surface plus one radius along
    the ray), converted to the blade frame; the ROI is the projected blade disc plus flight height.
    """

    def __init__(self, K, shape, blade_radius_m: float, ball_radius_m: float,
                 hsv_lo=DEFAULT_HSV_LO, hsv_hi=DEFAULT_HSV_HI, *, roi_margin_m: float = ROI_MARGIN_M,
                 flight_max_m: float = FLIGHT_MAX_M, blade_edge_m: float = BLADE_EDGE_M,
                 min_area_px: int = MIN_AREA_PX, min_fill: float = MIN_FILL, max_aspect: float = MAX_ASPECT,
                 radius_ratio_range=(0.5, 2.0), min_area_ratio: float = 0.15,
                 depth_range_m=(0.08, 5.0)):
        self.K = np.asarray(K, float)
        self.blade_radius = float(blade_radius_m)
        self.ball_radius = float(ball_radius_m)
        self.hsv_lo = np.asarray(hsv_lo, np.uint8)
        self.hsv_hi = np.asarray(hsv_hi, np.uint8)
        self.roi_margin_m = float(roi_margin_m)
        self.flight_max_m = float(flight_max_m)
        self.blade_edge_m = float(blade_edge_m)
        self.min_area_px = int(min_area_px)
        self.min_fill = float(min_fill)
        self.max_aspect = float(max_aspect)
        self.radius_ratio_range = tuple(radius_ratio_range)
        self.min_area_ratio = float(min_area_ratio)
        self.depth_range = tuple(depth_range_m)
        self.height, self.width = shape
        self.focal = float((self.K[0, 0] + self.K[1, 1]) / 2)
        self.T = np.eye(4)
        self.inverse = np.eye(4)
        self.T_world_optical = None
        self.roi = np.zeros((self.height, self.width), np.uint8)
        self.hull = np.zeros((4, 1, 2), np.int32)
        self.wrist_T = None
        self.wrist_origin = None
        self.rest_height = None
        self.wrist_resting_margin_m = RESTING_MARGIN_M

    def set_pose(self, T_camera_blade, T_world_optical=None) -> None:
        """Blade pose in the camera optical frame at the capture time of the next frame.

        ``T_world_optical`` (camera pose in the station world) additionally reports ``world_m``.
        """
        T = np.asarray(T_camera_blade, float)
        if T.shape != (4, 4):
            raise ValueError("T_camera_blade must be 4x4")
        self.T = T
        self.inverse = np.linalg.inv(T)
        self.T_world_optical = None if T_world_optical is None else np.asarray(T_world_optical, float)
        ring = []
        for angle in np.linspace(0, 2 * math.pi, 48, endpoint=False):
            for lift in (0.0, self.ball_radius, self.flight_max_m):
                r = self.blade_radius + self.roi_margin_m
                point = T @ np.array([r * math.cos(angle), r * math.sin(angle), lift, 1.0])
                if point[2] > 0.02:
                    ring.append(tuple((self.K @ point[:3])[:2] / point[2]))
        self.roi[:] = 0
        if len(ring) >= 3:
            self.hull = cv2.convexHull(np.round(np.asarray(ring)).astype(np.int32))
            cv2.fillConvexPoly(self.roi, self.hull, 255)
        else:
            self.hull = np.zeros((4, 1, 2), np.int32)

    def set_wrist_measurement(self, T_camera_blade_wrist, rest_height_m, resting_margin_m: float = RESTING_MARGIN_M):
        """Report resting balls in the wrist detector's blade measurement convention.

        The wrist detector reports a resting ball on the plane ``ball_radius`` above the deploy blade
        frame: its pixel ray meets that plane. The fixed camera's depth gives the true 3-D centre;
        for a resting ball its height is ``rest_height_m`` in the blade frame (physical face plane
        plus ball radius). Project the fixed camera's pixel ray through that resting plane, then along
        the wrist camera's ray onto the measurement plane, so both cameras feed the policy the same
        blade-frame coordinates.
        """
        T = np.asarray(T_camera_blade_wrist, float)
        if T.shape != (4, 4):
            raise ValueError("T_camera_blade_wrist must be 4x4")
        self.wrist_T = T
        self.wrist_origin = np.linalg.inv(T)[:3, 3]
        self.rest_height = float(rest_height_m)
        self.wrist_resting_margin_m = float(resting_margin_m)

    def _wrist_convention(self, pixel, depth_centre):
        """The blade-frame point the wrist detector would report for the ball at ``depth_centre``."""
        if self.wrist_T is None or self.rest_height is None:
            return depth_centre
        if depth_centre[2] > self.ball_radius + self.wrist_resting_margin_m:
            return depth_centre
        cx, cy = pixel
        ray = np.array([(cx - self.K[0, 2]) / self.K[0, 0], (cy - self.K[1, 2]) / self.K[1, 1], 1.0])
        origin = self.inverse[:3, 3]
        direction = self.inverse[:3, :3] @ ray
        if abs(direction[2]) < 1e-6:
            return depth_centre
        distance = (self.rest_height - origin[2]) / direction[2]
        if distance <= 0 or not math.isfinite(distance):
            return depth_centre
        resting = origin + distance * direction
        wrist_origin = self.wrist_origin
        dz = resting[2] - wrist_origin[2]
        if abs(dz) < 1e-6:
            return depth_centre
        t = (self.ball_radius - wrist_origin[2]) / dz
        return wrist_origin + t * (resting - wrist_origin)

    def view_angle_deg(self) -> float:
        return view_angle_deg(self.T)

    def detect(self, rgb, depth) -> dict:
        mask = cv2.inRange(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), self.hsv_lo, self.hsv_hi)
        mask = cv2.morphologyEx(cv2.bitwise_and(mask, self.roi), cv2.MORPH_OPEN, KERNEL)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if count <= 1 or depth is None:
            return {"status": "not_seen" if count <= 1 else "no_ball_over_blade"}
        depth_array = np.asarray(depth, float)
        best = None
        for k in range(1, count):
            area = float(stats[k, cv2.CC_STAT_AREA])
            width, height = stats[k, cv2.CC_STAT_WIDTH], stats[k, cv2.CC_STAT_HEIGHT]
            if (area < self.min_area_px or area / (width * height) < self.min_fill
                    or max(width, height) > self.max_aspect * min(width, height)):
                continue
            x0, y0 = stats[k, cv2.CC_STAT_LEFT], stats[k, cv2.CC_STAT_TOP]
            blob = labels[y0:y0 + height, x0:x0 + width] == k
            depth_sub = depth_array[y0:y0 + height, x0:x0 + width]
            valid = blob & (depth_sub > self.depth_range[0]) & (depth_sub < self.depth_range[1])
            if int(valid.sum()) < max(5, int(0.1 * area)):
                continue
            # Drop background pixels of the same colour that touch the ball (an orange reflection or
            # prop at a very different depth): a sphere's visible cap spans at most its diameter.
            near = float(np.percentile(depth_sub[valid], 10))
            kept = valid & (depth_sub <= near + 2.0 * self.ball_radius + 0.005)
            area = float(kept.sum())
            if area < self.min_area_px:
                continue
            rows, cols = np.nonzero(kept)
            bbox_w = int(cols.max() - cols.min() + 1)
            bbox_h = int(rows.max() - rows.min() + 1)
            if (area / (bbox_w * bbox_h) < self.min_fill
                    or max(bbox_w, bbox_h) > self.max_aspect * min(bbox_w, bbox_h)):
                continue
            sub = kept.astype(np.uint8)
            contour = max(cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
            (cx, cy), radius_px = cv2.minEnclosingCircle(contour)
            cx, cy = cx + x0, cy + y0
            valid = depth_sub[kept]
            # Front-surface depth on the ray through the blob centre: the median over the whole
            # visible cap is deeper than the centre ray on an oblique sphere view.
            ix, iy = int(round(cx - x0)), int(round(cy - y0))
            window = (slice(max(iy - 2, 0), iy + 3), slice(max(ix - 2, 0), ix + 3))
            local = depth_sub[window][kept[window]]
            surface = float(np.median(local)) if local.size >= 3 else float(np.median(valid))
            ray = np.array([(cx - self.K[0, 2]) / self.K[0, 0], (cy - self.K[1, 2]) / self.K[1, 1], 1.0])
            point = ray * surface
            norm = float(np.linalg.norm(point))
            centre_camera = point * ((norm + self.ball_radius) / max(norm, 1e-9))
            centre = (self.inverse @ np.r_[centre_camera, 1.0])[:3]
            if (math.hypot(centre[0], centre[1]) > self.blade_radius + self.blade_edge_m
                    or not self.ball_radius - 0.015 <= centre[2] <= self.flight_max_m):
                continue
            expected_px = self.focal * self.ball_radius / max(surface, 0.05)
            low, high = self.radius_ratio_range
            if not (low <= radius_px / expected_px <= high and area / (math.pi * expected_px ** 2) >= self.min_area_ratio):
                continue
            if best is None or area > best[0]:
                world = (self.T_world_optical[:3, :3] @ centre_camera + self.T_world_optical[:3, 3]
                         if self.T_world_optical is not None else None)
                best = (area, (cx, cy), radius_px, centre, world, surface)
        if best is None:
            return {"status": "no_ball_over_blade"}
        area, (cx, cy), radius_px, centre, world, surface = best
        expected = math.pi * (self.focal * self.ball_radius / max(surface, 0.05)) ** 2
        measured = self._wrist_convention((cx, cy), centre)
        result = {"status": "seen", "pixel": [float(cx), float(cy)], "radius_px": float(radius_px),
                  "area_px": area, "area_ratio": float(area / expected), "depth_m": surface,
                  "on_blade_m": [float(v) for v in measured]}
        if measured is not centre:
            result["on_blade_depth_m"] = [float(v) for v in centre]
        if world is not None:
            result["world_m"] = [float(v) for v in world]
        return result

    def face_iou(self, rgb, face="red", radius=None) -> float:
        r = self.blade_radius if radius is None else float(radius)
        return face_iou(rgb, self.K, self.T, face, ellipse_centre=(0.0, 0.0), ellipse_radii=(r, r),
                        hsv_lo=self.hsv_lo, hsv_hi=self.hsv_hi, wrist_skin_rows=False)

    def face_coverage(self, rgb, face="red", radius=None) -> float:
        """Fraction of the projected blade disc covered by the face colour."""
        r = self.blade_radius if radius is None else float(radius)
        disc = np.zeros(rgb.shape[:2], np.uint8)
        points = []
        for angle in np.linspace(0, 2 * math.pi, 90, endpoint=False):
            point = self.T @ np.array([r * math.cos(angle), r * math.sin(angle), 0.0, 1.0])
            if point[2] > 0.02:
                points.append((self.K @ point[:3])[:2] / point[2])
        if len(points) < 3:
            return 0.0
        cv2.fillPoly(disc, [np.round(np.array(points)).astype(np.int32)], 1)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        h, s, v = [hsv[..., i].astype(int) for i in range(3)]
        if face == "dark":
            face_mask = (v < 120) & (s < 70)
        else:
            redness = rgb[..., 0].astype(int) - np.maximum(rgb[..., 1], rgb[..., 2]).astype(int)
            face_mask = ((h <= 8) | (h >= 170)) & (redness > 20) & (v >= 60)
        total = int(np.count_nonzero(disc))
        return 0.0 if total == 0 else float(np.count_nonzero((disc > 0) & face_mask)) / total

    def hand_pixels(self, rgb) -> int:
        """Skin-coloured pixels inside the projected blade ROI (a hand placing the ball)."""
        if not self.roi.any():
            return 0
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        ball = cv2.dilate(cv2.inRange(hsv, self.hsv_lo, self.hsv_hi), np.ones((9, 9), np.uint8)) > 0
        hue, saturation, value = [hsv[..., i].astype(int) for i in range(3)]
        skin = ((hue >= 6) & (hue <= 25) & (saturation >= 30) & (saturation <= 150) & (value >= 70)
                & ~ball & (self.roi > 0))
        return int(np.count_nonzero(cv2.morphologyEx(skin.astype(np.uint8), cv2.MORPH_OPEN,
                                                     np.ones((5, 5), np.uint8))))

    def overlay(self, rgb, result=None):
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        cv2.polylines(image, [self.hull], True, (255, 255, 0), 1)
        for angle in np.linspace(0, 2 * math.pi, 64, endpoint=False):
            point = self.T @ np.array([self.blade_radius * math.cos(angle), self.blade_radius * math.sin(angle), 0, 1])
            if point[2] > 0.02:
                pixel = np.round((self.K @ point[:3])[:2] / point[2]).astype(int)
                cv2.circle(image, tuple(int(x) for x in pixel), 1, (0, 255, 0), -1)
        centre = self.T @ np.array([0.0, 0.0, self.ball_radius, 1.0])
        if centre[2] > 0.02:
            cv2.drawMarker(image, tuple(int(round(float(x))) for x in (self.K @ centre[:3])[:2] / centre[2]),
                           (0, 255, 0), cv2.MARKER_CROSS, 16, 2)
        if result and result.get("status") == "seen":
            cv2.circle(image, tuple(int(x) for x in np.round(result["pixel"])),
                       int(math.sqrt(result["area_px"] / math.pi)), (0, 0, 255), 2)
        return image


class ColorBallDetector(RgbdBallDetector):
    """Ball on the blade from a fixed camera's colour image alone; the blade pose is known at capture.

    Same ray-meets-plane measurement as :class:`WristBallDetector`, with ``set_pose`` per frame. It needs
    no depth (no alignment, half the USB traffic) but trusts the calibrated height of the face: seen at
    ``v`` degrees from its normal, a face off by ``d`` moves a resting ball by ``d * tan(v)``.
    ``min_area_ratio``: real balls fill 0.45 or more of their outline here, the orange sticker at the
    UR5 paddle's handle up to 0.14. ``resting_margin_m``: size ranging read a rolling ball 15 mm too high
    with 6 mm noise (2026-12-30); taking it for airborne moves it several cm on the face.
    """

    def __init__(self, K, shape, blade_radius_m: float, ball_radius_m: float, *args,
                 radius_ratio_range=RADIUS_RATIO_RANGE, min_area_ratio: float = 0.3,
                 resting_margin_m: float = 0.045,
                 min_lift_clearance_m: float = MIN_LIFT_CLEARANCE_M, rest_height_m: float | None = None, **kwargs):
        super().__init__(K, shape, blade_radius_m, ball_radius_m, *args,
                         radius_ratio_range=radius_ratio_range, min_area_ratio=min_area_ratio, **kwargs)
        self.resting_margin_m = float(resting_margin_m)
        self.min_lift_clearance_m = float(min_lift_clearance_m)
        self.rest_height = None if rest_height_m is None else float(rest_height_m)

    on_blade = WristBallDetector.on_blade

    def detect(self, rgb, depth=None) -> dict:
        result = WristBallDetector.detect(self, rgb)
        if result["status"] == "seen" and self.T_world_optical is not None:
            centre = self.T_world_optical @ self.T @ np.r_[result["on_blade_m"], 1.0]
            result["world_m"] = [float(v) for v in centre[:3]]
        return result
