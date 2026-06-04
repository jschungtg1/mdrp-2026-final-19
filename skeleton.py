#!/usr/bin/env python3

from __future__ import annotations

import math
from typing import Optional

from cv_bridge import CvBridge
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float32


# ──────────────────────────────────────────────────────────────────────────
# 1. Monitor detection
#    화면(밝은 영역)을 어두운 베젤과 분리해 4각형 코너를 추정한 뒤,
#    엣지/Hough 직선으로 각 변을 정밀화하여 코너를 다시 계산한다.
# ──────────────────────────────────────────────────────────────────────────
def _region_for_T(image, T):
    H, W = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    dark = (gray < T).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    dark = cv2.dilate(dark, np.ones((3, 3), np.uint8))
    notdark = (1 - dark).astype(np.uint8)
    seed = (W // 2, H // 2)
    if notdark[seed[1], seed[0]] == 0:
        ys, xs = np.where(notdark[H // 3:2 * H // 3, W // 3:2 * W // 3] > 0)
        if len(xs) == 0:
            return None
        seed = (W // 3 + xs[0], H // 3 + ys[0])
    ff = notdark.copy()
    mask = np.zeros((H + 2, W + 2), np.uint8)
    cv2.floodFill(ff, mask, seed, 2)
    return (ff == 2).astype(np.uint8) * 255


def _best_region(image):
    H, W = image.shape[:2]
    best = None
    best_area = 0
    for T in [60, 68, 76, 85, 95]:
        r = _region_for_T(image, T)
        if r is None:
            continue
        area = r.sum() / 255
        frac = area / (H * W)
        border = r[0, :].sum() + r[-1, :].sum() + r[:, 0].sum() + r[:, -1].sum()
        if frac < 0.1 or frac > 0.7 or border > 0:
            continue
        if area > best_area:
            best_area = area
            best = r
    return best


def _approx_corners(r):
    cnts, _ = cv2.findContours(r, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(c).reshape(-1, 2).astype(np.float32)
    s = hull[:, 0] + hull[:, 1]
    d = hull[:, 0] - hull[:, 1]
    tl = hull[np.argmin(s)]
    br = hull[np.argmax(s)]
    tr = hull[np.argmax(d)]
    bl = hull[np.argmin(d)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def _line_from_pts(p1, p2):
    a = p2[1] - p1[1]
    b = p1[0] - p2[0]
    c = a * p1[0] + b * p1[1]
    n = np.hypot(a, b) + 1e-9
    return np.array([a / n, b / n, c / n])


def _fit_line(pts):
    pts = np.asarray(pts, dtype=np.float32)
    vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
    a = -vy
    b = vx
    c = a * x0 + b * y0
    n = np.hypot(a, b) + 1e-9
    return np.array([a / n, b / n, c / n])


def _dist(line, p):
    return abs(line[0] * p[0] + line[1] * p[1] - line[2])


def _intersect(l1, l2):
    A = np.array([[l1[0], l1[1]], [l2[0], l2[1]]])
    bb = np.array([l1[2], l2[2]])
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    return np.linalg.solve(A, bb).astype(np.float32)


def _ang_of(line):
    return np.degrees(np.arctan2(-line[0], line[1])) % 180


def _mon_quad(image):
    H, W = image.shape[:2]
    r = _best_region(image)
    if r is None:
        return None
    r = cv2.morphologyEx(r, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    corners = _approx_corners(r)
    tl, tr, br, bl = corners
    approx_lines = {
        'top': _line_from_pts(tl, tr), 'right': _line_from_pts(tr, br),
        'bot': _line_from_pts(br, bl), 'left': _line_from_pts(bl, tl),
    }
    apos = {'left': (tl[0] + bl[0]) / 2, 'right': (tr[0] + br[0]) / 2,
            'top': (tl[1] + tr[1]) / 2, 'bot': (br[1] + bl[1]) / 2}
    ys, xs = np.where(r > 0)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    rw, rh = max(x1 - x0, 1), max(y1 - y0, 1)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    e = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 40, 120)
    segs = cv2.HoughLinesP(e, 1, np.pi / 360, threshold=45,
                           minLineLength=int(min(H, W) * 0.16), maxLineGap=22)
    cand = {'top': [], 'bot': [], 'left': [], 'right': []}
    if segs is not None:
        for s in segs:
            x1s, y1s, x2s, y2s = [float(v) for v in s[0]]
            ang = np.degrees(np.arctan2(y2s - y1s, x2s - x1s)) % 180
            mx, my = (x1s + x2s) / 2, (y1s + y2s) / 2
            horiz = (ang < 25 or ang > 155)
            vert = (65 < ang < 115)
            if horiz:
                if abs(x2s - x1s) < rw * 0.42:
                    continue
                if my < y0 - rh * 0.15 or my > y1 + rh * 0.15:
                    continue
                (cand['top'] if my < (y0 + y1) / 2 else cand['bot']).append(
                    (my, ang, [[x1s, y1s], [x2s, y2s]]))
            elif vert:
                if abs(y2s - y1s) < rh * 0.32:
                    continue
                if mx < x0 - rw * 0.15 or mx > x1 + rw * 0.15:
                    continue
                (cand['left'] if mx < (x0 + x1) / 2 else cand['right']).append(
                    (mx, ang, [[x1s, y1s], [x2s, y2s]]))
    refined = dict(approx_lines)

    def angdiff(a, b):
        d = abs(a - b) % 180
        return min(d, 180 - d)

    def choose(lst, target, anchor_ang=None):
        if not lst:
            return None
        flt = lst
        if anchor_ang is not None:
            flt = [t for t in lst if angdiff(t[1], anchor_ang) < 14]
            if not flt:
                return None
        vals = np.array([v for v, _, _ in flt])
        sel = vals[int(np.argmin(np.abs(vals - target)))]
        pts = []
        for v, a, seg in flt:
            if abs(v - sel) <= max(rw, rh) * 0.035:
                pts += seg
        return _fit_line(pts) if len(pts) >= 2 else None

    Lt = choose(cand['top'], apos['top'])
    if Lt is not None:
        refined['top'] = Lt
    Ll = choose(cand['left'], apos['left'])
    if Ll is not None:
        refined['left'] = Ll
    Lb = choose(cand['bot'], apos['bot'], _ang_of(refined['top']))
    if Lb is not None:
        refined['bot'] = Lb
    Lr = choose(cand['right'], apos['right'], _ang_of(refined['left']))
    if Lr is not None:
        refined['right'] = Lr
    tl2 = _intersect(refined['top'], refined['left'])
    tr2 = _intersect(refined['top'], refined['right'])
    br2 = _intersect(refined['bot'], refined['right'])
    bl2 = _intersect(refined['bot'], refined['left'])
    out = [tl2, tr2, br2, bl2]
    if any(p is None for p in out):
        return corners
    out = np.array(out, dtype=np.float32)
    if np.any(out < -W * 0.15) or np.any(out[:, 0] > W * 1.15) or np.any(out[:, 1] > H * 1.15):
        return corners
    a = cv2.contourArea(out)
    if a < H * W * 0.08 or a > H * W * 0.85:
        return corners
    return out


def _order_quad(pts):
    """Order 4 points as (tl, tr, br, bl) via angular sort around the centroid.

    Robust to perspective / rotation, unlike a raw x±y argmin/argmax, and
    never produces a self-intersecting (bow-tie) quad.
    """
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]
    i0 = int(np.argmin(pts[:, 0] + pts[:, 1]))          # top-left = min(x+y)
    pts = np.roll(pts, -i0, axis=0)
    if pts[1, 0] < pts[3, 0]:                            # enforce clockwise
        pts = pts[[0, 3, 2, 1]]
    return pts.astype(np.float32)


def _quad_region_scores(quad, region):
    """Return (iou, coverage, purity) of a quad against the screen region mask.

    coverage = fraction of the region covered by the quad (missing screen ->
    low). purity = fraction of the quad that is screen (spilling onto
    background / slashing across content -> low).
    """
    H, W = region.shape[:2]
    m = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(m, quad.astype(np.int32), 1)
    rb = (region > 0).astype(np.uint8)
    inter = int((m & rb).sum())
    union = int((m | rb).sum())
    if union == 0:
        return 0.0, 0.0, 0.0
    cov = inter / max(int(rb.sum()), 1)
    pur = inter / max(int(m.sum()), 1)
    return inter / union, cov, pur


def detect_monitor(image):
    """
    Detect the monitor corners in the input BGR image.
    Return: top_left, top_right, bottom_right, bottom_left  (each (x, y)),
            or (None, None, None, None) if detection fails.

    Strategy: the bright-screen flood-fill region is the most reliable cue, so
    a min-area rotated rectangle of that region is used as a stable backbone.
    Perspective-aware candidates (a 4-point polygon of the region and the
    edge-refined quad) are accepted only when they hug that backbone and match
    the region better, which keeps true perspective correction while rejecting
    corners that slash inward onto internal content edges (red-carpet) or get
    pulled by background objects / weak bezels (SNU ROBOCON).
    """
    H, W = image.shape[:2]
    r = _best_region(image)
    if r is None:
        return None, None, None, None
    r = cv2.morphologyEx(r, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(r, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, None, None, None
    c = max(cnts, key=cv2.contourArea)

    # Backbone: min-area rotated rectangle of the screen region.
    mar = _order_quad(cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float32))

    # Perspective-aware candidates.
    persp = []
    peri = cv2.arcLength(c, True)
    for ef in (0.02, 0.03, 0.04, 0.05):
        ap = cv2.approxPolyDP(c, ef * peri, True)
        if len(ap) == 4 and cv2.isContourConvex(ap):
            persp.append(_order_quad(ap.reshape(-1, 2)))
            break
    mq = _mon_quad(image)
    if mq is not None:
        persp.append(_order_quad(mq))

    best = mar
    best_iou, _, _ = _quad_region_scores(mar, r)
    tol = max(14.0, 0.05 * math.hypot(H, W))
    for p in persp:
        if np.max(np.linalg.norm(p - mar, axis=1)) > tol:
            continue  # not a clean perspective refinement of the rectangle
        iou, cov, pur = _quad_region_scores(p, r)
        if pur > 0.90 and cov > 0.88 and iou > best_iou + 0.005:
            best, best_iou = p, iou

    # Validity gates.
    if best_iou < 0.55:
        return None, None, None, None
    if (np.any(best < -W * 0.15) or np.any(best[:, 0] > W * 1.15) or
            np.any(best[:, 1] > H * 1.15)):
        return None, None, None, None
    area = cv2.contourArea(최고)
    if area < H * W * 0.05 or area > H * W * 0.9:
        return None, None, None, None

    tl, tr, br, bl = best
    return ((float(tl[0]), float(tl[1])), (float(tr[0]), float(tr[1])),
            (float(br[0]), float(br[1])), (float(bl[0]), float(bl[1])))


# ──────────────────────────────────────────────────────────────────────────
# 2. Rectify (force 16:9; rotate portrait monitors to landscape first)
# ──────────────────────────────────────────────────────────────────────────
def rectify_monitor(image, top_left, top_right, bottom_right, bottom_left):
    """
    Perspective-transform the detected monitor into a front-facing 16:9 view.
    If the detected monitor is taller than wide (portrait), rotate it 90°
    to landscape before forcing the 16:9 ratio.
    Return: rectified BGR image, or None if rectification fails.
    """
    if top_left is None or top_right is None or bottom_right is None or bottom_left is None:
        return None
    tl = np.asarray(top_left, dtype=np.float32)
    tr = np.asarray(top_right, dtype=np.float32)
    br = np.asarray(bottom_right, dtype=np.float32)
    bl = np.asarray(bottom_left, dtype=np.float32)

    wt = np.linalg.norm(tr - tl)
    wb = np.linalg.norm(br - bl)
    mw = int(max(wt, wb))
    hr = np.linalg.norm(br - tr)
    hl = np.linalg.norm(bl - tl)
    mh = int(max(hr, hl))
    if mw < 1 or mh < 1:
        return None

    src = np.array([tl, tr, br, bl], dtype=np.float32)
    dst = np.array([[0, 0], [mw - 1, 0], [mw - 1, mh - 1], [0, mh - 1]],
                   dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    rectified = cv2.warpPerspective(image, M, (mw, mh))

    # Portrait monitor -> rotate to landscape.
    if mh > mw:
        rectified = cv2.rotate(rectified, cv2.ROTATE_90_CLOCKWISE)

    h, w = rectified.shape[:2]
    # Force 16:9.
    if w / h > 16 / 9:
        nh = int(round(w * 9 / 16))
        if nh >= 1:
            rectified = cv2.resize(rectified, (w, nh))
    else:
        nw = int(round(h * 16 / 9))
        if nw >= 1:
            rectified = cv2.resize(rectified, (nw, h))

    # Cap output resolution.
    h, w = rectified.shape[:2]
    max_dim = 1280
    if w > max_dim or h > max_dim:
        s = max_dim / max(w, h)
        rectified = cv2.resize(rectified, (max(1, int(w * s)), max(1, int(h * s))))
    return rectified


# ──────────────────────────────────────────────────────────────────────────
# 3. Line detection
#    배경(큰 블러) 대비 두드러지는 전경 마스크들을 만든 뒤, 각 마스크에서
#    HoughLinesP로 직선 후보를 모으고 (밀도·두께·고립성·연속성·덩어리 여부)
#    검증을 통과한 후보 중 가장 긴 선을 고른다.
# ──────────────────────────────────────────────────────────────────────────
def _ld_build(inner):
    H, W = inner.shape[:2]
    lab = cv2.cvtColor(inner, cv2.COLOR_BGR2LAB).astype(np.float32)
    ks = int(min(H, W) * 0.12) | 1
    ks = max(ks, 15)
    bg = cv2.GaussianBlur(inner, (ks, ks), 0)
    bglab = cv2.cvtColor(bg, cv2.COLOR_BGR2LAB).astype(np.float32)
    dL = lab[:, :, 0] - bglab[:, :, 0]
    da = lab[:, :, 1] - bglab[:, :, 1]
    db = lab[:, :, 2] - bglab[:, :, 2]
    cdev = np.sqrt(da ** 2 + db ** 2)
    S = np.sqrt(dL ** 2 + da ** 2 + db ** 2)
    cand = [('dark', dL < -20), ('bright', dL > 22), ('colorhi', cdev > 24),
            ('colorlo', cdev > 13), ('sal', S > 14)]
    out = []
    for nm, mk in cand:
        m = (mk.astype(np.uint8)) * 255
        f = (m > 0).mean()
        if 0.0008 < f < 0.40:
            out.append((nm, m))
    return out


def _ld_hough(mask, min_len, max_gap):
    lines = cv2.HoughLinesP(mask, 1, np.pi / 360, threshold=20,
                            minLineLength=min_len, maxLineGap=max_gap)
    if lines is None:
        return []
    return [tuple(float(v) for v in ln[0]) for ln in lines]


def _ld_density(mask, x1, y1, x2, y2, band=2):
    n = int(math.hypot(x2 - x1, y2 - y1))
    if n < 2:
        return 0.0
    H, W = mask.shape
    xs = np.linspace(x1, x2, n)
    ys = np.linspace(y1, y2, n)
    dx, dy = x2 - x1, y2 - y1
    L = math.hypot(dx, dy)
    nx, ny = -dy / L, dx / L
    hit = np.zeros(n, dtype=bool)
    for off in range(-band, band + 1):
        ix = np.clip((xs + nx * off).astype(int), 0, W - 1)
        iy = np.clip((ys + ny * off).astype(int), 0, H - 1)
        hit |= mask[iy, ix] > 0
    return float(hit.mean())


def _ld_maxrun(mask, x1, y1, x2, y2, band=1):
    n = int(math.hypot(x2 - x1, y2 - y1))
    if n < 2:
        return 0.0
    H, W = mask.shape
    xs = np.linspace(x1, x2, n)
    ys = np.linspace(y1, y2, n)
    dx, dy = x2 - x1, y2 - y1
    L = math.hypot(dx, dy)
    nx, ny = -dy / L, dx / L
    hit = np.zeros(n, dtype=bool)
    for off in range(-band, band + 1):
        ix = np.clip((xs + nx * off).astype(int), 0, W - 1)
        iy = np.clip((ys + ny * off).astype(int), 0, H - 1)
        hit |= mask[iy, ix] > 0
    best = cur = 0
    for v in hit:
        cur = cur + 1 if v else 0
        if cur > best:
            best = cur
    return best / n


def _ld_thickness(mask, x1, y1, x2, y2, maxr=40):
    L = math.hypot(x2 - x1, y2 - y1)
    if L < 2:
        return 999.0
    ux, uy = (x2 - x1) / L, (y2 - y1) / L
    nx, ny = -uy, ux
    H, W = mask.shape
    ths = []
    for t in np.linspace(0.1, 0.9, 13):
        cx, cy = x1 + t * (x2 - x1), y1 + t * (y2 - y1)
        cnt = 0
        for s in range(0, maxr):
            xx, yy = int(cx + nx * s), int(cy + ny * s)
            if 0 <= xx < W and 0 <= yy < H and mask[yy, xx] > 0:
                cnt += 1
            else:
                break
        for s in range(1, maxr):
            xx, yy = int(cx - nx * s), int(cy - ny * s)
            if 0 <= xx < W and 0 <= yy < H and mask[yy, xx] > 0:
                cnt += 1
            else:
                break
        ths.append(cnt)
    return float(np.median(ths))


def _ld_isolated(mask, x1, y1, x2, y2, thickness):
    L = math.hypot(x2 - x1, y2 - y1)
    if L < 2:
        return 0.0
    off = thickness / 2.0 + 5.0
    ux, uy = (x2 - x1) / L, (y2 - y1) / L
    nx, ny = -uy, ux
    H, W = mask.shape
    sides = []
    for sgn in (-1, 1):
        bg = tot = 0
        for t in np.linspace(0.12, 0.88, 22):
            cx, cy = x1 + t * (x2 - x1), y1 + t * (y2 - y1)
            xx = int(cx + nx * off * sgn)
            yy = int(cy + ny * off * sgn)
            if 0 <= xx < W and 0 <= yy < H:
                tot += 1
                if mask[yy, xx] == 0:
                    bg += 1
        sides.append(bg / max(tot, 1))
    return min(sides)


def _ld_area_ratio(labels, stats, x1, y1, x2, y2, L, th):
    n = max(8, int(L))
    H, W = labels.shape
    xs = np.linspace(x1, x2, n)
    ys = np.linspace(y1, y2, n)
    dx, dy = x2 - x1, y2 - y1
    LL = math.hypot(dx, dy)
    if LL < 1:
        return 999.0
    nx, ny = -dy / LL, dx / LL
    labs = []
    for off in (-1, 0, 1):
        ix = np.clip((xs + nx * off).astype(int), 0, W - 1)
        iy = np.clip((ys + ny * off).astype(int), 0, H - 1)
        labs.append(labels[iy, ix])
    labs = np.concatenate(labs)
    labs = labs[labs > 0]
    if len(labs) == 0:
        return 999.0
    vals, cnts = np.unique(labs, return_counts=True)
    dom = vals[np.argmax(cnts)]
    area = stats[dom, cv2.CC_STAT_AREA]
    return area / max(L * max(th, 2.0), 1.0)


def detect_line(rectified):
    """
    Detect the longest line inside the rectified monitor image.
    Return: (x1, y1, x2, y2), or None if line detection fails.
    """
    if rectified is None:
        return None
    h, w = rectified.shape[:2]
    mg = max(8, int(min(h, w) * 0.045))
    inner = rectified[mg:h - mg, mg:w - mg]
    H, W = inner.shape[:2]
    if H < 20 or W < 20:
        return None
    masks = _ld_build(inner)
    min_len = int(min(H, W) * 0.16)
    max_gap = int(min(H, W) * 0.10)
    max_w = max(6.0, min(H, W) * 0.045)
    k3 = np.ones((3, 3), np.uint8)
    best = None
    for nm, m in masks:
        mc = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k3)
        md = cv2.dilate(mc, k3)
        _, labels, stats, _ = cv2.connectedComponentsWithStats((mc > 0).astype(np.uint8), 8)
        for (x1, y1, x2, y2) in _ld_hough(md, min_len, max_gap):
            L = math.hypot(x2 - x1, y2 - y1)
            if L < min_len:
                continue
            dens = _ld_density(md, x1, y1, x2, y2, band=2)
            if dens < 0.75:
                continue
            th = _ld_thickness(mc, x1, y1, x2, y2)
            if th > max_w:
                continue
            iso = _ld_isolated(mc, x1, y1, x2, y2, th)
            if iso < 0.60:
                continue
            run = _ld_maxrun(mc, x1, y1, x2, y2, band=1)
            if run < 0.55:
                continue
            ar = _ld_area_ratio(labels, stats, x1, y1, x2, y2, L, th)
            if ar > 1.5:
                continue
            score = L * (0.5 + 0.5 * iso) * (0.5 + 0.5 * run)
            if best is None or score > best[0]:
                best = (score, (x1, y1, x2, y2))
    if best is None:
        return None
    x1, y1, x2, y2 = best[1]
    return (int(round(x1 + mg)), int(round(y1 + mg)),
            int(round(x2 + mg)), int(round(y2 + mg)))


# ──────────────────────────────────────────────────────────────────────────
# 4. Angle calculation
#    수직(위) = 0°, 왼쪽 기울기 = +, 오른쪽 기울기 = −, 범위 −90 ~ +90.
# ──────────────────────────────────────────────────────────────────────────
def calculate_angle(line) -> Optional[float]:
    """
    Calculate the line angle in degrees in the rectified monitor coordinate
    system. Return None if the angle cannot be calculated.
    """
    if line is None:
        return None
    x1, y1, x2, y2 = line
    dx = x2 - x1
    dy = y2 - y1
    if dx == 0 and dy == 0:
        return None
    if dy > 0:
        dx, dy = -dx, -dy
    angle = -float(np.degrees(np.arctan2(dx, -dy)))
    if angle > 90:
        angle -= 180
    elif angle < -90:
        angle += 180
    return angle


class LineDetector(Node):
    def __init__(self) -> None:
        super().__init__("line_detector_node")

        self.declare_parameter("topic_image", "/camera/camera/color/image_raw")
        self.declare_parameter("topic_student", "/student/angle")

        topic_image = str(self.get_parameter("topic_image").value)
        topic_student = str(self.get_parameter("topic_student").value)

        self.bridge = CvBridge()

        self.image_sub = self.create_subscription(
            Image,
            topic_image,
            self.image_callback,
            10,
        )

        self.angle_pub = self.create_publisher(
            Float32,
            topic_student,
            10,
        )

        self.line_pub = self.create_publisher(
            Image,
            "/debug/line",
            10,
        )

        self.get_logger().info(
            f"Line detector started. Subscribing to {topic_image!r}, "
            f"publishing to {topic_student!r}."
        )

    def image_callback(self, msg: Image) -> None:
        try:
            image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as exc:
            self.get_logger().warning(f"Failed to convert image: {exc!r}")
            return

        # 1. Detect monitor.
        top_left, top_right, bottom_right, bottom_left = detect_monitor(image)
        if any(p is None for p in (top_left, top_right, bottom_right, bottom_left)):
            self.get_logger().warning("Monitor not detected.")
            return

        # 2. Rectify monitor.
        rectified = rectify_monitor(image, top_left, top_right, bottom_right, bottom_left)
        if rectified is None:
            self.get_logger().warning("Monitor not rectified.")
            return

        # 3. Detect line.
        line = detect_line(rectified)
        if line is None:
            self.get_logger().warning("Line not detected.")
            return
        self._debug_line(msg, rectified, line)

        # 4. Calculate and publish angle.
        angle = calculate_angle(line)
        if angle is None:
            self.get_logger().warning("Angle not calculated.")
            return

        angle_msg = Float32()
        angle_msg.data = float(angle)
        self.angle_pub.publish(angle_msg)

        self.get_logger().info(f"Line angle: {float(angle):.2f} deg")

    def _debug_line(self, msg, rectified, line) -> None:
        debug_line = rectified.copy()

        x1, y1, x2, y2 = line
        cv2.line(
            debug_line,
            (int(x1), int(y1)),
            (int(x2), int(y2)),
            (0, 0, 255),
            6,
        )

        debug_line_msg = self.bridge.cv2_to_imgmsg(debug_line, encoding="bgr8")
        debug_line_msg.header = msg.header
        self.line_pub.publish(debug_line_msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = LineDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
