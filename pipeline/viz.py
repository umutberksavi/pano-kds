"""Sonuçları görüntünün üstüne çizer (PDF raporu ve dışa aktarma için)."""
import cv2
import numpy as np

STAGE_BGR = {0: (94, 197, 34), 1: (21, 204, 250), 2: (22, 115, 249), 3: (68, 68, 239), None: (180, 180, 180)}
LESION_BGR = {"caries": (60, 20, 220), "filling": (230, 200, 20), "root_canal": (240, 120, 40), "crown": (200, 90, 170),
              "implant": (133, 119, 107)}


def render_overlay(img, result, show_numbers=True, show_bone=True, show_lesions=True):
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if show_lesions:
        layer = vis.copy()
        for les in result["lesions"]:
            for poly in les["polygon"]:
                cv2.fillPoly(layer, [np.array(poly, np.int32)], LESION_BGR[les["type"]])
        vis = cv2.addWeighted(layer, 0.45, vis, 0.55, 0)
    for t in result["teeth"]:
        col = STAGE_BGR[t["bone"]["stage"] if t["bone"] else None]
        for poly in t["polygon"]:
            cv2.polylines(vis, [np.array(poly, np.int32)], True, col, 2, cv2.LINE_AA)
        if show_bone and t["bone"]:
            kp = t["bone"]["keypoints"]
            for side in ("mesial", "distal"):
                if f"cej_{side}" in kp:
                    a = tuple(int(round(v)) for v in kp[f"cej_{side}"])
                    b = tuple(int(round(v)) for v in kp[f"crest_{side}"])
                    cv2.line(vis, a, b, (40, 40, 255), 2, cv2.LINE_AA)
                    cv2.circle(vis, a, 3, (80, 230, 80), -1, cv2.LINE_AA)
                    cv2.circle(vis, b, 3, (40, 40, 255), -1, cv2.LINE_AA)
        if show_numbers:
            x0, y0, x1, y1 = t["bbox"]
            cx = (x0 + x1) // 2
            ty = y0 - 6 if t["fdi"] < 30 else y1 + 16
            txt = str(t["fdi"])
            (w, h), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(vis, (cx - w // 2 - 3, ty - h - 3), (cx + w // 2 + 3, ty + 3), (20, 20, 20), -1)
            cv2.putText(vis, txt, (cx - w // 2, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return vis
