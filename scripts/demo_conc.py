import argparse
import os
import os.path as osp
import numpy as np
import cv2
import torch
import gc
import sys
import csv

import os, shutil, uuid
from collections import deque
sys.path.append("./sam2")
from sam2.build_sam import build_sam2_video_predictor
from sam2.sam2_image_predictor import SAM2ImagePredictor
from ultralytics import YOLO
from scipy.optimize import linear_sum_assignment
import cv2, numpy as np, torch, csv
color = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255),
    (255, 255, 0), (255, 0, 255), (0, 255, 255)
]

def load_txt(gt_path):
    with open(gt_path, 'r') as f:
        gt = f.readlines()
    prompts = {}
    for fid, line in enumerate(gt):
        x, y, w, h = map(float, line.split(','))
        x, y, w, h = int(x), int(y), int(w), int(h)
        prompts[fid] = ((x, y, x + w, y + h), 0)
    return prompts

def determine_model_cfg(model_path):
    if "large" in model_path:
        return "configs/samurai/sam2.1_hiera_l.yaml"
    elif "base_plus" in model_path:
        return "configs/samurai/sam2.1_hiera_b+.yaml"
    elif "small" in model_path:
        return "configs/samurai/sam2.1_hiera_s.yaml"
    elif "tiny" in model_path:
        return "configs/samurai/sam2.1_hiera_t.yaml"
    else:
        raise ValueError("Unknown model size in path!")

def prepare_frames_or_path(video_path):
    if video_path.endswith(".mp4") or osp.isdir(video_path):
        return video_path
    else:
        raise ValueError("Invalid video_path format. Should be .mp4 or a directory of jpg frames.")

def mask_to_bbox(mask_bool):
    non_zero = np.argwhere(mask_bool)
    if non_zero.size == 0:
        return (0, 0, 0, 0)
    y_min, x_min = non_zero.min(axis=0).tolist()
    y_max, x_max = non_zero.max(axis=0).tolist()
    return (x_min, y_min, x_max, y_max)

def mask_area(m):
    return int(m.sum()) if (m is not None) else 0

def masks_to_bboxes(obj_ids, id2mask):
    out = {}
    for oid in obj_ids:
        m = id2mask.get(oid)
        if m is not None and m.any():
            out[oid] = mask_to_bbox(m)
        else:
            out[oid] = (0,0,0,0)
    return out

import numpy as np, cv2
from scipy.optimize import linear_sum_assignment

def _as_xyxy4(b):
    """
    把各种可能的 box 表示统一成 (x1,y1,x2,y2) 四元组（int）。
    支持：list/tuple/ndarray/tensor，前4个元素是 xyxy；或 dict 包含 x1,y1,x2,y2；或 xywh。
    非法/空框返回 (0,0,0,0)。
    """
    import numpy as _np
    try:
        # torch.Tensor -> numpy
        if hasattr(b, "detach") and callable(getattr(b, "detach")):
            b = b.detach().cpu().numpy()
        if isinstance(b, (list, tuple, _np.ndarray)):
            if len(b) >= 4:
                x1,y1,x2,y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
                return (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)))
        if isinstance(b, dict):
            # 常见键名
            if all(k in b for k in ("x1","y1","x2","y2")):
                return (int(b["x1"]), int(b["y1"]), int(b["x2"]), int(b["y2"]))
            if all(k in b for k in ("x","y","w","h")):  # xywh -> xyxy
                x1, y1 = float(b["x"]), float(b["y"])
                w,  h  = float(b["w"]), float(b["h"])
                return (int(round(x1)), int(round(y1)), int(round(x1+w)), int(round(y1+h)))
    except Exception:
        pass
    return (0,0,0,0)

def _bbox_center(b):
    x1,y1,x2,y2 = b
    return ((x1+x2)/2.0, (y1+y2)/2.0)

def _bbox_iou(a, b):
    ax1,ay1,ax2,ay2 = a; bx1,by1,bx2,by2 = b
    ix1,iy1 = max(ax1,bx1), max(ay1,by1)
    ix2,iy2 = min(ax2,bx2), min(ay2,by2)
    inter = max(0, ix2-ix1) * max(0, iy2-iy1)
    if inter <= 0:
        return 0.0
    ua = max(0, ax2-ax1) * max(0, ay2-ay1)
    ub = max(0, bx2-bx1) * max(0, by2-by1)
    return float(inter) / float(ua + ub - inter + 1e-6)

# def estimate_motion_priors_from_results(prev_results, obj_ids, restart_idx, K=5):
#     """
#     从上一段 results 里抽取每个 obj_id 在 restart_idx 之前的 K 帧历史，
#     估计：预测中心 pred_center 以及上一帧中心 last_center 和上一帧 bbox
#     """
#     pred_centers = {}
#     last_centers = {}
#     last_bboxes  = {}
#     for oid in obj_ids:
#         traj = []
#         # 从 restart_idx-1 往前取 K 帧
#         for f in range(restart_idx-1, restart_idx-1-K, -1):
#             if f in prev_results:
#                 bb = prev_results[f]["bboxes"].get(oid, (0,0,0,0))
#                 if bb != (0,0,0,0):
#                     traj.append((f, bb))
#         traj = traj[::-1]  # 时间升序
#         if not traj:
#             continue
#         # 末两点估速度
#         cx2,cy2 = _bbox_center(traj[-1][1])
#         if len(traj) >= 2:
#             cx1,cy1 = _bbox_center(traj[-2][1])
#             dt = max(1, traj[-1][0] - traj[-2][0])
#             vx, vy = (cx2-cx1)/dt, (cy2-cy1)/dt
#             px, py = cx2 + vx, cy2 + vy
#         else:
#             px, py = cx2, cy2
#         pred_centers[oid] = (px, py)
#         last_centers[oid] = (cx2, cy2)
#         last_bboxes[oid]  = traj[-1][1]
#     return pred_centers, last_centers, last_bboxes
def estimate_motion_priors_from_results(prev_results, obj_ids, restart_idx, K=5):
    """
    从 prev_results（上一段）估计：
      pred_centers: {oid:(px,py)}   # t0 的预测中心
      last_centers: {oid:(cx,cy)}   # t-1 中心
      last_bboxes:  {oid:(x1,y1,x2,y2)}
      last_vels:    {oid:(vx,vy)}   # 末两帧估速度
    """
    pred_centers, last_centers, last_bboxes, last_vels = {}, {}, {}, {}
    for oid in obj_ids:
        traj = []
        for f in range(restart_idx-1, restart_idx-1-K, -1):
            if f in prev_results:
                bb = prev_results[f]["bboxes"].get(oid, (0,0,0,0))
                if bb != (0,0,0,0):
                    traj.append((f, bb))
        traj = traj[::-1]
        if not traj:
            continue
        cx2, cy2 = ((traj[-1][1][0]+traj[-1][1][2])/2.0, (traj[-1][1][1]+traj[-1][1][3])/2.0)
        if len(traj) >= 2:
            cx1, cy1 = ((traj[-2][1][0]+traj[-2][1][2])/2.0, (traj[-2][1][1]+traj[-2][1][3])/2.0)
            dt = max(1, traj[-1][0] - traj[-2][0])
            vx, vy = (cx2-cx1)/dt, (cy2-cy1)/dt
            px, py = cx2 + vx, cy2 + vy
        else:
            vx, vy = 0.0, 0.0
            px, py = cx2, cy2
        pred_centers[oid] = (px, py)
        last_centers[oid] = (cx2, cy2)
        last_bboxes[oid]  = traj[-1][1]
        last_vels[oid]    = (vx, vy)
    return pred_centers, last_centers, last_bboxes, last_vels

def assign_yolo_with_motion_and_order(
    obj_ids, det_boxes, img_diag,
    pred_centers, last_centers, last_bboxes,
    axis="y",
    dist_w=0.4,
    iou_w=0.1,
    order_penalty=0.6,
    # ↓ 新增：方向约束
    last_vels=None,          # {oid:(vx,vy)}
    vel_min=0.1,             # 速度幅值阈（像素/帧），小于此视为没方向
    dir_penalty=0.75,        # 方向相反时的代价附加（可调 0.2~0.6）
    hard_dir_gate=False,     # True 则方向相反直接禁配（更激进）
    # ↓ 可选的门控 / 胜出幅度
    gate_dist=0.28,          # 到预测中心的归一化距离上限（>门限禁配）
    win_margin=0.12,         # 胜出幅度不足则回退保持原配
    min_sep=3,               # 主轴上与上一帧中心的像素间距过小 → 不可靠（回退原配）
    # ↓ 对向交叉本地两解比较（保留你之前有的 resolver）
    cross_bonus=0.15
):
    if not obj_ids:
        return {}

    # 归一化检测框
    det_boxes = [_as_xyxy4(b) for b in det_boxes if b is not None]
    det_boxes = [b for b in det_boxes if (b[2] > b[0] and b[3] > b[1])]
    if len(det_boxes) == 0:
        return {oid: (last_bboxes.get(oid, (0,0,0,0)) or (0,0,0,0)) for oid in obj_ids}

    det_centers = [_bbox_center(b) for b in det_boxes]
    def axv(c): return c[1] if axis=="y" else (c[0] if axis=="x" else 0.0)

    # 旧序
    old_order = sorted([(oid, axv(last_centers.get(oid,(0,0)))) for oid in obj_ids], key=lambda x:x[1])
    old_rank  = {oid:i for i,(oid,_) in enumerate(old_order)}

    R, K = len(obj_ids), len(det_boxes)
    use_K = min(R, K); det_idx = list(range(K))[:use_K]

    # 代价矩阵
    C = np.zeros((R, use_K), np.float32)
    for r, oid in enumerate(obj_ids):
        pc = pred_centers.get(oid, last_centers.get(oid, None))
        lb = last_bboxes.get(oid, None)
        v  = last_vels.get(oid, (0.0,0.0)) if (last_vels is not None) else (0.0,0.0)
        v_axis = v[1] if axis=="y" else v[0]
        s_pred = np.sign(v_axis) if abs(v_axis) >= vel_min else 0.0
        for c, j in enumerate(det_idx):
            dc = det_centers[j]
            # 距离项
            if (pc is None) or img_diag <= 0:
                d = 1.0
            else:
                d = float(np.hypot(dc[0]-pc[0], dc[1]-pc[1]))/img_diag
            # IoU 项
            iou_prev = _bbox_iou(lb, det_boxes[j]) if lb is not None else 0.0
            cost = dist_w*d + iou_w*(1.0 - iou_prev)

            # === 速度方向项 ===
            if s_pred != 0.0:
                s_obs = np.sign(axv(dc) - axv(last_centers.get(oid,(0,0))))
                if s_obs != 0.0 and (s_obs * s_pred) < 0:
                    if hard_dir_gate:
                        cost = 1e6  # 方向相反 → 禁配
                    else:
                        cost += dir_penalty  # 方向相反 → 加罚

            C[r, c] = cost

    # 距离门控
    if (gate_dist is not None) and (img_diag > 0):
        for r, oid in enumerate(obj_ids):
            pc = pred_centers.get(oid, last_centers.get(oid, None))
            if pc is None: continue
            for c, j in enumerate(det_idx):
                dc = det_centers[j]
                d = float(np.hypot(dc[0]-pc[0], dc[1]-pc[1]))/img_diag
                if d > gate_dist:
                    C[r, c] = 1e6

    # 初解
    ri, cj = linear_sum_assignment(C)
    mapping = {obj_ids[r]: det_idx[c] for r,c in zip(ri, cj)}
    row_index = {oid: r for r, oid in enumerate(obj_ids)}
    col_index = {j: c for c, j in enumerate(det_idx)}

    # 顺序反转惩罚 → 重解
    penalized=False
    if axis in ("x","y") and len(mapping)>=2:
        for i in range(len(obj_ids)):
            for k in range(i+1, len(obj_ids)):
                oi, ok = obj_ids[i], obj_ids[k]
                if oi not in mapping or ok not in mapping: continue
                ji, jk = mapping[oi], mapping[ok]
                vi = axv(det_centers[ji]); vk = axv(det_centers[jk])
                ri_old, rk_old = old_rank.get(oi,0), old_rank.get(ok,0)
                if (ri_old < rk_old and vi > vk) or (ri_old > rk_old and vi < vk):
                    C[row_index[oi], col_index[ji]] += order_penalty
                    C[row_index[ok], col_index[jk]] += order_penalty
                    penalized=True
    if penalized:
        ri, cj = linear_sum_assignment(C)
        mapping = {obj_ids[r]: det_idx[c] for r,c in zip(ri, cj)}

    # 胜出幅度/粘连回退：逐 id 检查
    for oid in obj_ids:
        if oid not in mapping: continue
        r = row_index[oid]; j = mapping[oid]; c = col_index[j]
        row_costs = C[r,:]
        best = float(row_costs[c])
        second = float(sorted(row_costs)[1]) if row_costs.size>1 else best+999
        # 主轴位移与上一帧中心间距太小 → 不可靠
        dv = abs(axv(det_centers[j]) - axv(last_centers.get(oid,(0,0))))
        if (second - best) < win_margin or dv < min_sep:
            if last_bboxes.get(oid) is not None:
                # 回退到与上一帧 IoU 最大的框（更稳的“保持原配”）
                ious = [(idx, _bbox_iou(last_bboxes[oid], det_boxes[idx])) for idx in det_idx]
                j_keep = max(ious, key=lambda x:x[1])[0]
                mapping[oid] = j_keep

    # 对向交叉本地两解比较（保留，带 cross_bonus）
    if axis in ("x","y") and len(mapping)>=2:
        for i in range(len(obj_ids)):
            for k in range(i+1, len(obj_ids)):
                oi, ok = obj_ids[i], obj_ids[k]
                if oi not in mapping or ok not in mapping: continue
                ji, jk = mapping[oi], mapping[ok]
                if ji not in col_index or jk not in col_index: continue
                # 方向是否对向
                vyi = last_vels.get(oi,(0.0,0.0))[1] if axis=="y" else last_vels.get(oi,(0.0,0.0))[0]
                vyk = last_vels.get(ok,(0.0,0.0))[1] if axis=="y" else last_vels.get(ok,(0.0,0.0))[0]
                if abs(vyi)<vel_min or abs(vyk)<vel_min or vyi*vyk>=0:
                    continue
                # 顺序是否翻转
                yi_old, yk_old = axv(last_centers.get(oi,(0,0))), axv(last_centers.get(ok,(0,0)))
                yi_new, yk_new = axv(det_centers[ji]), axv(det_centers[jk])
                old_sign = np.sign(yi_old-yk_old); new_sign = np.sign(yi_new-yk_new)
                if old_sign==0 or new_sign==0 or (old_sign==new_sign):
                    continue
                # 两解比较
                r_i, r_k = row_index[oi], row_index[ok]
                c_ji, c_jk = col_index[ji], col_index[jk]
                cost_keep = C[r_i,c_ji] + C[r_k,c_jk]
                cost_swap = C[r_i,c_jk] + C[r_k,c_ji] - cross_bonus
                if cost_swap < cost_keep:
                    mapping[oi], mapping[ok] = jk, ji

    # 输出
    out = {}
    for oid in obj_ids:
        j = mapping.get(oid, None)
        out[oid] = det_boxes[j] if j is not None else (0,0,0,0)
    return out

# def assign_yolo_with_motion_and_order(
#     obj_ids, det_boxes, img_diag,
#     pred_centers, last_centers, last_bboxes,
#     axis="y",
#     dist_w=1.0,
#     iou_w=0.2,
#     order_penalty=2.0,
#     # 新增：对向交叉相关
#     last_vels=None,                  # {oid:(vx,vy)}
#     v_min=0.5,                       # 判定“有效速度”的阈（像素/帧，按你数据调）
#     cross_bonus=0.05                 # 鼓励对向交叉合理解的小幅奖励（越大越偏向交换解）
# ):
#     if not obj_ids:
#         return {}
#
#     # 规范化 det -> (x1,y1,x2,y2)
#     det_boxes = [_as_xyxy4(b) for b in det_boxes if b is not None]
#     det_boxes = [b for b in det_boxes if (b[2] > b[0] and b[3] > b[1])]
#     if len(det_boxes) == 0:
#         return {oid: (last_bboxes.get(oid, (0,0,0,0)) or (0,0,0,0)) for oid in obj_ids}
#
#     det_centers = [_bbox_center(b) for b in det_boxes]
#     def axv(c): return c[1] if axis=="y" else (c[0] if axis=="x" else 0.0)
#
#     # 旧序（按主轴）
#     old_order = sorted([(oid, axv(last_centers.get(oid,(0,0)))) for oid in obj_ids], key=lambda x:x[1])
#     old_rank = {oid:i for i,(oid,_) in enumerate(old_order)}
#
#     R, K = len(obj_ids), len(det_boxes)
#     use_K = min(R, K); det_idx = list(range(K))[:use_K]
#
#     # 代价矩阵
#     C = np.zeros((R, use_K), np.float32)
#     for r, oid in enumerate(obj_ids):
#         pc = pred_centers.get(oid, last_centers.get(oid, None))
#         lb = last_bboxes.get(oid, None)
#         for c, j in enumerate(det_idx):
#             dc = det_centers[j]
#             if (pc is None) or img_diag <= 0:
#                 d = 1.0
#             else:
#                 d = float(np.hypot(dc[0]-pc[0], dc[1]-pc[1]))/img_diag
#             iou_prev = _bbox_iou(lb, det_boxes[j]) if lb is not None else 0.0
#             C[r, c] = dist_w*d + iou_w*(1.0 - iou_prev)
#
#     # 初匹配
#     ri, cj = linear_sum_assignment(C)
#     mapping = {obj_ids[r]: det_idx[c] for r,c in zip(ri, cj)}
#
#     # 先做一次“顺序反转惩罚”的重解（跟你原来的逻辑一致）
#     penalized = False
#     if axis in ("x","y") and len(mapping) >= 2:
#         for i in range(len(obj_ids)):
#             for k in range(i+1, len(obj_ids)):
#                 oi, ok = obj_ids[i], obj_ids[k]
#                 if oi not in mapping or ok not in mapping: continue
#                 ji, jk = mapping[oi], mapping[ok]
#                 vi = axv(det_centers[ji]); vk = axv(det_centers[jk])
#                 ri_old, rk_old = old_rank.get(oi,0), old_rank.get(ok,0)
#                 if (ri_old < rk_old and vi > vk) or (ri_old > rk_old and vi < vk):
#                     C[obj_ids.index(oi), det_idx.index(ji)] += order_penalty
#                     C[obj_ids.index(ok), det_idx.index(jk)] += order_penalty
#                     penalized = True
#     if penalized:
#         ri, cj = linear_sum_assignment(C)
#         mapping = {obj_ids[r]: det_idx[c] for r,c in zip(ri, cj)}
#
#     # === 对向交叉 resolver（局部两解对比）===
#     # 条件：两条轨迹在主轴速度方向相反，且 t-1→t0 主轴顺序翻转
#     if last_vels is None: last_vels = {}
#     if axis in ("x","y") and len(mapping) >= 2:
#         row_index = {oid: r for r, oid in enumerate(obj_ids)}
#         col_index = {j: c for c, j in enumerate(det_idx)}
#         for i in range(len(obj_ids)):
#             for k in range(i+1, len(obj_ids)):
#                 oi, ok = obj_ids[i], obj_ids[k]
#                 if oi not in mapping or ok not in mapping: continue
#                 ji, jk = mapping[oi], mapping[ok]
#                 if ji not in col_index or jk not in col_index: continue
#
#                 # 速度在主轴的分量
#                 vyi = last_vels.get(oi, (0.0,0.0))[1] if axis=="y" else last_vels.get(oi,(0.0,0.0))[0]
#                 vyk = last_vels.get(ok, (0.0,0.0))[1] if axis=="y" else last_vels.get(ok,(0.0,0.0))[0]
#
#                 # 有效对向？
#                 if (abs(vyi) < v_min) and (abs(vyk) < v_min):
#                     continue
#                 if vyi * vyk >= 0:
#                     continue  # 不是对向
#
#                 # 主轴顺序从 t-1 到 t0 是否翻转？
#                 yi_old, yk_old = axv(last_centers.get(oi,(0,0))), axv(last_centers.get(ok,(0,0)))
#                 yi_new, yk_new = axv(det_centers[ji]), axv(det_centers[jk])
#                 old_sign = np.sign(yi_old - yk_old)
#                 new_sign = np.sign(yi_new - yk_new)
#                 if old_sign == 0 or new_sign == 0 or (old_sign == new_sign):
#                     continue  # 没有明确的翻转
#
#                 # 比较两种局部方案的代价
#                 r_i, r_k = row_index[oi], row_index[ok]
#                 c_ji, c_jk = col_index[ji], col_index[jk]
#                 # 当前方案
#                 cost_keep = C[r_i, c_ji] + C[r_k, c_jk]
#                 # 交换两人检测框的代价
#                 cost_swap = C[r_i, c_jk] + C[r_k, c_ji]
#
#                 # 给“更符合对向交叉直觉”的方案一点 bonus（偏向交换）
#                 if cost_swap + (-cross_bonus) < cost_keep:
#                     # 应用交换
#                     mapping[oi], mapping[ok] = jk, ji
#
#     # 输出
#     out = {}
#     for oid in obj_ids:
#         j = mapping.get(oid, None)
#         out[oid] = det_boxes[j] if j is not None else (0,0,0,0)
#     return out

# def assign_yolo_with_motion_and_order(
#     obj_ids, det_boxes, img_diag,
#     pred_centers, last_centers, last_bboxes,
#     axis="y",            # 你的鱼大体上下运动就用 "y"
#     dist_w=1.0,          # 主要靠“到预测中心的距离”
#     iou_w=0.2,           # 与上一帧 bbox 的 IoU（次要）
#     order_penalty=2.0    # 若导致“相对顺序反转”，给大惩罚
# ):
#     if not obj_ids:
#         return {}
#     # 观测中心
#     # 统一成 (x1,y1,x2,y2)
#     det_boxes = [_as_xyxy4(b) for b in det_boxes if b is not None]
#     det_boxes = [b for b in det_boxes if (b[2] > b[0] and b[3] > b[1])]  # 过滤零面积
#     det_centers = [_bbox_center(b) for b in det_boxes]
#     # 旧序（按主轴坐标）
#     def axv(c): return c[1] if axis=="y" else (c[0] if axis=="x" else 0.0)
#     old_order = sorted([(oid, axv(last_centers.get(oid, (0,0)))) for oid in obj_ids], key=lambda x:x[1])
#     old_rank = {oid:i for i,(oid,_) in enumerate(old_order)}
#
#     R = len(obj_ids); K = len(det_boxes)
#     if K == 0:
#         return {oid:(0,0,0,0) for oid in obj_ids}
#     use_K = min(R, K)
#     det_idx = list(range(K))[:use_K]
#
#     C = np.zeros((R, use_K), np.float32)
#     for r, oid in enumerate(obj_ids):
#         pc = pred_centers.get(oid, last_centers.get(oid, None))
#         lb = last_bboxes.get(oid, None)
#         for c, j in enumerate(det_idx):
#             dc = det_centers[j]
#             # 距离项（到预测中心）
#             if (pc is None) or img_diag<=0:
#                 d = 1.0
#             else:
#                 d = float(np.hypot(dc[0]-pc[0], dc[1]-pc[1]))/img_diag
#             # IoU（与上一帧 bbox）
#             iou_prev = _bbox_iou(lb, det_boxes[j]) if lb is not None else 0.0
#             C[r, c] = dist_w*d + iou_w*(1.0 - iou_prev)
#
#     # 初次匹配
#     ri, cj = linear_sum_assignment(C)
#     mapping = {obj_ids[r]: det_idx[c] for r,c in zip(ri, cj)}
#
#     # 反交换约束：如匹配导致主轴顺序反转，增加相应代价后重解
#     penalized = False
#     if axis in ("x","y") and len(mapping) >= 2:
#         for i in range(len(obj_ids)):
#             for k in range(i+1, len(obj_ids)):
#                 oi, ok = obj_ids[i], obj_ids[k]
#                 if oi not in mapping or ok not in mapping:
#                     continue
#                 ji, jk = mapping[oi], mapping[ok]
#                 vi = axv(det_centers[ji]); vk = axv(det_centers[jk])
#                 ri_old, rk_old = old_rank.get(oi,0), old_rank.get(ok,0)
#                 # 如果原来 ri_old<rk_old（oi 在上），现在却 vi>vk（oi 到下面）=> 顺序翻转
#                 if (ri_old < rk_old and vi > vk) or (ri_old > rk_old and vi < vk):
#                     C[obj_ids.index(oi), det_idx.index(ji)] += order_penalty
#                     C[obj_ids.index(ok), det_idx.index(jk)] += order_penalty
#                     penalized = True
#     if penalized:
#         ri, cj = linear_sum_assignment(C)
#         mapping = {obj_ids[r]: det_idx[c] for r,c in zip(ri, cj)}
#
#     # 输出 YOLO->each id 的 box（长度对齐，不足的给 (0,0,0,0)）
#     out = {}
#     for oid in obj_ids:
#         j = mapping.get(oid, None)
#         out[oid] = det_boxes[j] if j is not None else (0,0,0,0)
#     return out

def yolo_detect_boxes_bgr(img_bgr, yolo_model, imgsz=960, conf=0.25, iou=0.6, roi=None):
    """返回 [(x1,y1,x2,y2), ...]，可选 roi=(X1,Y1,X2,Y2) 只在局部跑。"""
    import cv2
    if roi is not None:
        X1,Y1,X2,Y2 = roi
        crop = img_bgr[Y1:Y2, X1:X2]
        res = yolo_model.predict(source=crop, imgsz=imgsz, conf=conf, iou=iou, verbose=False)[0]
        boxes = []
        for b in res.boxes:
            x1,y1,x2,y2 = b.xyxy[0].tolist()
            boxes.append((int(x1)+X1, int(y1)+Y1, int(x2)+X2, int(y2)+Y2))
        return boxes
    else:
        res = yolo_model.predict(source=img_bgr, imgsz=imgsz, conf=conf, iou=iou, verbose=False)[0]
        boxes = []
        for b in res.boxes:
            x1,y1,x2,y2 = map(int, b.xyxy[0].tolist())
            boxes.append((x1,y1,x2,y2))
        return boxes

class RingBuffer:
    """保存最近 W 帧的中间结果，支持回滚覆盖"""
    def __init__(self, W, obj_ids):
        self.W = int(W)
        self.buf = deque(maxlen=W)  # 每项: dict(frame_idx, raw_masks, use_masks, bboxes)
        self.obj_ids = obj_ids

    def push(self, frame_idx, raw_masks, use_masks, bboxes):
        self.buf.append({
            "frame_idx": frame_idx,
            "raw_masks": raw_masks,   # {id: mask_bool}
            "use_masks": use_masks,   # {id: mask_bool}
            "bboxes":    bboxes,      # {id: (x1,y1,x2,y2)}
        })

    def to_lists(self):
        frames = [x["frame_idx"] for x in self.buf]
        return frames

    def pick_anchor(self, drop_first_idx=None):
        """简单策略：优先选择掉链子前一帧；否则选面积总和最大的帧"""
        if not self.buf: return None
        # 1) 掉链子前一帧
        if drop_first_idx is not None:
            for k in reversed(range(len(self.buf))):
                if self.buf[k]["frame_idx"] < drop_first_idx:
                    return self.buf[k]["frame_idx"]
        # 2) 面积总和最大
        best_f, best_score = None, -1
        for rec in self.buf:
            score = 0
            for oid in self.obj_ids:
                m = rec["use_masks"].get(oid)
                if m is not None: score += int(m.sum())
            if score > best_score:
                best_score, best_f = score, rec["frame_idx"]
        return best_f

    def overwrite_range(self, start_idx, end_idx, new_records_by_frame):
        """用 new_records_by_frame[frame_idx] 覆盖缓冲区内 [start_idx, end_idx] 的记录"""
        idx2pos = {rec["frame_idx"]: i for i, rec in enumerate(self.buf)}
        for f in range(start_idx, end_idx+1):
            if f in idx2pos and f in new_records_by_frame:
                i = idx2pos[f]
                self.buf[i]["use_masks"] = new_records_by_frame[f]["use_masks"]
                self.buf[i]["bboxes"]    = new_records_by_frame[f]["bboxes"]

def yolo_detect_boxes_bgr(
    img_bgr: np.ndarray, model: YOLO, imgsz=960, conf=0.25, iou=0.6, roi=None
):
    """
    返回 list[ (x1,y1,x2,y2, conf) ]，坐标是整帧坐标。可选 roi=(x1,y1,x2,y2) 只在局部检测。
    """
    if roi is not None:
        x1,y1,x2,y2 = roi
        crop = img_bgr[y1:y2, x1:x2]
        res = model.predict(source=crop, imgsz=imgsz, conf=conf, iou=iou, verbose=False)[0]
        boxes = []
        for b in res.boxes:
            bx1,by1,bx2,by2 = map(int, b.xyxy[0].tolist())
            cf = float(b.conf[0].item())
            boxes.append( (bx1+x1, by1+y1, bx2+x1, by2+y1, cf) )
    else:
        res = model.predict(source=img_bgr, imgsz=imgsz, conf=conf, iou=iou, verbose=False)[0]
        boxes = []
        for b in res.boxes:
            bx1,by1,bx2,by2 = map(int, b.xyxy[0].tolist())
            cf = float(b.conf[0].item())
            boxes.append( (bx1,by1,bx2,by2,cf) )
    # 置信度降序
    boxes.sort(key=lambda t: -t[4])
    return boxes

def bbox_center(b):
    x1,y1,x2,y2 = b
    return ((x1+x2)/2.0, (y1+y2)/2.0)

def assign_yolo_to_ids(obj_ids, prior_bboxes_dict, det_boxes, img_diag):
    """
    用“中心距离 + 尺度差”做代价，匈牙利把 YOLO 检测分配给各 ID。
    prior_bboxes_dict: {id: (x1,y1,x2,y2)}（来自 anchor 帧缓冲或上一帧）
    det_boxes: list[(x1,y1,x2,y2,conf)]
    返回: dict[id] -> bbox（若没有检测匹配，则回退 prior bbox）
    """
    rows = obj_ids
    cols = list(range(len(det_boxes)))
    if len(cols)==0:
        # 全部回退
        return {oid: prior_bboxes_dict.get(oid, (0,0,0,0)) for oid in obj_ids}

    C = np.full((len(rows), len(cols)), 1e6, dtype=np.float32)
    for i, oid in enumerate(rows):
        pb = prior_bboxes_dict.get(oid, None)
        if pb is None or pb==(0,0,0,0):  # 没先验也能分，但代价稍大
            pcx,pcy, pw, ph = 0,0, 0,0
        else:
            pcx,pcy = bbox_center(pb)
            pw = (pb[2]-pb[0]); ph=(pb[3]-pb[1])
        for j, db in enumerate(det_boxes):
            x1,y1,x2,y2,_ = db
            dcx,dcy = bbox_center((x1,y1,x2,y2))
            dw = (x2-x1); dh = (y2-y1)
            # 归一化中心距离 + 尺度差（防止重叠交换）
            dcen = np.hypot(dcx-pcx, dcy-pcy) / max(1.0, img_diag)
            dsz  = abs(dw-pw)/(max(1.0,pw+dw)) + abs(dh-ph)/(max(1.0,ph+dh))
            C[i,j] = 0.75*dcen + 0.25*dsz

    ri, cj = linear_sum_assignment(C)
    mapping = {}
    used_det = set()
    for r,c in zip(ri, cj):
        mapping[rows[r]] = det_boxes[c][:4]  # 取 bbox
        used_det.add(c)

    # 没分到的 ID 用 prior 回退
    out = {}
    for oid in obj_ids:
        if oid in mapping:
            out[oid] = mapping[oid]
        else:
            out[oid] = prior_bboxes_dict.get(oid, (0,0,0,0))
    return out

# def build_init_prompts_for_restart(
#     restart_idx, obj_count, loaded_frames,
#     kp_dict=None,             # {frame_idx: {idx: [(x,y),...]}}
#     yolo_model=None, YOLO_IMGSZ=960, YOLO_CONF=0.25, YOLO_IOU=0.6,
#     prior_boxes=None          # 可选，用来给 YOLO 分配先验
# ):
#     """
#     返回 init_prompts: {new_id: {"points":..., "labels":...} 或 {"box":(x1,y1,x2,y2)} }
#     本段的 new_id 就按 0..obj_count-1 顺序给。
#     """
#     H, W = loaded_frames[restart_idx].shape[:2]
#     img = loaded_frames[restart_idx]
#     prompts = {}
#     # 1) keypoints
#     if kp_dict is None: kp_dict = {}
#     kps = kp_dict.get(restart_idx, {})
#
#     def usable_pts(pts, min_cnt=3, spread=6.0):
#         if not pts or len(pts) < min_cnt: return None
#         arr = np.array(pts, dtype=np.float32).reshape(-1,2)
#         arr[:,0] = np.clip(arr[:,0], 0, W-1); arr[:,1] = np.clip(arr[:,1], 0, H-1)
#         if max(arr[:,0].ptp(), arr[:,1].ptp()) < spread: return None
#         return arr
#
#     # 2) YOLO
#     yolo_boxes = []
#     if yolo_model is not None:
#         dets = yolo_detect_boxes_bgr(img, yolo_model, imgsz=YOLO_IMGSZ, conf=YOLO_CONF, iou=YOLO_IOU)
#         yolo_boxes = dets  # [(x1,y1,x2,y2,conf)]
#
#     # 分配（这里简单：new_id 对应一个目标；若 keypoints 可用则 points，否则 yolo 框；都没有则 0 框）
#     for new_id in range(obj_count):
#         pts = usable_pts(kps.get(new_id, None))
#         if pts is not None:
#             prompts[new_id] = {"points": pts.astype(np.float32),
#                                "labels": np.ones((pts.shape[0],), np.int32)}
#         else:
#             if len(yolo_boxes) > new_id:
#                 x1,y1,x2,y2,_ = yolo_boxes[new_id]
#                 prompts[new_id] = {"box": (int(x1),int(y1),int(x2),int(y2))}
#             else:
#                 prompts[new_id] = {"box": (0,0,0,0)}
#     return prompts

def build_init_prompts_for_restart(
    restart_idx, obj_count, loaded_frames,
    kp_dict=None,
    yolo_model=None, YOLO_IMGSZ=960, YOLO_CONF=0.25, YOLO_IOU=0.6,
    prev_results=None,                 # ← 新增：上一段 results（用来估计运动）
    obj_ids=None,                      # ← 新增：当前段的 id 列表（通常 [0..obj_count-1]）
    axis="y",                          # 主轴方向
):
    """
    返回 dict[new_id] = {"box":(x1,y1,x2,y2)} 或 {"points":..., "labels":...}
    优先使用 keypoints；否则用 YOLO，并用“运动先验+顺序约束”把 YOLO 结果分给各 id。
    """
    H, W = loaded_frames[0].shape[:2]
    img_diag = float(np.hypot(H, W))
    if obj_ids is None:
        obj_ids = list(range(obj_count))

    # 1) 如果你有 keypoints，可以在此优先用（略）
    # 如果 keypoints 质量堪忧，我们走 YOLO 逻辑

    # 2) YOLO 在重启帧做一次检测
    img_anchor = loaded_frames[restart_idx].copy()
    yolo_boxes = yolo_detect_boxes_bgr(img_anchor, yolo_model, imgsz=YOLO_IMGSZ, conf=YOLO_CONF, iou=YOLO_IOU)

    # 若检测数量与目标数不符，按需要裁剪/补零
    if len(yolo_boxes) < len(obj_ids):
        yolo_boxes = yolo_boxes + [(0,0,0,0)]*(len(obj_ids)-len(yolo_boxes))
    else:
        yolo_boxes = yolo_boxes[:len(obj_ids)]

    # 3) 估计运动先验（从上一段 prev_results 里抽 last K 帧）
    if prev_results is not None:
        pred_centers, last_centers, last_bboxes, last_vels = estimate_motion_priors_from_results(
            prev_results, obj_ids=obj_ids, restart_idx=restart_idx, K=5
        )
    else:
        pred_centers = {oid: None for oid in obj_ids}
        last_centers = {oid: None for oid in obj_ids}
        last_bboxes  = {oid: None for oid in obj_ids}

    # 4) 带运动与顺序约束的分配
    anchor_bboxes = assign_yolo_with_motion_and_order(
        obj_ids=obj_ids,
        det_boxes=yolo_boxes,
        img_diag=float(np.hypot(H, W)),
        pred_centers=pred_centers,
        last_centers=last_centers,
        last_bboxes=last_bboxes,
        axis="y",
        last_vels=last_vels,
    )
    # anchor_bboxes = assign_yolo_with_motion_and_order(
    #     obj_ids=obj_ids,
    #     det_boxes=yolo_boxes,
    #     img_diag=img_diag,
    #     pred_centers=pred_centers,
    #     last_centers=last_centers,
    #     last_bboxes=last_bboxes,
    #     axis=axis,                 # 你的鱼主要上下运动就用 "y"
    #     dist_w=1.0,
    #     iou_w=0.2,
    #     order_penalty=2.0
    # )

    # 5) 输出 prompts
    out = {}
    for oid in obj_ids:
        out[oid] = {"box": anchor_bboxes.get(oid, (0,0,0,0))}
    return out


# === 更稳的面积骤降检测器（EMA + 预热 + 持续 + 冷却） ===
def make_drop_detector(
    obj_ids,                # 本段 new_id 列表（如 [0,1,2]）
    init_prompts,           # {new_id: {"box":(...)} 或 {"points":..., "labels":...}}
    area_ratio=0.6,         # 触发：cur_area < area_ratio * baseline
    window=6,               # 基线采用最近 window 帧均值
    warmup=4,               # 至少看到 warmup 帧后才允许触发
    min_persist=2,          # 连续 min_persist 帧满足才触发
    cooldown=12,            # 触发后冷却帧数
    min_area_frac_of_init=0.2,  # 同时要求小于初始面积的 20%
    min_abs_area=50,            # 或者小于一个绝对阈值
    debug=False
):
    import numpy as np

    # 估计每个 id 的“初始面积”（用起始 bbox 的面积；有 points 的话用外接框）
    def _init_area_of(oid):
        prm = init_prompts.get(oid, {})
        if "box" in prm:
            x1,y1,x2,y2 = prm["box"]
            return max(0, x2-x1) * max(0, y2-y1)
        elif "points" in prm:
            pts = prm["points"]
            if pts is None or len(pts) == 0: return 0
            xs = pts[:,0]; ys = pts[:,1]
            x1,x2 = xs.min(), xs.max(); y1,y2 = ys.min(), ys.max()
            return max(0, x2-x1) * max(0, y2-y1)
        return 0

    init_area = {oid: float(_init_area_of(oid)) for oid in obj_ids}

    # 历史与状态
    hist = {oid: [] for oid in obj_ids}      # 每 id 的面积序列
    seen = {oid: 0  for oid in obj_ids}
    persist = {oid: 0 for oid in obj_ids}
    last_drop_frame = -10**9

    def _area(mask):
        if mask is None: return 0
        # 注意：某些小噪声会导致面积一直不为 0，这里可以按需加个极小滤除：
        return int(mask.sum())

    def detector(frame_idx, prev_masks_unused, id2mask_raw):
        nonlocal last_drop_frame
        # 冷却期：只更新历史，不触发
        if (frame_idx - last_drop_frame) < cooldown:
            for oid in obj_ids:
                a = _area(id2mask_raw.get(oid, None))   # 缺失→当作0
                h = hist[oid]; h.append(a);
                if len(h) > window: h.pop(0)
                seen[oid] += 1
                persist[oid] = 0
            return False

        triggered = False
        reasons = []

        for oid in obj_ids:
            a = _area(id2mask_raw.get(oid, None))   # 缺失→0
            h = hist[oid]; h.append(a)
            if len(h) > window: h.pop(0)
            seen[oid] += 1

            # 预热不足 → 不触发
            if seen[oid] < warmup:
                persist[oid] = 0
                continue

            baseline = float(np.mean(h[:-1])) if len(h) > 1 else float(a)
            if baseline <= 0:
                persist[oid] = 0
                continue

            cond_ratio = (a < area_ratio * baseline)
            cond_small = (a < min_abs_area) or (a < min_area_frac_of_init * max(1.0, init_area.get(oid, 0.0)))

            if cond_ratio and cond_small:
                persist[oid] += 1
            else:
                persist[oid] = 0

            if debug:
                print(f"[drop_det] f={frame_idx} id={oid} area={a} base={baseline:.1f} "
                      f"ratio_ok={cond_ratio} small_ok={cond_small} persist={persist[oid]}")

            if persist[oid] >= min_persist:
                triggered = True
                reasons.append(oid)

        if triggered:
            last_drop_frame = frame_idx
            if debug:
                print(f"[drop_det] ⚠️ trigger at frame {frame_idx}, ids={reasons}")
        return triggered

    return detector


def run_segment(
    frames_or_path, model_cfg, model_path,
    start_idx, end_idx_exclusive,
    init_prompts,
    obj_ids_segment,
    detect_drop,
    loaded_frames,
    save_to_video=False, video_writer=None,
):
    # 1) 切片出本段子序列
    frames_slice = loaded_frames[start_idx:end_idx_exclusive]
    if len(frames_slice) == 0:
        return {}, None, None

    # 2) 将子序列落盘为 JPEG 文件夹（Samurai 只接受 mp4 或 jpg 目录）
    tmp_dir = os.path.join("/tmp", f"samurai_seg_{start_idx}_{end_idx_exclusive}_{uuid.uuid4().hex[:8]}")
    os.makedirs(tmp_dir, exist_ok=True)
    for i, im in enumerate(frames_slice):
        # 注意：im 已是 BGR，cv2.imwrite 直接写
        cv2.imwrite(os.path.join(tmp_dir, f"{i:06d}.jpg"), im)

    # 3) 新建 predictor/state，用 tmp_dir 初始化；提示加在 frame_idx=0
    predictor = build_sam2_video_predictor(model_cfg, model_path, device="cuda:0")
    inner = getattr(predictor, "model", predictor)
    for k, v in [
        ("multimask_output_in_sam", False),
        ("multimask_output_for_tracking", False),
        ("use_multimask_token_for_obj_ptr", False),
        ("multimask_min_pt_num", 0),
        ("multimask_max_pt_num", 1),
        ("pred_obj_scores", False),
        ("pred_obj_scores_mlp", False),
    ]:
        if hasattr(inner, k): setattr(inner, k, v)

    results = {}
    prev_masks = {nid: None for nid in init_prompts.keys()}
    last_good_idx = None
    drop_fidx = None

    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            # 关键：用“子序列目录”初始化
            state = predictor.init_state(tmp_dir, offload_video_to_cpu=True)

            # 提示加在子序列第 0 帧
            for new_id, prompt in init_prompts.items():
                if "points" in prompt:
                    predictor.add_new_points_or_box(
                        state, points=prompt["points"], labels=prompt["labels"],
                        frame_idx=0, obj_id=new_id
                    )
                else:
                    predictor.add_new_points_or_box(
                        state, box=prompt["box"],
                        frame_idx=0, obj_id=new_id
                    )

            COLORS = [
                (255,0,0),(0,255,0),(0,0,255),
                (255,255,0),(255,0,255),(0,255,255),
                (128,0,255),(255,128,0),(0,255,128)
            ]

            for local_fidx, oids_f, masks_f in predictor.propagate_in_video(state):
                fidx = start_idx + local_fidx
                if fidx >= end_idx_exclusive:
                    break

                id2mask_raw = {}

                if masks_f is not None and len(masks_f) > 0:
                    for nid, m in zip(oids_f, masks_f):
                        id2mask_raw[int(nid)] = (m[0].detach().cpu().numpy() > 0.0)

                # 面积骤降检测（传全局帧号）
                if detect_drop(fidx, prev_masks, id2mask_raw):
                    print(f"[segment] ⚠ drop at global frame {fidx}")
                    drop_fidx = fidx
                    break

                masks_use = id2mask_raw
                bboxes = {}
                for nid, mb in masks_use.items():
                    if mb is not None and mb.any():
                        ys, xs = np.nonzero(mb)
                        x1, y1 = int(xs.min()), int(ys.min())
                        x2, y2 = int(xs.max()), int(ys.max())
                        bboxes[nid] = (x1, y1, x2, y2)
                    else:
                        bboxes[nid] = (0,0,0,0)

                results[fidx] = {"masks": masks_use, "bboxes": bboxes}
                last_good_idx = fidx

                if save_to_video and (video_writer is not None):
                    img = frames_slice[local_fidx].copy()
                    for nid, mb in masks_use.items():
                        if mb is None or not mb.any(): continue
                        x1,y1,x2,y2 = bboxes[nid]
                        c = COLORS[nid % len(COLORS)]
                        overlay = img.copy(); overlay[mb] = c
                        img = cv2.addWeighted(img,1.0,overlay,0.2,0)
                        cv2.rectangle(img,(x1,y1),(x2,y2),c,2)
                        cv2.putText(img, f"ID{nid}", (x1, max(0,y1-6)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
                    video_writer.write(img)

                for nid in prev_masks.keys():
                    prev_masks[nid] = masks_use.get(nid, None)

    finally:
        # 释放与清理
        try:
            del predictor, state
        except Exception:
            pass
        torch.cuda.empty_cache()
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return results, drop_fidx, last_good_idx



def load_all_frames(video_path):
    """
    读取视频或帧目录，返回：
        loaded_frames: list[np.ndarray (BGR)]
        frame_rate: float
        (H, W): tuple
    """
    import cv2, os, os.path as osp
    frames = []
    frame_rate = 30
    if osp.isdir(video_path):
        files = sorted([
            osp.join(video_path, f)
            for f in os.listdir(video_path)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ])
        for p in files:
            im = cv2.imread(p)
            if im is not None:
                frames.append(im)
    else:
        cap = cv2.VideoCapture(video_path)
        frame_rate = cap.get(cv2.CAP_PROP_FPS) or 30
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        cap.release()

    if not frames:
        raise ValueError(f"No frames found in {video_path}")

    H, W = frames[0].shape[:2]
    return frames, frame_rate, (H, W)


def main(args):
    model_cfg = determine_model_cfg(args.model_path)

    # 读数据
    frames_or_path = prepare_frames_or_path(args.video_path)
    prompts_txt = load_txt(args.txt_path)  # {idx: ((x1,y1,x2,y2), 0)}
    obj_count = len(prompts_txt)
    obj_ids_segment = list(range(obj_count))  # 仅用于可视化颜色顺序

    # 帧列表（给可视化与 YOLO）
    loaded_frames, frame_rate, (H,W) = load_all_frames(args.video_path)

    # YOLO
    from ultralytics import YOLO
    yolo_model = YOLO(getattr(args, "yolo_weights", "runs/train/yolo_occlusion_v10x/weights/best.pt"))
    YOLO_IMGSZ = int(getattr(args, "yolo_imgsz", 960))
    YOLO_CONF  = float(getattr(args, "yolo_conf", 0.25))
    YOLO_IOU   = float(getattr(args, "yolo_iou", 0.6))

    # keypoints（可选）
    kp_dict = globals().get("kp_dict", {})

    # 段式调度
    N = len(loaded_frames)
    cur = 0
    segments_outputs = []  # list of (start,end_inclusive, results_dict)

    # 第一段的初始化：直接用 txt 的初始框作为 prompts
    init_prompts = {}
    for new_id in range(obj_count):
        (x1,y1,x2,y2) = prompts_txt[new_id][0]
        init_prompts[new_id] = {"box": (x1,y1,x2,y2)}

    while cur < N:
        # 每段都重新建一个 detector（不要复用上段的历史）
        detector = make_drop_detector(
            obj_ids=list(init_prompts.keys()),  # 本段的 new_id 集合，通常是 [0..K-1]
            init_prompts=init_prompts,  # 用于估计起始面积
            area_ratio=0.6,  # 触发条件：cur_area < 0.6 * baseline
            window=6, warmup=4, min_persist=2, cooldown=12,
            min_area_frac_of_init=0.2,  # 同时要求 < 初始面积的 20%
            min_abs_area=50,  # 也要小于一个绝对面积
            debug=False  # 调试时可设 True
        )

        # 本段先尝试跑到视频末尾，如果中途断带，会返回 drop_fidx
        results, drop_fidx, last_good = run_segment(
            frames_or_path, model_cfg, args.model_path,
            start_idx=cur, end_idx_exclusive=N,
            init_prompts=init_prompts,
            obj_ids_segment=obj_ids_segment,
            detect_drop=detector,
            loaded_frames=loaded_frames,
            save_to_video=False, video_writer=None
        )
        segments_outputs.append((cur, last_good, results))

        if drop_fidx is None or last_good is None or last_good >= N-1:
            print("run initial successful")
            break  # 正常跑完视频

        # 需要开新段：重启帧 = drop_fidx（或你想回退几帧也行）
        restart_idx = drop_fidx-5
        print(restart_idx)
        # 用 keypoints/YOLO 重新构造新段的初始化
        # init_prompts = build_init_prompts_for_restart(
        #     restart_idx, obj_count, loaded_frames,
        #     kp_dict=kp_dict,
        #     yolo_model=yolo_model, YOLO_IMGSZ=YOLO_IMGSZ, YOLO_CONF=YOLO_CONF, YOLO_IOU=YOLO_IOU
        # )

        # 拿到上一个段的 results（segments_outputs[-1][2]）
        prev_results = segments_outputs[-1][2] if len(segments_outputs) > 0 else None
        obj_ids = list(range(obj_count))

        init_prompts = build_init_prompts_for_restart(
            restart_idx, obj_count, loaded_frames,
            kp_dict=kp_dict,
            yolo_model=yolo_model, YOLO_IMGSZ=YOLO_IMGSZ, YOLO_CONF=YOLO_CONF, YOLO_IOU=YOLO_IOU,
            prev_results=prev_results,  # ← 新增
            obj_ids=obj_ids,  # ← 新增
            axis="y"  # 你的鱼自上而下运动，选 "y"
        )

        cur = restart_idx  # 从断带帧重新起段

    # 导出 CSV（段拼接）
    csv_path = args.video_output_path.rsplit(".",1)[0] + "_segments.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame_id","seg_id","new_id","x","y","w","h"])
        for seg_id, (s,e,res) in enumerate(segments_outputs):
            for fidx in sorted(res.keys()):
                bboxes = res[fidx]["bboxes"]
                for new_id,b in bboxes.items():
                    x1,y1,x2,y2 = b
                    w.writerow([fidx, seg_id, new_id, x1, y1, max(0,x2-x1), max(0,y2-y1)])

    # === 最终统一渲染可视化视频（叠加 mask + bbox） ===
    if bool(args.save_to_video):
        out_dir = os.path.dirname(args.video_output_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        vout = cv2.VideoWriter(args.video_output_path, fourcc, frame_rate, (W, H))

        COLORS = [
            (255, 0, 0), (0, 255, 0), (0, 0, 255),
            (255, 255, 0), (255, 0, 255), (0, 255, 255),
            (128, 0, 255), (255, 128, 0), (0, 255, 128)
        ]

        # 从后往前优先，保证若有重启段覆盖同一帧，则选择“最后的段”输出
        segs_rev = list(enumerate(segments_outputs))[::-1]  # [(seg_id, (s,e,res)), ...]

        for fidx in range(N):
            img = loaded_frames[fidx].copy()
            rec = None
            seg_id_use = None
            for seg_id, (s, e, res) in segs_rev:
                if fidx in res:
                    seg_id_use = seg_id
                    rec = res[fidx]  # {"masks": {new_id:mask_bool}, "bboxes":{new_id:(x1,y1,x2,y2)}}
                    break

            if rec is not None:
                masks = rec["masks"]
                bboxes = rec["bboxes"]
                for new_id, mb in masks.items():
                    if mb is None or not getattr(mb, "any", lambda: False)():
                        continue
                    # 叠加半透明 mask
                    overlay = img.copy()
                    overlay[mb] = COLORS[new_id % len(COLORS)]
                    img = cv2.addWeighted(img, 1.0, overlay, 0.2, 0)

                    # 画 bbox + 标注 (seg_id:new_id)
                    x1, y1, x2, y2 = bboxes.get(new_id, (0, 0, 0, 0))
                    cv2.rectangle(img, (x1, y1), (x2, y2), COLORS[new_id % len(COLORS)], 2)
                    cv2.putText(img, f"S{seg_id_use}:ID{new_id}", (x1, max(0, y1 - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS[new_id % len(COLORS)], 2)
            vout.write(img)
        vout.release()

    print("✅ segmented tracking done. CSV:", csv_path)



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_path", default="T14_12_25/minute_test/clip_002_400-750.mp4", help="Input video path or directory of frames.")
    parser.add_argument("--txt_path", default="T14_12_25/minute_test/bbx.txt", help="Path to ground truth text file.")
    parser.add_argument("--model_path", default="sam2/checkpoints/sam2.1_hiera_large.pt", help="Path to the model checkpoint.")
    parser.add_argument("--yolo_weights", default="yolo_finetune/runs/train/yolo_occlusion_v10x/weights/best.pt")
    parser.add_argument("--yolo_imgsz", type=int, default=960)
    parser.add_argument("--yolo_conf", type=float, default=0.25)
    parser.add_argument("--yolo_iou", type=float, default=0.6)
    parser.add_argument("--video_output_path", default="T14_12_25/minute_test/fish_smart2.mp4", help="Path to save the output video.")
    parser.add_argument("--save_to_video", default=True, help="Save results to a video.")
    args = parser.parse_args()
    main(args)
