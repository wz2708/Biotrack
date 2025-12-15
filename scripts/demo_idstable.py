import argparse
import os
import os.path as osp
import numpy as np
import math
from collections import deque
import cv2
import torch
import gc
import sys
import csv
sys.path.append("./sam2")
from sam2.build_sam import build_sam2_video_predictor
from scipy.optimize import linear_sum_assignment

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


def _connected_components_uint8(mask01: np.ndarray):
    return cv2.connectedComponentsWithStats((mask01 > 0).astype(np.uint8), connectivity=8)

def _bhattacharyya(p: np.ndarray, q: np.ndarray) -> float:
    p = p.ravel().astype(np.float32); q = q.ravel().astype(np.float32)
    ps = p.sum(); qs = q.sum()
    if ps <= 0 or qs <= 0: return 0.0
    p /= ps; q /= qs
    return float(np.sum(np.sqrt(p * q)))

def _hsv_hist(img_rgb: np.ndarray, mask: np.ndarray, bins=(32, 24)) -> np.ndarray:
    # 颜色很接近时，后面可以把该特征的权重调小，或替换为形状/轮廓特征
    if mask.dtype != np.uint8: mask = (mask > 0).astype(np.uint8)
    img_hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    h = cv2.calcHist([img_hsv], [0, 1], mask, bins, [0, 180, 0, 256])
    s = h.sum()
    return (h.astype(np.float32) / s) if s > 0 else h.astype(np.float32)

class IDStabilizer:
    def __init__(self, first_rgb: np.ndarray, template_mask: np.ndarray,
                 ids=None, bins=(32,24), alpha_iou=0.85, ema=0.9,
                 accept_iou=0.20, accept_clr=0.75, area_w=0.03,
                 centroid_w=0.25, accept_dist=0.20,
                 max_missing=15, keep_largest_component=True,
                 min_comp_area_frac=0.005):
        if ids is None:
            ids = sorted([int(i) for i in np.unique(template_mask) if i != 0])
        self.ids = ids
        self.bins = bins
        self.alpha = float(alpha_iou)
        self.ema   = float(ema)
        self.accept_iou = float(accept_iou)
        self.accept_clr = float(accept_clr)
        self.area_w = float(area_w)
        self.centroid_w = float(centroid_w)
        self.accept_dist = float(accept_dist)
        H, W = first_rgb.shape[:2]
        self._diag = float(np.hypot(H, W))
        self.last_masks = {i: (template_mask == i).astype(np.uint8) for i in self.ids}
        self.hists = {i: _hsv_hist(first_rgb, self.last_masks[i], bins=bins) for i in self.ids}
        self.last_centroids = {i: self._centroid(self.last_masks[i]) for i in self.ids}
        self.missing = {i: 0 for i in self.ids}
        self.max_missing = int(max_missing)
        self.keep_largest_component = bool(keep_largest_component)
        self.min_comp_area_frac = float(min_comp_area_frac)

    @staticmethod
    def _iou(a: np.ndarray, b: np.ndarray) -> float:
        a = (a > 0).astype(np.uint8); b = (b > 0).astype(np.uint8)
        inter = (a & b).sum(); uni = (a | b).sum()
        return float(inter) / max(1.0, float(uni))

    @staticmethod
    def _centroid(mask01: np.ndarray):
        ys, xs = np.nonzero(mask01)
        if xs.size == 0: return None
        return (float(xs.mean()), float(ys.mean()))

    def _postprocess_split_components(self, out_map: np.ndarray, img_w: int, img_h: int):
        area_total = img_w * img_h
        for tid in self.ids:
            m = (out_map == tid).astype(np.uint8)
            if m.sum() == 0:
                self.missing[tid] = min(self.missing[tid] + 1, self.max_missing + 1)
                continue
            num, labels, stats, cents = _connected_components_uint8(m)
            if num <= 2:
                self.missing[tid] = 0
                continue
            last_c = self.last_centroids.get(tid, None)
            best_idx, best_score = None, -1.0
            for comp in range(1, num):
                area = stats[comp, cv2.CC_STAT_AREA]
                if area < max(1, int(self.min_comp_area_frac * area_total)): continue
                cx, cy = cents[comp]
                score = float(area)
                if last_c is not None and self._diag > 0:
                    dist = float(np.hypot(cx - last_c[0], cy - last_c[1])) / self._diag
                    score = score * (1.0 - min(1.0, dist))
                if score > best_score:
                    best_score, best_idx = score, comp
            keep = (labels == best_idx).astype(np.uint8) if best_idx is not None else (labels == 1).astype(np.uint8)
            out_map[(keep == 0) & (out_map == tid)] = 0
            self.missing[tid] = 0
        return out_map

    def remap(self, curr_mask: np.ndarray, curr_rgb: np.ndarray) -> np.ndarray:
        curr_ids = [int(i) for i in np.unique(curr_mask) if i != 0]
        if not curr_ids:
            for tid in self.ids:
                self.missing[tid] = min(self.missing[tid] + 1, self.max_missing + 1)
            return curr_mask
        curr_bin = {cid: (curr_mask == cid).astype(np.uint8) for cid in curr_ids}
        curr_hist = {cid: _hsv_hist(curr_rgb, curr_bin[cid], bins=self.bins) for cid in curr_ids}
        curr_cent = {cid: self._centroid(curr_bin[cid]) for cid in curr_ids}
        rows, cols = self.ids, curr_ids
        cost = np.zeros((len(rows), len(cols)), dtype=np.float32)
        for r, tid in enumerate(rows):
            last_mask = self.last_masks[tid]; last_area = float(last_mask.sum(dtype=np.int64))
            last_c = self.last_centroids.get(tid, None)
            for c, cid in enumerate(cols):
                cm = curr_bin[cid]
                iou = self._iou(last_mask, cm)
                clr = _bhattacharyya(self.hists[tid], curr_hist[cid])
                # 面积变化惩罚
                ca = float(cm.sum(dtype=np.int64)); denom = max(1.0, last_area + ca)
                area_pen = abs(last_area - ca) / denom
                # 质心距离
                dist_norm = 1.0
                cur_c = curr_cent.get(cid, None)
                if (last_c is not None) and (cur_c is not None) and (self._diag > 0):
                    dist_norm = float(np.hypot(cur_c[0]-last_c[0], cur_c[1]-last_c[1])) / self._diag
                cost[r, c] = (
                    self.alpha * (1.0 - iou)
                    + (1.0 - self.alpha) * (1.0 - clr)
                    + self.centroid_w * dist_norm
                    + self.area_w * area_pen
                )
        r_idx, c_idx = linear_sum_assignment(cost)
        out = curr_mask.copy()
        observed = {tid: False for tid in self.ids}
        for r, c in zip(r_idx, c_idx):
            tid = rows[r]; cid = cols[c]
            cm = curr_bin[cid]
            iou = self._iou(self.last_masks[tid], cm)
            clr = _bhattacharyya(self.hists[tid], curr_hist[cid])
            cur_c = curr_cent.get(cid, None); last_c = self.last_centroids.get(tid, None)
            dist_norm = 1.0
            if (last_c is not None) and (cur_c is not None) and (self._diag > 0):
                dist_norm = float(np.hypot(cur_c[0]-last_c[0], cur_c[1]-last_c[1])) / self._diag
            accept = (iou >= self.accept_iou) or ((clr >= self.accept_clr) and (dist_norm <= self.accept_dist))
            if accept:
                out[curr_mask == cid] = tid
                self.last_masks[tid] = (out == tid).astype(np.uint8)
                self.hists[tid] = self.ema * self.hists[tid] + (1.0 - self.ema) * curr_hist[cid]
                self.last_centroids[tid] = self._centroid(self.last_masks[tid])
                self.missing[tid] = 0; observed[tid] = True
        for tid in self.ids:
            if not observed[tid]:
                self.missing[tid] = min(self.missing[tid] + 1, self.max_missing + 1)
        H, W = curr_rgb.shape[:2]
        out = self._postprocess_split_components(out, W, H)
        return out
# --- end: borrow ---

def main(args):
    # 1) 构建预测器 & 读取多目标初始化框
    model_cfg = determine_model_cfg(args.model_path)
    predictor = build_sam2_video_predictor(model_cfg, args.model_path, device="cuda:0")

    inner = getattr(predictor, "model", predictor)
    for k, v in [
        ("multimask_output_in_sam", False),
        ("multimask_output_for_tracking", False),
        ("use_multimask_token_for_obj_ptr", False),
        ("multimask_min_pt_num", 0),
        ("multimask_max_pt_num", 1),
        ("pred_obj_scores", False),  # 避免 obj_score 是向量
        ("pred_obj_scores_mlp", False),
    ]:
        if hasattr(inner, k): setattr(inner, k, v)

    frames_or_path = prepare_frames_or_path(args.video_path)
    # 你的 txt 格式: 每行 x,y,w,h；我们把“行号”当 obj_id
    prompts = load_txt(args.txt_path)  # {0: ((x1,y1,x2,y2), 0), 1: ((...), 0), ...}
    obj_ids = sorted(prompts.keys())
    init_boxes = {obj_id: prompts[obj_id][0] for obj_id in obj_ids}  # obj_id -> (x1,y1,x2,y2)

    # 2) 读取视频帧（为了可视化合成）
    loaded_frames = None
    if args.save_to_video:
        if osp.isdir(args.video_path):
            frames = sorted([osp.join(args.video_path, f) for f in os.listdir(args.video_path)
                             if f.lower().endswith((".jpg", ".jpeg"))])
            loaded_frames = [cv2.imread(p) for p in frames]
            height, width = loaded_frames[0].shape[:2]
        else:
            cap = cv2.VideoCapture(args.video_path)
            frame_rate = cap.get(cv2.CAP_PROP_FPS) or 30
            loaded_frames = []
            while True:
                ret, frame = cap.read()
                if not ret: break
                loaded_frames.append(frame)
            cap.release()
            if len(loaded_frames) == 0:
                raise ValueError("No frames were loaded from the video.")
            height, width = loaded_frames[0].shape[:2]

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(args.video_output_path, fourcc, frame_rate, (width, height))

    COLORS = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255),
        (255, 255, 0), (255, 0, 255), (0, 255, 255),
        (128, 0, 255), (255, 128, 0), (0, 255, 128)
    ]

    # 3) —— 关键改动：单 state，多 obj_id，同时传播 ——
    per_obj_bboxes = {}  # obj_id -> [ (x1,y1,x2,y2) per frame ]
    for k in obj_ids:
        per_obj_bboxes[k] = []

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        # 3.1 初始化 state（一次）
        state = predictor.init_state(frames_or_path, offload_video_to_cpu=True)

        # 3.2 把所有目标的初始框写入同一个 state（obj_id 唯一）
        for obj_id in obj_ids:
            bbox = init_boxes[obj_id]
            # 如果你想用点提示，把 box= 换成 points= & labels=
            predictor.add_new_points_or_box(state, box=bbox, frame_idx=0, obj_id=obj_id)

        # 3.3 同时传播：每帧拿到所有对象的 masks
        # 我们一边叠加可视化，一边写 CSV
        csv_path = args.video_output_path.rsplit(".", 1)[0] + "_bboxes.csv"
        csv_f = open(csv_path, "w", newline="")
        csv_writer = csv.writer(csv_f)
        csv_writer.writerow(["frame_id", "obj_id", "x", "y", "w", "h"])

        # === 在进入循环前先放一行，全局一次即可 ===
        idstab = None  # 稳定器实例，首帧初始化
        SHIFT_ALL_IDS = (0 in obj_ids)
        # 3.3 同时传播：每帧拿到所有对象的 masks（稳态化 + 可视化 + CSV）
        for frame_idx, object_ids_frame, masks in predictor.propagate_in_video(state):
            # 1) 建立 id -> mask(bool) 映射，并记录参考形状
            id2mask = {}
            ref_shape = None
            if masks is not None and len(masks) > 0:
                for oid, m in zip(object_ids_frame, masks):
                    m_np = (m[0].detach().cpu().numpy() > 0.0)
                    id2mask[int(oid)] = m_np
                    if ref_shape is None:
                        ref_shape = m_np.shape

            # 2) 合成整图 out_map（H×W 的实例ID图：0=背景，1..K=实例）
            if ref_shape is not None:
                out_map = np.zeros(ref_shape, dtype=np.uint8)
                # 注意：若出现同像素多实例重叠，这里简单的“先到先占”策略即可；
                # 真正的冲突处理交给 ID 稳定器的重映射与后续互斥逻辑。
                for oid, m_bool in id2mask.items():
                    lab = int(oid) + 1 if SHIFT_ALL_IDS else int(oid)  # 背景仍然是0；实例标签从1开始
                    out_map[(m_bool) & (out_map == 0)] = lab
            else:
                # 本帧没有任何 mask（比如模型漏检、极端遮挡）
                if idstab is not None:
                    # 用稳定器里任一历史 mask 的形状构造全零图，保持流水线不中断
                    any_last = next(iter(idstab.last_masks.values()))
                    out_map = np.zeros_like(any_last, dtype=np.uint8)
                else:
                    # 首帧即无 mask，无法初始化稳定器
                    raise ValueError(
                        f"[frame={frame_idx}] No masks to initialize; cannot build out_map or IDStabilizer."
                    )

            # 3) 取当前帧的图像（可视化和稳定器需要）
            if args.save_to_video:
                img = loaded_frames[frame_idx].copy()
                rgb_for_stabilizer = img  # 直接用BGR也可以，稳定器内部用HSV直方图时不敏感
            else:
                img = None
                rgb_for_stabilizer = loaded_frames[frame_idx]  # 仍取一份传给稳定器（不用可视化也要有）

            # 4) 首帧初始化稳定器
            if idstab is None:
                # 用第一帧的 out_map 作为模板
                idstab = IDStabilizer(
                    first_rgb=rgb_for_stabilizer,
                    template_mask=out_map,
                    alpha_iou=0.85,  # IoU 权重
                    centroid_w=0.25,  # 质心约束权重（同色场景可适当提高）
                    area_w=0.03,  # 面积平滑权重
                    accept_iou=0.20,  # 接受匹配的 IoU 下限
                    accept_clr=0.65,  # 颜色相似度下限（同色电鱼可调低该重要性）
                    accept_dist=0.25,  # 质心归一化距离上限
                    max_missing=15,  # 允许连续丢失帧数
                    min_comp_area_frac=0.005  # 连通域最小面积比例
                )

            # 5) 稳定重映射（核心一步）：把临时ID图 out_map → 稳定ID图 stable_map
            stable_map = idstab.remap(out_map, rgb_for_stabilizer)

            # 6) 逐目标生成 bbox + 写 CSV + 可视化
            for obj_id in obj_ids:
                lab = int(obj_id) + 1 if SHIFT_ALL_IDS else int(obj_id)
                m_bool = (stable_map == lab)
                if not m_bool.any():
                    per_obj_bboxes[obj_id].append((0, 0, 0, 0))
                    if csv_writer:
                        csv_writer.writerow([frame_idx, obj_id, 0, 0, 0, 0])
                    continue

                (x1, y1, x2, y2) = mask_to_bbox(m_bool)
                per_obj_bboxes[obj_id].append((x1, y1, x2, y2))
                if csv_writer:
                    w = max(0, x2 - x1);
                    h = max(0, y2 - y1)
                    csv_writer.writerow([frame_idx, obj_id, x1, y1, w, h])

                if args.save_to_video and img is not None:
                    color = COLORS[obj_id % len(COLORS)]
                    overlay = img.copy()
                    overlay[m_bool] = color
                    img = cv2.addWeighted(img, 1.0, overlay, 0.25, 0)
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(img, f"id={obj_id}", (x1, max(0, y1 - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # 7) 写出视频帧
            if args.save_to_video and img is not None:
                out.write(img)

        if args.save_to_video:
            out.release()
        if csv_writer:
            csv_f.close()

    # 4) 清理
    del predictor, state
    gc.collect()
    torch.clear_autocast_cache()
    torch.cuda.empty_cache()

    print("✅ Multi-object done. CSV:", csv_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_path", default="T14_12_25/minute_bug/clip_fish_1200-1500.mp4", help="Input video path or directory of frames.")
    parser.add_argument("--txt_path", default="T14_12_25/minute_bug/bbx.txt", help="Path to ground truth text file.")
    parser.add_argument("--model_path", default="sam2/checkpoints/sam2.1_hiera_large.pt", help="Path to the model checkpoint.")
    parser.add_argument("--video_output_path", default="T14_12_25/minute_bug/fish_smart_idstable.mp4", help="Path to save the output video.")
    parser.add_argument("--save_to_video", default=True, help="Save results to a video.")
    args = parser.parse_args()
    main(args)
