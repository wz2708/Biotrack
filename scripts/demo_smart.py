import argparse
import os
import os.path as osp
import numpy as np
import cv2
import torch
import gc
import sys
import csv
sys.path.append("./sam2")
from sam2.build_sam import build_sam2_video_predictor, build_sam2
from scipy.optimize import linear_sum_assignment
from sam2.sam2_image_predictor import SAM2ImagePredictor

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

_HAS_SCIPY = True

def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    if inter == 0: 
        return 0.0
    union = np.logical_or(a, b).sum()
    return float(inter) / float(union + 1e-6)

def bbox_from_mask(m: np.ndarray):
    ys, xs = np.nonzero(m)
    if ys.size == 0: return (0,0,0,0)
    return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))

def centroid_from_mask(m: np.ndarray):
    ys, xs = np.nonzero(m)
    if ys.size == 0: return None
    return (float(xs.mean()), float(ys.mean()))

def overlap_ratio(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    sa = int(a.sum()); sb = int(b.sum())
    if sa == 0 or sb == 0: return 0.0
    return inter / float(min(sa, sb)+1e-6)

def shape_feats(m: np.ndarray):
    # Hu 矩 + 长宽比 + 凸包紧致度（area/convex_area），不依赖颜色
    if m.sum() == 0:
        return np.zeros(10, dtype=np.float32)
    m8 = (m.astype(np.uint8) * 255)
    cnts,_ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return np.zeros(10, dtype=np.float32)
    c = max(cnts, key=cv2.contourArea)
    M = cv2.moments(c)
    hu = cv2.HuMoments(M).flatten()  # 7
    x,y,w,h = cv2.boundingRect(c)
    aspect = (w+1e-6)/(h+1e-6)       # 1
    area = float(cv2.contourArea(c))
    hull = cv2.convexHull(c)
    hull_area = float(cv2.contourArea(hull)) + 1e-6
    solidity = area / hull_area       # 1
    peri = cv2.arcLength(c, True) + 1e-6
    compact = 4*np.pi*area/(peri*peri) # 圆度 0..1  # 1
    feats = np.concatenate([hu, np.array([aspect, solidity, compact], dtype=np.float32)])
    # log-scale Hu 更稳
    feats[:7] = np.sign(feats[:7]) * np.log1p(np.abs(feats[:7]))
    return feats.astype(np.float32)   # 10 维

def shape_dist(fa: np.ndarray, fb: np.ndarray):
    # 归一化余弦距离（0好 1差）
    if fa is None or fb is None: return 1.0
    a = fa.astype(np.float32); b = fb.astype(np.float32)
    denom = (np.linalg.norm(a)*np.linalg.norm(b) + 1e-6)
    sim = float(np.dot(a,b)/denom)
    return float(1.0 - sim)

def fragmentation_count(m: np.ndarray) -> int:
    lab = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)[0]
    return max(0, lab-1)

def join_fragments(m: np.ndarray, mode: str = "convex_hull"):
    """把同一ID的碎片连起来；mode: 'convex_hull'|'bbox_union'|'morph_close'"""
    if m.sum() == 0:
        return m
    if mode == "bbox_union":
        x1,y1,x2,y2 = bbox_from_mask(m)
        out = np.zeros_like(m, dtype=np.uint8); out[y1:y2+1, x1:x2+1] = 1
        return (out>0)
    m8 = (m.astype(np.uint8)*255)
    cnts,_ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts: return m
    if mode == "convex_hull":
        pts = np.vstack([c.reshape(-1,2) for c in cnts])
        hull = cv2.convexHull(pts)
        out = np.zeros_like(m8); cv2.fillConvexPoly(out, hull, 255)
        return (out>0)
    elif mode == "morph_close":
        k = max(3, int(round(0.01*max(m.shape))))  # 1% 影像大小的核
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))
        out = cv2.morphologyEx(m8, cv2.MORPH_CLOSE, kernel)
        return (out>0)
    return m

def bbox2mask_repair_single_frame(
    frame_bgr: np.ndarray,
    prev_bboxs: dict,          # {obj_id: (x1,y1,x2,y2)} 上一帧稳定后的 bbox
    img_pred: SAM2ImagePredictor,
    multimask_output: bool=False
):
    """
    用 SAM2/Samurai 的 bbox→mask 正向推理在【当前帧】产出掩码。
    仅在异常帧触发时调用；否则不要调用以节省时间。
    返回: {obj_id: mask_bool(H,W)}
    """
    # 1) 设置当前帧图像到 ImagePredictor（RGB）
    # 推荐（最稳）
    img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    # 或者：翻转后立刻拷贝，保证正步长
    # img_rgb = frame_bgr[:, :, ::-1].copy()

    # 保险起见再确保连续（可选）
    img_rgb = np.ascontiguousarray(img_rgb)  # dtype 应该是 uint8

    img_pred.set_image(img_rgb)  # 会在内部缓存当前帧的 image embedding 以供多框推理  :contentReference[oaicite:2]{index=2}

    # 2) 组织批量 boxes，保持 obj_id 顺序
    id_list, box_list = [], []
    for oid, b in prev_bboxs.items():
        if b is None: continue
        x1,y1,x2,y2 = map(float, b)
        # 最小宽高防御（避免零面积框）
        if (x2 - x1) < 2 or (y2 - y1) < 2: continue
        id_list.append(oid)
        box_list.append([x1, y1, x2, y2])
    if len(box_list) == 0:
        return {}

    boxes_np = np.asarray(box_list, dtype=np.float32)  # 形状 [B,4]
    # 3) 调用预测（只要 boxes 即可；同一帧的多框批量是被支持的）
    # predict(...) 会把 boxes 转成 Bx2x2 的“框点”并与点提示合并，decoder 批量输出   :contentReference[oaicite:3]{index=3}
    masks_np, ious_np, _ = img_pred.predict(
        point_coords=None,
        point_labels=None,
        box=boxes_np,
        mask_input=None,
        multimask_output=multimask_output,   # 我们修复时一般取 False，避免多解
        return_logits=False,
        normalize_coords=True,
    )
    # 返回维度：当 B>1 且 multimask_output=False => [B, 1, H, W]  :contentReference[oaicite:4]{index=4}
    if masks_np.ndim == 3:
        # 兼容 B==1 的退化情形 => [1,H,W] -> [1,1,H,W]
        masks_np = masks_np[None, ...]
    if masks_np.shape[1] > 1:
        # 极端情况下如果你想要多候选，选 IoU 最大的那一个
        best = np.argmax(ious_np, axis=1)
        take = []
        for bi in range(masks_np.shape[0]):
            take.append(masks_np[bi, best[bi]])
        masks_np = np.stack(take)[:, None]  # [B,1,H,W]

    # 4) 组回 {obj_id: bool mask}
    id2mask_new = {}
    for idx, oid in enumerate(id_list):
        id2mask_new[oid] = masks_np[idx, 0].astype(bool)

    return id2mask_new



def main(args):
    # 1) 构建预测器 & 读取多目标初始化框
    model_cfg = determine_model_cfg(args.model_path)
    predictor = build_sam2_video_predictor(model_cfg, args.model_path, device="cuda:0")
    # sam2_model = build_sam2(model_cfg, args.model_path, device="cuda:0")
    inner = getattr(predictor, "model", predictor)  # 取出同一个模型
    img_pred = SAM2ImagePredictor(inner, mask_threshold=0.0)  # inner = predictor.model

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
            frame_rate = cap.get(cv2.CAP_PROP_FPS) 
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

    # 触发阈值（可按视频微调）
    TRIG_IOU_ABS = 0.20  # 与上一帧 IoU < 0.20
    TRIG_OVERLAP = 0.90  # 任意两目标 overlap(min-area比) > 0.30
    TRIG_CEN_JUMP = 0.50  # 质心跳变 / 上帧bbox对角线 > 0.5
    TRIG_FRAG_CNT = 2  # 碎片数 >=2 视为异常

    def need_repair(curr_masks, prev_masks, prev_bboxs):
        # a) IoU 绝对值过小
        for oid in obj_ids:
            cm = curr_masks.get(oid, None)
            pm = prev_masks.get(oid, None)
            if cm is None:
                continue
            if pm is not None:
                iou = mask_iou(pm, cm)
                if iou < TRIG_IOU_ABS:
                    print("iou")
                    return True
            # b) 质心跳变
            if pm is not None and prev_bboxs[oid] is not None:
                cen_c = centroid_from_mask(cm);
                cen_p = centroid_from_mask(pm)
                if cen_c and cen_p:
                    x1, y1, x2, y2 = prev_bboxs[oid]
                    diag = max(1.0, float(np.hypot(x2 - x1, y2 - y1)))
                    jump = float(np.hypot(cen_c[0] - cen_p[0], cen_c[1] - cen_p[1]) / diag)
                    if jump > TRIG_CEN_JUMP:
                        return True
            # c) 碎片过多
            if cm is not None and fragmentation_count(cm) >= TRIG_FRAG_CNT:
                return True
        # d) 两两重叠大
        cms = [curr_masks[o] for o in obj_ids if curr_masks.get(o) is not None]
        for i in range(len(cms)):
            for j in range(i + 1, len(cms)):
                if overlap_ratio(cms[i], cms[j]) > TRIG_OVERLAP:
                    return True
        return False

    # 3) —— 关键：触发式后处理（异常帧才介入）
    per_obj_bboxes = {k: [] for k in obj_ids}  # obj_id -> [ (x1,y1,x2,y2) per frame ]

    # 前一帧缓存
    prev_masks = {oid: None for oid in obj_ids}   # Dict[obj_id] -> np.bool_(H,W)
    prev_bboxs = {oid: None for oid in obj_ids}   # Dict[obj_id] -> (x1,y1,x2,y2)
    _last_img_idx = -1  # 简单的缓存标记


    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        # 3.1 初始化 state（一次）
        state = predictor.init_state(frames_or_path, offload_video_to_cpu=True)

        # 3.2 把所有目标的初始框写入同一个 state（obj_id 唯一）
        for obj_id in obj_ids:
            bbox = init_boxes[obj_id]
            predictor.add_new_points_or_box(state, box=bbox, frame_idx=0, obj_id=obj_id)

        # 3.3 同时传播：每帧拿到所有对象的 masks
        # 我们一边叠加可视化，一边写 CSV
        csv_path = args.video_output_path.rsplit(".", 1)[0] + "_bboxes.csv"
        csv_f = open(csv_path, "w", newline="")
        csv_writer = csv.writer(csv_f)
        csv_writer.writerow(["frame_id", "obj_id", "x", "y", "w", "h"])

        # ——— 主循环（替换你当前的 for 循环内容）———
        for frame_idx, object_ids_frame, masks in predictor.propagate_in_video(state):
            # 1) Samurai 原始输出 -> id2mask_raw
            id2mask_raw = {}
            if masks is not None and len(masks) > 0:
                for oid, m in zip(object_ids_frame, masks):
                    m_bool = (m[0].detach().cpu().numpy() > 0.0)  # 如需更稳可改 >0.5
                    id2mask_raw[int(oid)] = m_bool

            # 2) 缺省采用原始输出（绝大多数帧）
            id2mask_use = id2mask_raw

            # 3) 仅在异常帧触发：用“上一帧稳定 bbox”跑 box→mask 修复
            if frame_idx > 0 and need_repair(id2mask_raw, prev_masks, prev_bboxs):
                # 用上一帧（我们维护的稳定）bbox 在【当前帧】生成掩码
                repaired = bbox2mask_repair_single_frame(
                    frame_bgr=loaded_frames[frame_idx],
                    prev_bboxs=prev_bboxs,
                    img_pred=img_pred,
                    multimask_output=False
                )

                # 若修复产出齐全，则用修复结果；否则沿用原始结果
                if len(repaired) == len(obj_ids):
                    # —— 用匈牙利把“修复后的当前帧”与“上一帧稳定结果”对齐（按 IoU+质心距离）——
                    prev_list = [oid for oid in obj_ids if prev_masks.get(oid) is not None]
                    curr_list = [oid for oid in obj_ids if repaired.get(oid) is not None]
                    if len(prev_list) == len(curr_list) == len(obj_ids):
                        P = len(prev_list)
                        cost = np.zeros((P, P), dtype=np.float32)

                        def _centroid(m):
                            ys, xs = np.where(m)
                            if xs.size == 0: return None
                            return (float(xs.mean()), float(ys.mean()))

                        for i, poid in enumerate(prev_list):
                            pm = prev_masks[poid]
                            pb = prev_bboxs[poid]  # (x1,y1,x2,y2)
                            c_p = _centroid(pm)
                            diag = None
                            if pb is not None:
                                diag = max(1.0, float(np.hypot(pb[2] - pb[0], pb[3] - pb[1])))

                            for j, coid in enumerate(curr_list):
                                cm = repaired[coid]
                                # IoU
                                inter = np.logical_and(pm, cm).sum()
                                uni = np.logical_or(pm, cm).sum()
                                iou = float(inter) / float(uni + 1e-6)

                                # 质心距离（归一化到上帧 bbox 对角线）
                                c_c = _centroid(cm)
                                if c_p is not None and c_c is not None and diag is not None:
                                    cen_d = float(np.hypot(c_c[0] - c_p[0], c_c[1] - c_p[1]) / diag)
                                else:
                                    cen_d = 1.0

                                cost[i, j] = 0.75 * (1.0 - iou) + 0.25 * min(cen_d, 2.0)

                        try:
                            from scipy.optimize import linear_sum_assignment
                            ri, cj = linear_sum_assignment(cost)
                        except Exception:
                            # 兜底贪心
                            used_c = set();
                            ri = [];
                            cj = []
                            for i in range(P):
                                j_best = None;
                                v_best = 1e9
                                for j in range(P):
                                    if j in used_c: continue
                                    if cost[i, j] < v_best:
                                        v_best = cost[i, j];
                                        j_best = j
                                ri.append(i);
                                cj.append(j_best);
                                used_c.add(j_best)

                        # 上帧ID→本帧ID 映射
                        mapping = {prev_list[ri[k]]: curr_list[cj[k]] for k in range(len(ri))}

                        # 依据映射重组为“稳定 ID → 当前掩码”
                        id2mask_use = {}
                        for poid in obj_ids:
                            coid = mapping.get(poid, poid)
                            id2mask_use[poid] = repaired.get(coid, None)
                    else:
                        id2mask_use = repaired  # 没条件对齐就直接用修复结果

            # 4) 可视化和 CSV（基于 id2mask_use）
            if args.save_to_video:
                img = loaded_frames[frame_idx].copy()

            for oid in obj_ids:
                m_bool = id2mask_use.get(oid, None)
                if (m_bool is None) or (not m_bool.any()):
                    per_obj_bboxes[oid].append((0, 0, 0, 0))
                    if csv_writer: csv_writer.writerow([frame_idx, oid, 0, 0, 0, 0])
                    continue

                x1, y1, x2, y2 = mask_to_bbox(m_bool)
                per_obj_bboxes[oid].append((x1, y1, x2, y2))
                if csv_writer:
                    csv_writer.writerow([frame_idx, oid, x1, y1, max(0, x2 - x1), max(0, y2 - y1)])

                if args.save_to_video:
                    color = COLORS[oid % len(COLORS)]
                    overlay = img.copy()
                    overlay[m_bool] = color
                    img = cv2.addWeighted(img, 1.0, overlay, 0.2, 0)
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(img, f"id={oid}", (x1, max(0, y1 - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            if args.save_to_video:
                out.write(img)

            # 5) 维护“上一帧稳定结果”供下一帧使用
            prev_masks = {oid: (id2mask_use.get(oid, None)) for oid in obj_ids}
            prev_bboxs = {}
            for oid in obj_ids:
                mb = id2mask_use.get(oid, None)
                if mb is None or not mb.any():
                    prev_bboxs[oid] = None
                else:
                    x1, y1, x2, y2 = mask_to_bbox(mb)
                    prev_bboxs[oid] = (x1, y1, x2, y2)
            # ——— 主循环结束 ———

        if args.save_to_video:
            out.release()
        csv_f.close()

    # 4) 清理
    del predictor, state
    gc.collect()
    torch.clear_autocast_cache()
    torch.cuda.empty_cache()

    print("✅ Multi-object done. CSV:", csv_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_path", default="4_fish_data/segment_0000/segment_0000.mp4", help="Input video path or directory of frames.")
    parser.add_argument("--txt_path", default="4_fish_data/segment_0000/bbx.txt", help="Path to ground truth text file (bbx.txt format: x, y, w, h).")
    parser.add_argument("--model_path", default="sam2/checkpoints/sam2.1_hiera_tiny.pt", help="Path to the model checkpoint.")
    parser.add_argument("--video_output_path", default="4_fish_data/segment_0000/sam2_segment_0000.mp4", help="Path to save the output video.")
    parser.add_argument("--save_to_video", default=True, help="Save results to a video.")
    args = parser.parse_args()
    main(args)
