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
from sam2.build_sam import build_sam2_video_predictor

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
    frame_rate = 30
    loaded_frames = None
    if args.save_to_video:
        if osp.isdir(args.video_path):
            frames = sorted([osp.join(args.video_path, f) for f in os.listdir(args.video_path)
                             if f.lower().endswith((".jpg", ".jpeg"))])
            loaded_frames = [cv2.imread(p) for p in frames]
            height, width = loaded_frames[0].shape[:2]
        else:
            cap = cv2.VideoCapture(args.video_path)
            frame_rate = 30 # cap.get(cv2.CAP_PROP_FPS) or 30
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
        csv_writer = None
        if True:
            import csv as _csv
            csv_f = open(csv_path, "w", newline="")
            csv_writer = _csv.writer(csv_f)
            csv_writer.writerow(["frame_id", "obj_id", "x", "y", "w", "h"])

        for frame_idx, object_ids_frame, masks in predictor.propagate_in_video(state):
            # object_ids_frame: List[int] (这帧出现的 id)
            # masks: List[Tensor] (每个 id 对应的 [1, H, W] mask tensor)
            # 做一份 map，便于按 obj_id 取 mask
            id2mask = {}
            for oid, m in zip(object_ids_frame, masks):
                m_bool = (m[0].detach().cpu().numpy() > 0.0)
                id2mask[oid] = m_bool

            # 可视化：把所有 obj 的 mask 叠加到这一帧
            if args.save_to_video:
                img = loaded_frames[frame_idx].copy()

            # 逐目标生成 bbox + 可视化
            for obj_id in obj_ids:
                m_bool = id2mask.get(obj_id, None)
                if m_bool is None:
                    # 该帧缺失：写 0 框
                    per_obj_bboxes[obj_id].append((0, 0, 0, 0))
                    if csv_writer:
                        csv_writer.writerow([frame_idx, obj_id, 0, 0, 0, 0])
                    continue

                (x1, y1, x2, y2) = mask_to_bbox(m_bool)
                per_obj_bboxes[obj_id].append((x1, y1, x2, y2))
                if csv_writer:
                    x, y, w, h = x1, y1, max(0, x2 - x1), max(0, y2 - y1)
                    csv_writer.writerow([frame_idx, obj_id, x, y, w, h])

                if args.save_to_video:
                    color = COLORS[obj_id % len(COLORS)]
                    if m_bool.any():
                        overlay = img.copy()
                        overlay[m_bool] = color
                        img = cv2.addWeighted(img, 1.0, overlay, 0.2, 0)
                        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(img, f"id={obj_id}", (x1, max(0, y1 - 6)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            if args.save_to_video:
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
    parser.add_argument("--video_path", default="/home/wz2708/samurai/Video-Depth-Anything/outputs/clip_fish_1200-1500_vis.mp4", help="Input video path or directory of frames.")
    parser.add_argument("--txt_path", default="/home/wz2708/samurai/T14_12_25/minute_bug/bbx.txt", help="Path to ground truth text file.")
    parser.add_argument("--model_path", default="sam2/checkpoints/sam2.1_hiera_base_plus.pt", help="Path to the model checkpoint.")
    parser.add_argument("--video_output_path", default="8_fish/000-001/test111.mp4", help="Path to save the output video.")
    parser.add_argument("--save_to_video", default=True, help="Save results to a video.")
    args = parser.parse_args()
    main(args)
