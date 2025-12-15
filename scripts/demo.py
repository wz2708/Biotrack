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

# def main(args):
#     model_cfg = determine_model_cfg(args.model_path)
#     predictor = build_sam2_video_predictor(model_cfg, args.model_path, device="cuda:0")
#     frames_or_path = prepare_frames_or_path(args.video_path)
#     prompts = load_txt(args.txt_path)
#
#     frame_rate = 30
#     if args.save_to_video:
#         if osp.isdir(args.video_path):
#             frames = sorted([osp.join(args.video_path, f) for f in os.listdir(args.video_path) if f.endswith((".jpg", ".jpeg", ".JPG", ".JPEG"))])
#             loaded_frames = [cv2.imread(frame_path) for frame_path in frames]
#             height, width = loaded_frames[0].shape[:2]
#         else:
#             cap = cv2.VideoCapture(args.video_path)
#             frame_rate = cap.get(cv2.CAP_PROP_FPS)
#             loaded_frames = []
#             while True:
#                 ret, frame = cap.read()
#                 if not ret:
#                     break
#                 loaded_frames.append(frame)
#             cap.release()
#             height, width = loaded_frames[0].shape[:2]
#
#             if len(loaded_frames) == 0:
#                 raise ValueError("No frames were loaded from the video.")
#
#     fourcc = cv2.VideoWriter_fourcc(*'mp4v')
#     out = cv2.VideoWriter(args.video_output_path, fourcc, frame_rate, (width, height))
#
#     with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
#         state = predictor.init_state(frames_or_path, offload_video_to_cpu=True)
#         bbox, track_label = prompts[0]
#         _, _, masks = predictor.add_new_points_or_box(state, box=bbox, frame_idx=0, obj_id=0)
#
#         for frame_idx, object_ids, masks in predictor.propagate_in_video(state):
#             mask_to_vis = {}
#             bbox_to_vis = {}
#
#             for obj_id, mask in zip(object_ids, masks):
#                 mask = mask[0].cpu().numpy()
#                 mask = mask > 0.0
#                 non_zero_indices = np.argwhere(mask)
#                 if len(non_zero_indices) == 0:
#                     bbox = [0, 0, 0, 0]
#                 else:
#                     y_min, x_min = non_zero_indices.min(axis=0).tolist()
#                     y_max, x_max = non_zero_indices.max(axis=0).tolist()
#                     bbox = [x_min, y_min, x_max - x_min, y_max - y_min]
#                 bbox_to_vis[obj_id] = bbox
#                 mask_to_vis[obj_id] = mask
#
#             if args.save_to_video:
#                 img = loaded_frames[frame_idx]
#                 for obj_id, mask in mask_to_vis.items():
#                     mask_img = np.zeros((height, width, 3), np.uint8)
#                     mask_img[mask] = color[(obj_id + 1) % len(color)]
#                     img = cv2.addWeighted(img, 1, mask_img, 0.2, 0)
#
#                 for obj_id, bbox in bbox_to_vis.items():
#                     cv2.rectangle(img, (bbox[0], bbox[1]), (bbox[0] + bbox[2], bbox[1] + bbox[3]), color[obj_id % len(color)], 2)
#
#                 out.write(img)
#
#         if args.save_to_video:
#             out.release()
#
#     del predictor, state
#     gc.collect()
#     torch.clear_autocast_cache()
#     torch.cuda.empty_cache()
def main(args):
    # 1) 构建预测器 & 读取初始化框（支持多行，多目标）
    model_cfg = determine_model_cfg(args.model_path)
    predictor = build_sam2_video_predictor(model_cfg, args.model_path, device="cuda:0")
    frames_or_path = prepare_frames_or_path(args.video_path)
    prompts = load_txt(args.txt_path)  # {0: ((x1,y1,x2,y2), 0), 1: ..., ...}
    init_keys = sorted(prompts.keys())
    init_boxes = [prompts[k][0] for k in init_keys]  # 只取 (x1,y1,x2,y2)

    # 2) 读取视频帧（为了把每个目标的结果叠加）
    frame_rate = 30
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
                if not ret:
                    break
                loaded_frames.append(frame)
            cap.release()
            if len(loaded_frames) == 0:
                raise ValueError("No frames were loaded from the video.")
            height, width = loaded_frames[0].shape[:2]

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(args.video_output_path, fourcc, frame_rate, (width, height))

    # 颜色盘（多目标可视化）
    COLORS = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255),
        (255, 255, 0), (255, 0, 255), (0, 255, 255),
        (128, 0, 255), (255, 128, 0), (0, 255, 128)
    ]

    # 3) 为每个目标“单独跑一遍”（各自独立的 state，仅 obj_id=0），避免库里多目标分支的 bug
    per_obj_masks = []   # List[List[np.ndarray(bool)]]  每个目标一组逐帧mask
    per_obj_bboxes = []  # List[List[tuple]]             每个目标一组逐帧bbox: (x1,y1,x2,y2)

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for obj_idx, box in enumerate(init_boxes):
            # 单目标独立 state
            state = predictor.init_state(frames_or_path, offload_video_to_cpu=True)

            # 该 state 内只有一个 obj_id=0
            predictor.add_new_points_or_box(state, box=box, frame_idx=0, obj_id=0)

            # 逐帧推理，收集该目标的所有帧的 mask/bbox
            obj_masks, obj_bboxes = [], []
            for frame_idx, object_ids, masks in predictor.propagate_in_video(state):
                # 单目标：只取 masks[0]
                m = (masks[0][0].detach().cpu().numpy() > 0.0)
                obj_masks.append(m)

                # 从mask反算bbox
                non_zero = np.argwhere(m)
                if non_zero.size == 0:
                    obj_bboxes.append((0, 0, 0, 0))
                else:
                    y_min, x_min = non_zero.min(axis=0).tolist()
                    y_max, x_max = non_zero.max(axis=0).tolist()
                    obj_bboxes.append((x_min, y_min, x_max, y_max))

            per_obj_masks.append(obj_masks)
            per_obj_bboxes.append(obj_bboxes)

            # 清理这个目标的 state，释放显存
            del state
            torch.cuda.empty_cache()

    # ====== 写每帧 bbox 到 CSV ======
    csv_path = args.video_output_path.rsplit(".", 1)[0] + "_bboxes.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame_id", "obj_id", "x", "y", "w", "h"])
        T = max(len(b) for b in per_obj_bboxes)
        for t in range(T):
            for obj_id, seq in enumerate(per_obj_bboxes):
                if t < len(seq):
                    x1, y1, x2, y2 = seq[t]
                    x, y, w, h = x1, y1, max(0, x2 - x1), max(0, y2 - y1)
                else:
                    x = y = w = h = 0
                writer.writerow([t, obj_id, x, y, w, h])
    print("Saved per-frame bboxes to:", csv_path)

    # 4) 可视化合成（把每个目标的结果叠加到同一张帧上）
    if args.save_to_video:
        num_frames = len(loaded_frames)
        for t in range(num_frames):
            img = loaded_frames[t].copy()

            for obj_idx in range(len(init_boxes)):
                # 该目标可能在末尾少帧，需判空
                if t >= len(per_obj_masks[obj_idx]):
                    continue
                m = per_obj_masks[obj_idx][t]
                (x1, y1, x2, y2) = per_obj_bboxes[obj_idx][t]
                color = COLORS[obj_idx % len(COLORS)]

                if m.any():
                    # 叠半透明掩码
                    overlay = img.copy()
                    overlay[m] = color
                    img = cv2.addWeighted(img, 1.0, overlay, 0.2, 0)

                    # 画 bbox
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                    # 可选：标注 id
                    cv2.putText(img, f"id={obj_idx}", (x1, max(0, y1 - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            out.write(img)

        out.release()

    # 5) 资源清理
    del predictor
    gc.collect()
    torch.clear_autocast_cache()
    torch.cuda.empty_cache()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_path", default='calms_data/mouse031.mp4', help="Input video path or directory of frames.")
    parser.add_argument("--txt_path", default='calms_data/031_bbx.txt', help="Path to ground truth text file.")
    parser.add_argument("--model_path", default="sam2/checkpoints/sam2.1_hiera_large.pt", help="Path to the model checkpoint.")
    parser.add_argument("--video_output_path", default="calms_output/031_larger.mp4", help="Path to save the output video.")
    parser.add_argument("--save_to_video", default=True, help="Save results to a video.")
    args = parser.parse_args()
    main(args)
