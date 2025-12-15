"""
Pure SAM2 tracking without YOLO assistance.
Simple and straightforward tracking for baseline comparison.
Uses segment-based processing to reduce memory usage.
"""

import argparse
import os
import os.path as osp
import sys
import csv
import numpy as np
import cv2
import torch
import gc
import shutil
import uuid

sys.path.append(osp.join(osp.dirname(__file__), "..", "sam2"))
from sam2.build_sam import build_sam2_video_predictor

sys.path.insert(0, osp.dirname(__file__))
from common_utils import (
    load_initial_boxes,
    determine_model_config,
    prepare_frames_or_path,
    load_all_frames,
    mask_to_bbox,
    mask_area,
    create_segment_frames_dir
)


def run_segment(
    loaded_frames: list,
    model_cfg: str,
    model_path: str,
    start_idx: int,
    end_idx_exclusive: int,
    init_prompts: dict,
    segment_size: int = 500,
    save_to_video: bool = False,
    video_writer = None
):
    """
    Run a segment of pure SAM2 tracking.
    Uses segment-based processing: only loads frames for this segment.
    """
    if start_idx >= end_idx_exclusive:
        return {}, None
    
    segment_end = min(start_idx + segment_size, end_idx_exclusive)
    
    tmp_dir = osp.join("/tmp", f"samurai_seg_{start_idx}_{segment_end}_{uuid.uuid4().hex[:8]}")
    os.makedirs(tmp_dir, exist_ok=True)
    
    try:
        create_segment_frames_dir(loaded_frames, start_idx, segment_end, tmp_dir, use_symlink=False)
        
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
            if hasattr(inner, k):
                setattr(inner, k, v)
        
        results = {}
        last_good_idx = None
        
        COLORS = [
            (255, 0, 0), (0, 255, 0), (0, 0, 255),
            (255, 255, 0), (255, 0, 255), (0, 255, 255),
            (128, 0, 255), (255, 128, 0), (0, 255, 128)
        ]
        
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            state = predictor.init_state(tmp_dir, offload_video_to_cpu=True)
            
            for obj_id, prompt in init_prompts.items():
                if "points" in prompt:
                    predictor.add_new_points_or_box(
                        state, points=prompt["points"], labels=prompt["labels"],
                        frame_idx=0, obj_id=obj_id
                    )
                else:
                    predictor.add_new_points_or_box(
                        state, box=prompt["box"],
                        frame_idx=0, obj_id=obj_id
                    )
            
            for local_fidx, object_ids, masks in predictor.propagate_in_video(state):
                global_fidx = start_idx + local_fidx
                if global_fidx >= segment_end:
                    break
                
                id2mask = {}
                if masks is not None and len(masks) > 0:
                    for oid, m in zip(object_ids, masks):
                        id2mask[int(oid)] = (m[0].detach().cpu().numpy() > 0.0)
                
                masks_use = {}
                bboxes = {}
                for obj_id in init_prompts.keys():
                    mask = id2mask.get(obj_id)
                    masks_use[obj_id] = mask
                    bboxes[obj_id] = mask_to_bbox(mask)
                
                results[global_fidx] = {"masks": masks_use, "bboxes": bboxes}
                last_good_idx = global_fidx
                
                if save_to_video and video_writer is not None:
                    frame_img = loaded_frames[global_fidx].copy()
                    for obj_id in init_prompts.keys():
                        mask = masks_use.get(obj_id)
                        bbox = bboxes.get(obj_id, (0, 0, 0, 0))
                        color = COLORS[obj_id % len(COLORS)]
                        if mask is not None and mask.any():
                            overlay = frame_img.copy()
                            overlay[mask] = color
                            frame_img = cv2.addWeighted(frame_img, 1.0, overlay, 0.2, 0)
                        if bbox != (0, 0, 0, 0):
                            x1, y1, x2, y2 = bbox
                            cv2.rectangle(frame_img, (x1, y1), (x2, y2), color, 2)
                            cv2.putText(frame_img, f"ID{obj_id}", (x1, max(0, y1 - 6)),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    video_writer.write(frame_img)
        
        del state, predictor
        torch.cuda.empty_cache()
        
    finally:
        if osp.exists(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)
    
    return results, last_good_idx


def run_tracking(
    video_path: str,
    txt_path: str,
    model_path: str,
    output_video_path: str,
    output_csv_path: str,
    save_video: bool = True,
    segment_size: int = 500
):
    """
    Run pure SAM2 tracking on video using segment-based processing.
    """
    model_cfg = determine_model_config(model_path)
    predictor = build_sam2_video_predictor(model_cfg, model_path, device="cuda:0")
    
    frames_or_path = prepare_frames_or_path(video_path)
    init_boxes = load_initial_boxes(txt_path)
    obj_ids = sorted(init_boxes.keys())
    obj_count = len(obj_ids)
    
    loaded_frames, frame_rate, (H, W) = load_all_frames(video_path)
    total_frames = len(loaded_frames)
    
    video_writer = None
    if save_video:
        out_dir = osp.dirname(output_video_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(output_video_path, fourcc, frame_rate, (W, H))
    
    csv_file = open(output_csv_path, 'w', newline='')
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["frame_id", "seg_id", "obj_id", "x", "y", "w", "h", "mask_area"])
    
    all_results = {}
    cur = 0
    seg_id = 0
    
    init_prompts = {}
    for obj_id in obj_ids:
        init_prompts[obj_id] = {"box": init_boxes[obj_id]}
    
    while cur < total_frames:
        segment_end = min(cur + segment_size, total_frames)
        
        results, last_good = run_segment(
            loaded_frames=loaded_frames,
            model_cfg=model_cfg,
            model_path=model_path,
            start_idx=cur,
            end_idx_exclusive=segment_end,
            init_prompts=init_prompts,
            segment_size=segment_size,
            save_to_video=False,
            video_writer=None
        )
        
        for fidx, rec in results.items():
            all_results[fidx] = (seg_id, rec)
        
        if last_good is None:
            break
        
        cur = segment_end
        seg_id += 1
        
        if cur < total_frames:
            last_results = {}
            for fidx in range(max(cur - 10, 0), cur):
                if fidx in all_results:
                    last_results[fidx] = all_results[fidx][1]
            
            if last_results:
                last_fidx = max(last_results.keys())
                last_rec = last_results[last_fidx]
                init_prompts = {}
                for obj_id in obj_ids:
                    mask = last_rec["masks"].get(obj_id)
                    if mask is not None and mask.any():
                        bbox = mask_to_bbox(mask)
                        init_prompts[obj_id] = {"box": bbox}
                    else:
                        bbox = last_rec["bboxes"].get(obj_id, (0, 0, 0, 0))
                        if bbox != (0, 0, 0, 0):
                            init_prompts[obj_id] = {"box": bbox}
                        else:
                            init_prompts[obj_id] = {"box": init_boxes[obj_id]}
            else:
                init_prompts = {}
                for obj_id in obj_ids:
                    init_prompts[obj_id] = {"box": init_boxes[obj_id]}
    
    if save_video and video_writer is not None:
        COLORS = [
            (255, 0, 0), (0, 255, 0), (0, 0, 255),
            (255, 255, 0), (255, 0, 255), (0, 255, 255),
            (128, 0, 255), (255, 128, 0), (0, 255, 128)
        ]
        
        for fidx in range(total_frames):
            if fidx not in all_results:
                img = loaded_frames[fidx].copy()
                video_writer.write(img)
                continue
            
            seg_id_use, rec = all_results[fidx]
            img = loaded_frames[fidx].copy()
            masks = rec["masks"]
            bboxes = rec["bboxes"]
            
            for obj_id in obj_ids:
                mask = masks.get(obj_id)
                bbox = bboxes.get(obj_id, (0, 0, 0, 0))
                if mask is not None and mask.any() and bbox != (0, 0, 0, 0):
                    x1, y1, x2, y2 = bbox
                    color = COLORS[obj_id % len(COLORS)]
                    overlay = img.copy()
                    overlay[mask] = color
                    img = cv2.addWeighted(img, 1.0, overlay, 0.2, 0)
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(img, f"S{seg_id_use}:ID{obj_id}", (x1, max(0, y1 - 6)),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            video_writer.write(img)
    
    for fidx in sorted(all_results.keys()):
        seg_id_use, rec = all_results[fidx]
        bboxes = rec["bboxes"]
        masks = rec["masks"]
        for obj_id in obj_ids:
            bbox = bboxes.get(obj_id, (0, 0, 0, 0))
            mask = masks.get(obj_id)
            area = mask_area(mask)
            x1, y1, x2, y2 = bbox
            x, y = x1, y1
            w, h = max(0, x2 - x1), max(0, y2 - y1)
            csv_writer.writerow([fidx, seg_id_use, obj_id, x, y, w, h, area])
    
    if video_writer is not None:
        video_writer.release()
    csv_file.close()
    
    del predictor
    gc.collect()
    torch.cuda.empty_cache()
    
    print(f"Tracking completed with {seg_id + 1} segments. Results saved to:")
    print(f"  CSV: {output_csv_path}")
    if save_video:
        print(f"  Video: {output_video_path}")


def main():
    parser = argparse.ArgumentParser(description="Pure SAM2 tracking without YOLO")
    parser.add_argument("--video_path", type=str, default="4_fish_data/segment_0002/segment_0002.mp4", help="Input video path or directory of frames")
    parser.add_argument("--txt_path", type=str, default="4_fish_data/segment_0002/bbx.txt", help="Path to initial bounding boxes file")
    parser.add_argument("--model_path", type=str, default="sam2/checkpoints/sam2.1_hiera_tiny.pt", help="Path to SAM2 model checkpoint")
    parser.add_argument("--yolo_weights", type=str, default="yolo_finetune/runs/train/yolo_occlusion_v10x/weights/best.pt", help="Path to YOLO model weights")
    parser.add_argument("--output_video", type=str, default=None, help="Output video path")
    parser.add_argument("--output_csv", type=str, default=None, help="Output CSV path (optional)")
    parser.add_argument("--save_video", action="store_true", default=True, help="Save visualization video")
    parser.add_argument("--segment_size", type=int, default=500, help="Segment size in frames")
    
    args = parser.parse_args()
    
    if args.output_video is None:
        base_name = osp.splitext(osp.basename(args.video_path))[0]
        args.output_video = f"results/{base_name}/sam2_pure_{base_name}.mp4"
    
    if args.output_csv is None:
        base_name = osp.splitext(osp.basename(args.video_path))[0]
        args.output_csv = f"results/{base_name}/sam2_pure_{base_name}.csv"
    
    os.makedirs(osp.dirname(args.output_video), exist_ok=True)
    os.makedirs(osp.dirname(args.output_csv), exist_ok=True)
    
    run_tracking(
        video_path=args.video_path,
        txt_path=args.txt_path,
        model_path=args.model_path,
        output_video_path=args.output_video,
        output_csv_path=args.output_csv,
        save_video=args.save_video,
        segment_size=args.segment_size
    )


if __name__ == "__main__":
    main()
