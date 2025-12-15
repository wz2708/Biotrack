#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, os, os.path as osp, sys, gc, csv, tempfile, shutil, subprocess
from pathlib import Path
from typing import Dict, Optional, Tuple, List
import numpy as np, cv2, torch
from tqdm.auto import tqdm

# ---- optional mem log
try:
    import psutil
    def log_mem(tag):
        p=psutil.Process(os.getpid()); print(f"[MEM] {tag}: RSS={p.memory_info().rss/1024/1024:.1f} MB")
except Exception:
    def log_mem(tag): print(f"[MEM] {tag}")

# ====== SAM2 ======
sys.path.append("./sam2")
from sam2.build_sam import build_sam2_video_predictor

def determine_model_cfg(model_path: str) -> str:
    mp = model_path.lower()
    if "large" in mp: return "configs/samurai/sam2.1_hiera_l.yaml"
    if "base_plus" in mp or "b+" in mp: return "configs/samurai/sam2.1_hiera_b+.yaml"
    if "small" in mp: return "configs/samurai/sam2.1_hiera_s.yaml"
    if "tiny" in mp: return "configs/samurai/sam2.1_hiera_t.yaml"
    return "configs/samurai/sam2.1_hiera_l.yaml"

def set_predictor_flags(predictor):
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

# ====== utils ======
COLORS = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255),
    (255, 255, 0), (255, 0, 255), (0, 255, 255),
    (128, 0, 255), (255, 128, 0), (0, 255, 128)
]

def load_txt(gt_path: str) -> Dict[int, Tuple[Tuple[int,int,int,int], int]]:
    with open(gt_path, 'r') as f:
        lines = [ln.strip() for ln in f.readlines() if ln.strip()]
    prompts = {}
    for obj_id, line in enumerate(lines):
        x, y, w, h = map(float, line.split(','))
        x, y, w, h = int(x), int(y), int(w), int(h)
        prompts[obj_id] = ((x, y, x + w, y + h), 0)
    return prompts

def mask_to_bbox(mask_bool: np.ndarray) -> Tuple[int,int,int,int]:
    nz = np.argwhere(mask_bool)
    if nz.size == 0: return (0,0,0,0)
    y_min, x_min = nz.min(axis=0).tolist()
    y_max, x_max = nz.max(axis=0).tolist()
    return int(x_min), int(y_min), int(x_max), int(y_max)

def ensure_dir(p: Path): p.parent.mkdir(parents=True, exist_ok=True)

def list_clip_dirs(root_dir: Path) -> List[Path]:
    out = []
    for p in sorted(root_dir.rglob("*")):
        if not p.is_dir(): continue
        bbx = (p/"bbx.txt").exists()
        fdir = p/"frames"
        has_frames = fdir.exists() and any(fdir.glob("*.png")) or any(fdir.glob("*.jpg")) or any(fdir.glob("*.jpeg"))
        has_mp4 = any(p.glob("*.mp4"))
        if bbx and (has_frames or has_mp4):
            out.append(p)
    return out

def pick_video_file(clip_dir: Path) -> Path:
    mp4s = sorted(clip_dir.glob("*.mp4"))
    if not mp4s: raise FileNotFoundError(f"No .mp4 in {clip_dir}")
    return mp4s[0]

def frame_reader_iter(video_path: str):
    cap = cv2.VideoCapture(video_path); assert cap.isOpened(), f"open fail: {video_path}"
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.get(cv2.CAP_PROP_FRAME_COUNT)>0 else None
    def gen():
        try:
            while True:
                ok, frame = cap.read()
                if not ok: break
                yield frame
        finally:
            cap.release()
    return (W,H,fps,frame_count), gen()

def frame_reader_iter_from_dir(frames_dir: Path, fps_default: float = 30.0):
    img_paths = sorted(list(frames_dir.glob("*.png"))+list(frames_dir.glob("*.jpg"))+list(frames_dir.glob("*.jpeg")))
    if not img_paths: raise RuntimeError(f"No frames in {frames_dir}")
    first = cv2.imread(str(img_paths[0]), cv2.IMREAD_UNCHANGED); assert first is not None
    H,W = first.shape[:2]; fps=fps_default; frame_count=len(img_paths)
    def gen():
        for p in img_paths:
            im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            if im is None: break
            yield im
    return (W,H,fps,frame_count), gen()

# --------- downscale helpers (OOM fallback) ----------
def downscale_frames_dir(src_dir: Path, scale: float) -> Path:
    tmpdir = src_dir.parent / f"_tmp_frames_x{scale}"
    tmpdir.mkdir(parents=True, exist_ok=True)
    dst = tmpdir / "frames"
    dst.mkdir(parents=True, exist_ok=True)
    imgs = sorted(list(src_dir.glob("*.png"))+list(src_dir.glob("*.jpg"))+list(src_dir.glob("*.jpeg")))
    for p in imgs:
        im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED);
        if im is None: continue
        nh, nw = max(1,int(im.shape[0]*scale)), max(1,int(im.shape[1]*scale))
        im2 = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(dst/p.name), im2)
    return dst

def extract_frames_from_mp4(video_path: str, scale: float=1.0, fps_out: float=30.0) -> Path:
    tmpdir = Path(tempfile.mkdtemp(prefix=f"mp4_to_frames_x{scale}_")); dst = tmpdir/"frames"
    dst.mkdir(parents=True, exist_ok=True)
    vf = []
    if abs(scale-1.0)>1e-6: vf.append(f"scale=iw*{scale}:ih*{scale}")
    if fps_out is not None: vf.append(f"fps={fps_out}")
    vf_str = ",".join(vf) if vf else "null"
    cmd = ["ffmpeg","-y","-loglevel","error","-i",video_path,"-vf",vf_str,str(dst/"%06d.png")]
    subprocess.run(cmd, check=True)
    return dst

def try_init_state_with_scales(predictor, base_path: str, use_frames: bool, scales: List[float]):
    """
    逐级缩放尝试 init_state。返回: (state, used_path, used_scale, cleanup_dirs)
    used_scale 是相对『原始输入』的缩放比例（1.0 表示未缩放）。
    """
    cleanup = []
    last_err = None
    for s in scales:
        try_path = base_path
        if s != 1.0:
            if use_frames:
                ds = downscale_frames_dir(Path(base_path), s)
            else:
                # 把 mp4 临时转为帧，同时缩放
                ds = extract_frames_from_mp4(base_path, scale=s, fps_out=None)
            cleanup.append(ds.parent.as_posix())
            try_path = ds.as_posix()
        log_mem(f"before init_state (scale={s})")
        try:
            state = predictor.init_state(try_path, offload_video_to_cpu=False)
            log_mem("after init_state")
            return state, try_path, s, cleanup
        except RuntimeError as e:
            last_err = e
            if "CUDA out of memory" in str(e):
                gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
                continue
            # 其他错误直接抛出
            raise
    raise last_err if last_err is not None else RuntimeError("init_state failed")

import os, shutil
from pathlib import Path
from typing import Dict, Optional, Tuple, List
import numpy as np, cv2, torch
from tqdm.auto import tqdm

# ---- 你现有的辅助函数假定已存在：load_txt, mask_to_bbox, ensure_dir, COLORS ----
def _safe_symlink(src: Path, dst: Path):
    try:
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        # 关键：把目标换成绝对路径
        os.symlink(src.resolve().as_posix(), dst.as_posix())
        return True
    except Exception:
        return False


def _mirror_chunk(frames_dir: Path, start_f: int, end_f: int, chunk_dir: Path):
    """
    把 [start_f, end_f) 的帧镜像到 chunk_dir：
    - 优先用软链接；失败则复制
    - 在 chunk_dir 里重新从 000000.png 连续编号
    """
    chunk_dir.mkdir(parents=True, exist_ok=True)
    ok = True
    for i, fidx in enumerate(range(start_f, end_f)):
        src = frames_dir / f"{fidx:06d}.png"
        if not src.exists():
            # 兼容 jpg
            src = frames_dir / f"{fidx:06d}.jpg"
            if not src.exists():
                ok = False
                break
        dst = chunk_dir / f"{i:06d}{src.suffix}"
        if not _safe_symlink(src, dst):
            try:
                shutil.copy2(src, dst)
            except Exception:
                ok = False
                break
    if not ok:
        raise RuntimeError(f"Failed to mirror frames {start_f}-{end_f} into {chunk_dir}")

def _count_frames_in_dir(frames_dir: Path) -> int:
    pngs = sorted(frames_dir.glob("*.png"))
    if pngs:
        # 假设是 000000.png 连续命名
        return len(pngs)
    jpgs = sorted(frames_dir.glob("*.jpg"))
    return len(jpgs)

def _read_frame(frames_dir: Path, idx: int):
    p = frames_dir / f"{idx:06d}.png"
    if not p.exists():
        p = frames_dir / f"{idx:06d}.jpg"
    im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise RuntimeError(f"Failed to read frame: {p}")
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    return im

def process_one_clip(
    predictor,
    clip_dir: Path,
    save_vis_video: bool = True,
    overlay_alpha: float = 0.25,
    progress: bool = True,
    pbar_parent=None,
    vis_scale: float = 1.0,
    max_objs_per_pass: int = 0,     # 仍支持分批对象（一般用不到）
    flush_every: int = 30,
    retry_scales: List[float] = [1.0],  # 这里不做降采样兜底，保持 1.0 即可
    chunk_size_frames: int = 300,       # ★ 每块帧数
    chunk_overlap: int = 0,             # ★ 块间重叠（通常 0）
) -> None:

    bbx_path = clip_dir / "bbx.txt"
    assert bbx_path.exists(), f"Missing bbx.txt in {clip_dir}"
    prompts = load_txt(str(bbx_path))
    all_obj_ids = sorted(prompts.keys())
    init_boxes_global = {oid: prompts[oid][0] for oid in all_obj_ids}  # 原分辨率

    # 必须有 frames 目录
    frames_dir = clip_dir / "frames"
    assert frames_dir.exists(), f"No frames/ under {clip_dir}"
    total_frames = _count_frames_in_dir(frames_dir)
    assert total_frames > 0, f"Empty frames dir: {frames_dir}"

    # 输出路径
    # 用第一帧尺寸/FPS（帧目录模式下 FPS 用 30）
    first = _read_frame(frames_dir, 0)
    H0, W0 = first.shape[:2]
    fps = 30.0
    out_W = int(round(W0 * (vis_scale if save_vis_video else 1.0)))
    out_H = int(round(H0 * (vis_scale if save_vis_video else 1.0)))
    video_stem = clip_dir.name if (clip_dir / f"{clip_dir.name}.mp4").exists() else "clip"
    vis_out_path = clip_dir / f"{video_stem}_mask.mp4"
    csv_out_path = clip_dir / f"{video_stem}_bboxes.csv"
    ensure_dir(csv_out_path)
    csv_f = open(csv_out_path, "w", newline="")
    csv_w = csv.writer(csv_f)
    csv_w.writerow(["frame_id", "obj_id", "x", "y", "w", "h", "mask_area"])

    writer = None
    if save_vis_video:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(str(vis_out_path), fourcc, fps, (out_W, out_H))
        if not writer.isOpened():
            raise RuntimeError(f"Cannot open VideoWriter: {vis_out_path}")

    # 进度条
    pbar_frames = tqdm(total=total_frames, desc=f"{clip_dir.name} (frames)", leave=False,
                       dynamic_ncols=True, position=1 if pbar_parent is not None else 0) if progress else None

    # 按时间切块
    step = max(1, chunk_size_frames - chunk_overlap)
    chunk_starts = list(range(0, total_frames, step))

    # 在 clip 下创建一个 _chunks 容器
    chunks_root = clip_dir / "_chunks"
    chunks_root.mkdir(parents=True, exist_ok=True)

    try:
        # 分批对象（可选）
        obj_groups = [all_obj_ids] if max_objs_per_pass <= 0 else \
                     [all_obj_ids[i:i+max_objs_per_pass] for i in range(0, len(all_obj_ids), max_objs_per_pass)]

        for pass_idx, ids_chunk in enumerate(obj_groups):
            # 当前批的“下一块初始化框”
            cur_init_boxes = init_boxes_global.copy()

            for k, s in enumerate(chunk_starts):
                e = min(s + chunk_size_frames, total_frames)
                if s >= e:
                    break

                chunk_dir = chunks_root / f"{s:06d}_{e:06d}"
                # 1) 实际把这段帧镜像（软链/复制）到 chunk_dir
                _mirror_chunk(frames_dir, s, e, chunk_dir)

                # 2) init_state → 只喂这个 chunk 的目录
                state = predictor.init_state(str(chunk_dir), offload_video_to_cpu=False)

                # 3) 把“本批”的初始框加入（frame_idx=0）
                for oid in ids_chunk:
                    predictor.add_new_points_or_box(state, box=cur_init_boxes.get(oid, (0,0,0,0)),
                                                    frame_idx=0, obj_id=oid)

                frames_since_flush = 0
                last_masks_for_next_init: Dict[int, Optional[np.ndarray]] = {oid: None for oid in all_obj_ids}

                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                    for local_f, oids_f, masks_f in predictor.propagate_in_video(state):
                        gid = s + local_f  # 全局帧号

                        # 当前原始帧（来自原 frames_dir）
                        frame_orig = _read_frame(frames_dir, gid)

                        # 整理 mask（chunk 尺寸 == 原尺寸，因为我们没做缩放）
                        id2mask = {}
                        if masks_f is not None and len(masks_f) > 0:
                            for oid, m in zip(oids_f, masks_f):
                                id2mask[int(oid)] = (m[0].detach().cpu().numpy() > 0.0)

                        # 记录 CSV & 准备下一块的初始化
                        for oid in ids_chunk:
                            mb = id2mask.get(oid, None)
                            if mb is None or not getattr(mb, "any", lambda: False)():
                                x1=y1=x2=y2=0; area=0
                                last_masks_for_next_init[oid] = None
                            else:
                                x1,y1,x2,y2 = mask_to_bbox(mb)
                                area = int(mb.sum())
                                last_masks_for_next_init[oid] = mb
                            x,y = x1,y1
                            w_box,h_box = max(0,x2-x1), max(0,y2-y1)
                            csv_w.writerow([gid, oid, x, y, w_box, h_box, area])

                        # 可视化（只写一次视频，叠加本批次的对象）
                        if writer is not None and pass_idx == len(obj_groups)-1:
                            vis = frame_orig
                            if vis_scale != 1.0:
                                vis = cv2.resize(vis, (out_W, out_H), interpolation=cv2.INTER_AREA)
                            overlay = vis.copy()
                            for oid in ids_chunk:
                                mb = last_masks_for_next_init.get(oid, None)
                                if mb is None or not getattr(mb, "any", lambda: False)():
                                    continue
                                mb_up = mb
                                if vis.shape[0] != H0 or vis.shape[1] != W0:
                                    # 可视化缩放的情况下把 mask 也缩放
                                    mb_up = cv2.resize(mb.astype(np.uint8), (vis.shape[1], vis.shape[0]),
                                                       interpolation=cv2.INTER_NEAREST).astype(bool)
                                color = COLORS[oid % len(COLORS)]
                                overlay[mb_up] = color
                                ys, xs = np.where(mb_up)
                                if ys.size and xs.size:
                                    x1,y1,x2,y2 = xs.min(), ys.min(), xs.max(), ys.max()
                                    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
                                    cv2.putText(overlay, f"id={oid}", (x1, max(0, y1-6)),
                                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                            vis = cv2.addWeighted(vis, 1.0, overlay, overlay_alpha, 0)
                            writer.write(vis)

                        frames_since_flush += 1
                        if frames_since_flush % flush_every == 0:
                            csv_f.flush(); os.fsync(csv_f.fileno())
                        if pbar_frames is not None and pass_idx == len(obj_groups)-1:
                            pbar_frames.update(1)

                # 4) 准备下一块的初始化框（用本块“最后一帧”的 mask → bbox）
                inv_last = last_masks_for_next_init
                next_init = {}
                for oid in all_obj_ids:
                    mb = inv_last.get(oid, None)
                    if mb is None or not getattr(mb, "any", lambda: False)():
                        next_init[oid] = (0,0,0,0)
                    else:
                        next_init[oid] = mask_to_bbox(mb)
                cur_init_boxes = next_init

                # 5) 清理 state（显存）与当前 chunk 目录（可保留以便排错：把下面的删除注释掉）
                try:
                    del state
                except Exception:
                    pass
                torch.cuda.empty_cache(); gc.collect()

                # 如果希望保留中间 chunk 方便复查，把下面两行注释掉
                shutil.rmtree(chunk_dir, ignore_errors=True)

    finally:
        try:
            csv_f.flush(); os.fsync(csv_f.fileno()); csv_f.close()
        except Exception:
            pass
        if writer is not None:
            writer.release()
        if pbar_frames is not None:
            pbar_frames.close()

    print(f"✅ Done: {clip_dir.name} | wrote {csv_out_path.name}" +
          (f" & {vis_out_path.name}" if save_vis_video else ""))


# ====== CLI ======
def main():
    ap = argparse.ArgumentParser("Batch SAMurai with frames-first input + OOM-safe auto downscale")
    ap.add_argument("--root_dir", type=str, default="4_fish_data")
    ap.add_argument("--model_path", type=str, default="sam2/checkpoints/sam2.1_hiera_base_plus.pt")
    ap.add_argument("--device", type=str, default="cuda:0")

    ap.add_argument("--save_to_video", type=str, default="true", choices=["true","false"])
    ap.add_argument("--overlay_alpha", type=float, default=0.25)
    ap.add_argument("--progress", type=str, default="true", choices=["true","false"])
    ap.add_argument("--vis_scale", type=float, default=1.0)
    ap.add_argument("--flush_every", type=int, default=30)
    ap.add_argument("--max_objs_per_pass", type=int, default=8)
    ap.add_argument("--fail_fast", action="store_true")
    ap.add_argument("--retry_scales", type=str, default="1.0,0.75,0.5,0.4,0.33",
                    help="遇到 CUDA OOM 时按顺序尝试的缩放比例列表")
    ap.add_argument("--chunk_size_frames", type=int, default=300,
                        help="时间分块大小（按帧），减小即可线性降低显存峰值")
    ap.add_argument("--chunk_overlap", type=int, default=0,
                        help="块间重叠帧数，>0 可提升鲁棒性")

    args = ap.parse_args()
    root = Path(args.root_dir); assert root.exists(), f"Root not found: {root}"

    # 环境提示：减少碎片
    print("TIP: export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:64")

    model_cfg = determine_model_cfg(args.model_path)
    print(f"[Init] Predictor: {model_cfg} | {args.model_path} | device={args.device}")
    predictor = build_sam2_video_predictor(model_cfg, args.model_path, device=args.device)
    set_predictor_flags(predictor)

    clip_dirs = list_clip_dirs(root)
    print(f"[Scan] Found {len(clip_dirs)} clip dirs under {root}")

    use_progress = (args.progress.lower()=="true")
    outer = tqdm(total=len(clip_dirs), desc="All clips", dynamic_ncols=True) if use_progress else None
    scales = [float(x) for x in args.retry_scales.split(",")]

    num_ok=num_fail=0
    for cdir in clip_dirs:
        try:
            # print(repr(cdir))
            if str(cdir) == "8_fish/000-001":
                print(cdir)
                process_one_clip(
                    predictor=predictor,
                    clip_dir=cdir,
                    save_vis_video=(args.save_to_video.lower()=="true"),
                    overlay_alpha=args.overlay_alpha,
                    progress=use_progress,
                    pbar_parent=outer,
                    vis_scale=args.vis_scale,
                    max_objs_per_pass=args.max_objs_per_pass,
                    flush_every=args.flush_every,
                    retry_scales=scales,
                )
                num_ok += 1
        except Exception as e:
            num_fail += 1
            print(f"❌ Error processing {cdir}: {e}")
            if args.fail_fast: break
        finally:
            if outer: outer.update(1)
            gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()

    try: del predictor
    except: pass
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
    if outer: outer.close()
    print(f"[Summary] OK={num_ok} | FAIL={num_fail}")

if __name__ == "__main__":
    main()
