import os
import time
import random
from pathlib import Path

import cv2
import numpy as np
import torch

from model import VideoNetModel


# ==================== 配置区 ====================

# 模型文件夹
MODEL_DIR = Path("model")

# 测试视频文件夹
VIDEO_DIR = Path("data") / "tuoyifu"
# VIDEO_DIR = Path("data") / "jindongmai"
# VIDEO_DIR = Path("data")

# 采样帧数
NUM_FRAMES = 16

# 输入图像尺寸
IMAGE_SIZE = 224

# 采样策略：uniform / random_segment / dense
SAMPLING_STRATEGY = "uniform"

# 你的 CPR 动作类别名称
# 注意：顺序必须和训练时 dataset.classes 的顺序一致
CLASS_NAMES = [
    "chuanyifu",
    "huxidao",
    "jindongmai",
    "others",
    "paijian",
    "tuoyifu",
]

# 支持的视频格式
VIDEO_EXTS = [".mp4", ".avi", ".mov", ".mkv", ".wmv"]


def find_model_file(model_dir: Path):
    """
    自动从 model 文件夹中寻找模型文件。
    优先选择文件名中包含 best 的 .pth 文件。
    """
    if not model_dir.exists():
        raise FileNotFoundError(f"模型文件夹不存在: {model_dir}")

    model_files = list(model_dir.glob("*.pth"))

    if not model_files:
        raise FileNotFoundError(f"在 {model_dir} 中没有找到 .pth 模型文件")

    best_models = [p for p in model_files if "best" in p.name.lower()]

    if best_models:
        # 按修改时间排序，取最新的 best 模型
        return max(best_models, key=lambda p: p.stat().st_mtime)

    # 如果没有 best 模型，就取最新的 .pth 文件
    return max(model_files, key=lambda p: p.stat().st_mtime)


def get_video_files(video_dir: Path):
    """
    获取测试文件夹下的所有视频。
    """
    if not video_dir.exists():
        raise FileNotFoundError(f"测试视频文件夹不存在: {video_dir}")

    video_files = []

    for ext in VIDEO_EXTS:
        video_files.extend(video_dir.glob(f"*{ext}"))

    video_files = sorted(video_files)

    if not video_files:
        raise FileNotFoundError(f"在 {video_dir} 中没有找到视频文件")

    return video_files


def get_frame_indices(total_frames, num_frames=16, sampling_strategy="uniform"):
    """
    根据采样策略获取视频帧索引。
    """

    if total_frames <= 0:
        return np.zeros(num_frames, dtype=int)

    if total_frames < num_frames:
        indices = list(range(total_frames))
        while len(indices) < num_frames:
            indices.extend(indices[:num_frames - len(indices)])
        return np.array(indices[:num_frames])

    if sampling_strategy == "uniform":
        frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)

    elif sampling_strategy == "random_segment":
        if total_frames == num_frames:
            frame_indices = np.arange(num_frames)
        else:
            min_segment_length = max(num_frames, total_frames // 2)
            max_segment_length = total_frames
            segment_length = random.randint(min_segment_length, max_segment_length)

            max_start_idx = max(0, total_frames - segment_length)
            start_idx = random.randint(0, max_start_idx) if max_start_idx > 0 else 0

            end_idx = start_idx + segment_length - 1
            frame_indices = np.linspace(start_idx, end_idx, num_frames, dtype=int)

    elif sampling_strategy == "dense":
        segment_length = total_frames / num_frames
        frame_indices = []

        for i in range(num_frames):
            segment_start = int(i * segment_length)
            segment_end = int((i + 1) * segment_length)
            segment_end = min(segment_end, total_frames)

            frame_idx = (segment_start + segment_end) // 2
            frame_idx = min(frame_idx, total_frames - 1)

            frame_indices.append(frame_idx)

        frame_indices = np.array(frame_indices)

    else:
        frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)

    frame_indices = np.clip(frame_indices, 0, total_frames - 1)
    return frame_indices


def load_model(model_path: Path, device):
    """
    加载训练好的 VideoNetModel。
    """
    print(f"加载模型: {model_path}")

    checkpoint = torch.load(model_path, map_location="cpu")

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        num_classes = checkpoint.get("num_classes", len(CLASS_NAMES))

        epoch = checkpoint.get("epoch", "N/A")
        best_acc = checkpoint.get("best_acc", "N/A")

        print(f"检测到完整 checkpoint: epoch={epoch}, best_acc={best_acc}")
    else:
        state_dict = checkpoint
        num_classes = len(CLASS_NAMES)

    # 处理 DataParallel 保存的 module. 前缀
    if any(k.startswith("module.") for k in state_dict.keys()):
        print("检测到 module. 前缀，正在移除")
        state_dict = {
            k.replace("module.", ""): v
            for k, v in state_dict.items()
        }

    model = VideoNetModel(
        num_classes=num_classes,
        input_size=(NUM_FRAMES, IMAGE_SIZE, IMAGE_SIZE)
    )

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    print(f"模型加载完成，类别数: {num_classes}")
    return model


def preprocess_video(video_path: Path, device):
    """
    读取一个视频，采样 NUM_FRAMES 帧，并转换成模型输入。
    输出 shape:
        (1, 3, NUM_FRAMES, IMAGE_SIZE, IMAGE_SIZE)
    """
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    frame_indices = get_frame_indices(
        total_frames,
        num_frames=NUM_FRAMES,
        sampling_strategy=SAMPLING_STRATEGY
    )

    frames = []

    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()

        if not ret:
            frame = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(
                frame,
                (IMAGE_SIZE, IMAGE_SIZE),
                interpolation=cv2.INTER_LINEAR
            )

        frames.append(frame)

    cap.release()

    frames = np.array(frames)  # (T, H, W, C)
    frames = frames.transpose((3, 0, 1, 2))  # (C, T, H, W)

    frames = torch.tensor(frames).float() / 255.0

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1, 1)

    frames = (frames - mean) / std

    frames = frames.unsqueeze(0).to(device)

    info = {
        "total_frames": total_frames,
        "fps": fps,
        "frame_indices": frame_indices.tolist()
    }

    return frames, info


def predict_one_video(model, video_path: Path, device):
    """
    预测单个视频。
    """
    inputs, info = preprocess_video(video_path, device)

    start_time = time.time()

    with torch.no_grad():
        outputs = model(inputs)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, pred = torch.max(probabilities, dim=1)

    infer_time = time.time() - start_time

    pred_idx = pred.item()
    pred_class = CLASS_NAMES[pred_idx]
    pred_conf = confidence.item()

    all_probs = {
        CLASS_NAMES[i]: probabilities[0][i].item()
        for i in range(len(CLASS_NAMES))
    }

    top5 = sorted(
        all_probs.items(),
        key=lambda x: x[1],
        reverse=True
    )[:5]

    result = {
        "video": str(video_path),
        "pred_class": pred_class,
        "confidence": pred_conf,
        "top5": top5,
        "infer_time": infer_time,
        "info": info
    }

    return result


def main():
    print("=" * 70)
    print("CPR 动作识别批量测试脚本")
    print("=" * 70)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    model_path = find_model_file(MODEL_DIR)
    video_files = get_video_files(VIDEO_DIR)

    print(f"模型文件: {model_path}")
    print(f"测试视频目录: {VIDEO_DIR}")
    print(f"视频数量: {len(video_files)}")
    print(f"类别名称: {CLASS_NAMES}")
    print()

    model = load_model(model_path, device)

    # 模型预热
    with torch.no_grad():
        dummy_input = torch.randn(
            1,
            3,
            NUM_FRAMES,
            IMAGE_SIZE,
            IMAGE_SIZE
        ).to(device)
        model(dummy_input)

    print("\n开始预测...")
    print("=" * 70)

    correct_count = 0
    total_count = 0

    # 因为当前文件夹是 data/chuanyifu，所以真实标签默认是 chuanyifu
    true_label = VIDEO_DIR.name

    for video_path in video_files:
        result = predict_one_video(model, video_path, device)

        total_count += 1
        if result["pred_class"] == true_label:
            correct_count += 1

        print(f"\n视频: {video_path.name}")
        print(f"真实类别: {true_label}")
        print(f"预测类别: {result['pred_class']}")
        print(f"置信度: {result['confidence']:.4f}")
        print(f"推理耗时: {result['infer_time']:.4f} 秒")
        print(f"视频信息: {result['info']['total_frames']} 帧, {result['info']['fps']:.2f} FPS")

        print("Top-5:")
        for rank, (cls_name, prob) in enumerate(result["top5"], start=1):
            print(f"  {rank}. {cls_name}: {prob:.4f}")

    print("\n" + "=" * 70)
    print("预测完成")
    print(f"总视频数: {total_count}")
    print(f"预测正确数: {correct_count}")
    print(f"当前文件夹准确率: {correct_count / total_count:.4f}")
    print("=" * 70)


if __name__ == "__main__":
    main()