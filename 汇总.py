# -*- coding: utf-8 -*-
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

from model import VideoNetModel


# ==================== 基础配置 ====================
VIDEO_PATH = '21.mp4'
MODEL_DIR = Path("model")

TOTAL_ROUNDS = 5
NUM_FRAMES = 16
IMAGE_SIZE = 224
# 动作分类沿用原先训练/测试方式：取最近 3 秒视频片段，并从中均匀采样 16 帧。
CLASSIFIER_WINDOW_SECONDS = 2.0
# CLASSIFIER_INTERVAL = 8
CLASSIFIER_INTERVAL = 4
# 暂时不使用置信度阈值：识别结果只取概率最高的 top1 类别。
# CLASSIFIER_CONF_THRESHOLD = 0.55
CLASSIFIER_STABLE_HITS = 2

CLASS_NAMES = [
    "chuanyifu",
    "huxidao",
    "jindongmai",
    "others",
    "paijian",
    "tuoyifu",
]

STEP_TARGETS = {
    # 暂时跳过动作1：轻拍双肩检测。需要恢复时取消下一行注释，并把初始 state 改回 "STEP_1"。
    # "STEP_1": ("1.轻拍双肩", "paijian"),
    # 脱衣服和穿衣服暂时作为同一类动作识别，具体含义由流程顺序区分。
    "STEP_2": ("2.给假人脱衣服", ("tuoyifu", "chuanyifu")),
    "STEP_3": ("3.检查颈动脉", "jindongmai"),
    # 暂时跳过动作5：清理口腔异物检测。需要恢复时取消下一行注释，并恢复第1轮按压后的跳转。
    # "STEP_5": ("5.清理口腔异物", "huxidao"),
    "STEP_7": ("7.再次检查颈动脉", "jindongmai"),
    # 脱衣服和穿衣服暂时作为同一类动作识别，具体含义由流程顺序区分。
    "STEP_8": ("8.给假人穿衣服", ("tuoyifu", "chuanyifu")),
}

# ==================== YOLO / MediaPipe 配置 ====================
MP_MODEL_PATH = "hand_landmarker.task"
YOLO_HAND = "hand.pt"
YOLO_BODY = "body.pt"
YOLO_HEAD = "head.pt"

# ==================== 按压与人工呼吸参数 ====================
SMOOTH_WINDOW = 5
MOVEMENT_THRESHOLD = 0.002
MIN_PRESS_INTERVAL = 0.3
EMA_ALPHA = 0.4
CPR_TIMEOUT = 3.0
MIN_CPR_COUNT = 5

HOLD_TIME_BREATH = 1.2
BREATH_TIMEOUT = 3.0
BREATH_IOU_THRESHOLD = 0.05

FONT_CANDIDATES = [
    Path("C:/Windows/Fonts/msyh.ttc"),
    Path("C:/Windows/Fonts/simhei.ttf"),
    Path("C:/Windows/Fonts/simsun.ttc"),
]
_FONT_CACHE = {}


def configure_console_encoding():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")


def contains_non_ascii(text):
    return any(ord(char) > 127 for char in text)


def get_display_font(size):
    if size not in _FONT_CACHE:
        for font_path in FONT_CANDIDATES:
            if font_path.exists():
                _FONT_CACHE[size] = ImageFont.truetype(str(font_path), size)
                break
        else:
            _FONT_CACHE[size] = ImageFont.load_default()
    return _FONT_CACHE[size]


def draw_text(frame, text, origin, font_scale, color, thickness=1):
    if not contains_non_ascii(text):
        cv2.putText(
            frame,
            text,
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            thickness,
        )
        return

    font_size = max(12, int(font_scale * 32))
    font = get_display_font(font_size)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb_frame)
    draw = ImageDraw.Draw(pil_image)
    x, y = origin
    draw.text(
        (x, max(0, y - font_size)),
        text,
        font=font,
        fill=(color[2], color[1], color[0]),
        stroke_width=max(0, thickness - 1),
        stroke_fill=(0, 0, 0),
    )
    frame[:] = cv2.cvtColor(np.asarray(pil_image), cv2.COLOR_RGB2BGR)


def find_model_file(model_dir: Path) -> Path:
    if not model_dir.exists():
        raise FileNotFoundError(f"模型文件夹不存在: {model_dir}")

    model_files = list(model_dir.glob("*.pth"))
    if not model_files:
        raise FileNotFoundError(f"在 {model_dir} 中没有找到 .pth 模型文件")

    best_models = [p for p in model_files if "best" in p.name.lower()]
    if best_models:
        return max(best_models, key=lambda p: p.stat().st_mtime)
    return max(model_files, key=lambda p: p.stat().st_mtime)


def load_action_model(model_path: Path, device: torch.device):
    print(f"加载动作分类模型: {model_path}")
    checkpoint = torch.load(model_path, map_location="cpu")

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        num_classes = checkpoint.get("num_classes", len(CLASS_NAMES))
        print(
            "检测到完整 checkpoint: "
            f"epoch={checkpoint.get('epoch', 'N/A')}, "
            f"best_acc={checkpoint.get('best_acc', 'N/A')}"
        )
    else:
        state_dict = checkpoint
        num_classes = len(CLASS_NAMES)

    if any(k.startswith("module.") for k in state_dict.keys()):
        print("检测到 module. 前缀，正在移除")
        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}

    model = VideoNetModel(
        num_classes=num_classes,
        input_size=(NUM_FRAMES, IMAGE_SIZE, IMAGE_SIZE),
    )
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    with torch.no_grad():
        dummy_input = torch.randn(
            1,
            3,
            NUM_FRAMES,
            IMAGE_SIZE,
            IMAGE_SIZE,
            device=device,
        )
        model(dummy_input)

    print(f"动作分类模型加载完成，类别数: {num_classes}")
    return model


def preprocess_frame_window(frame_window, device: torch.device):
    frames = []
    for frame in frame_window:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
        frames.append(rgb)

    frames = np.array(frames).transpose((3, 0, 1, 2))
    tensor = torch.tensor(frames).float() / 255.0

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1, 1)
    tensor = (tensor - mean) / std

    return tensor.unsqueeze(0).to(device)


def predict_action_window(model, frame_window, device: torch.device):
    inputs = preprocess_frame_window(frame_window, device)

    with torch.no_grad():
        outputs = model(inputs)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, pred = torch.max(probabilities, dim=1)

    pred_idx = pred.item()
    return CLASS_NAMES[pred_idx], confidence.item()


def append_classifier_frame(frame_buffer, frame, timestamp_ms):
    timestamp_sec = timestamp_ms / 1000.0
    frame_buffer.append((timestamp_sec, frame.copy()))

    min_timestamp = timestamp_sec - CLASSIFIER_WINDOW_SECONDS
    while frame_buffer and frame_buffer[0][0] < min_timestamp:
        frame_buffer.popleft()


def classifier_window_ready(frame_buffer):
    if len(frame_buffer) < NUM_FRAMES:
        return False

    duration = frame_buffer[-1][0] - frame_buffer[0][0]
    return duration >= CLASSIFIER_WINDOW_SECONDS


def sample_classifier_window(frame_buffer):
    frames = [item[1] for item in frame_buffer]

    if len(frames) < NUM_FRAMES:
        indices = list(range(len(frames)))
        while len(indices) < NUM_FRAMES:
            indices.extend(indices[: NUM_FRAMES - len(indices)])
        return [frames[i] for i in indices[:NUM_FRAMES]]

    indices = np.linspace(0, len(frames) - 1, NUM_FRAMES, dtype=int)
    return [frames[i] for i in indices]


def compute_iou(box_a, box_b):
    x_a = max(box_a[0], box_b[0])
    y_a = max(box_a[1], box_b[1])
    x_b = min(box_a[2], box_b[2])
    y_b = min(box_a[3], box_b[3])

    inter_area = max(0, x_b - x_a) * max(0, y_b - y_a)
    if inter_area == 0:
        return 0.0

    box_a_area = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    box_b_area = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    return inter_area / float(box_a_area + box_b_area - inter_area)


def get_first_box(boxes, cls_id):
    return next((box for box in boxes if int(box[5]) == cls_id), None)


def draw_yolo_boxes(frame, boxes_hand, boxes_body, boxes_head):
    for box in boxes_hand:
        x1, y1, x2, y2, conf, cls = box
        label = "hand1" if int(cls) == 0 else "hand2"
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255, 100, 0), 2)
        cv2.putText(
            frame,
            label,
            (int(x1), int(y1) - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 100, 0),
            1,
        )

    body_labels = {0: "dummy_head", 1: "dummy_body", 2: "nose"}
    for box in boxes_body:
        x1, y1, x2, y2, conf, cls = box
        label = body_labels.get(int(cls), "unknown")
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 2)
        cv2.putText(
            frame,
            label,
            (int(x1), int(y1) - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
        )

    for box in boxes_head:
        x1, y1, x2, y2, conf, cls = box
        if int(cls) == 0:
            cv2.rectangle(
                frame,
                (int(x1), int(y1)),
                (int(x2), int(y2)),
                (255, 0, 255),
                2,
            )
            cv2.putText(
                frame,
                "doc_head",
                (int(x1), int(y1) - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 0, 255),
                1,
            )


def detect_yolo(model_hand, model_body, model_head, frame, need_head=False):
    res_hand = model_hand.predict(frame, verbose=False)[0]
    res_body = model_body.predict(frame, verbose=False)[0]

    boxes_hand = res_hand.boxes.data.cpu().numpy() if len(res_hand.boxes) else []
    boxes_body = res_body.boxes.data.cpu().numpy() if len(res_body.boxes) else []

    if need_head:
        res_head = model_head.predict(frame, verbose=False)[0]
        boxes_head = res_head.boxes.data.cpu().numpy() if len(res_head.boxes) else []
    else:
        boxes_head = []

    return boxes_hand, boxes_body, boxes_head


def detect_hand_landmarks(landmarker, frame, timestamp_ms):
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    mp_result = landmarker.detect_for_video(mp_image, timestamp_ms)

    if not mp_result.hand_landmarks:
        return np.array([])

    hand = mp_result.hand_landmarks[0]
    landmarks = np.array([[lm.x, lm.y] for lm in hand])
    for lm in landmarks:
        cv2.circle(frame, (int(lm[0] * w), int(lm[1] * h)), 3, (0, 255, 0), -1)
    return landmarks


class CompressionTracker:
    def __init__(self):
        self.reset_round()

    def reset_round(self):
        self.y_history = deque(maxlen=SMOOTH_WINDOW)
        self.smooth_y = None
        self.prev_smooth_y = None
        self.count = 0
        self.last_stage = "IDLE"
        self.last_press_time = 0.0
        self.first_press_time = None
        self.last_counted_press_time = None
        self.frequency = 0.0

    def update(self, mp_landmarks, current_time):
        if len(mp_landmarks) > 0:
            palm_y = (mp_landmarks[0][1] + mp_landmarks[9][1]) / 2
            if self.smooth_y is None:
                self.smooth_y = palm_y
            else:
                self.smooth_y = EMA_ALPHA * palm_y + (1 - EMA_ALPHA) * self.smooth_y

            self.y_history.append(self.smooth_y)

            if self.prev_smooth_y is not None:
                delta_y = self.smooth_y - self.prev_smooth_y
                current_stage = self.last_stage

                if delta_y > MOVEMENT_THRESHOLD:
                    current_stage = "PRESSING"
                elif delta_y < -MOVEMENT_THRESHOLD:
                    current_stage = "RELEASING"

                if self.last_stage == "PRESSING" and current_stage == "RELEASING":
                    if current_time - self.last_press_time > MIN_PRESS_INTERVAL:
                        self.count += 1
                        self.last_press_time = current_time
                        self.last_counted_press_time = current_time
                        if self.first_press_time is None:
                            self.first_press_time = current_time

                if abs(delta_y) > MOVEMENT_THRESHOLD:
                    self.last_stage = current_stage

            self.prev_smooth_y = self.smooth_y

        if self.last_press_time > 0 and current_time - self.last_press_time > CPR_TIMEOUT:
            if self.count < MIN_CPR_COUNT:
                short_count = self.count
                print(f"【警告】按压中断！当前按压仅 {short_count} 次 (<{MIN_CPR_COUNT} 次)，计数已归零，请继续按压！")
                self.reset_round()
                return False

            if self.first_press_time is not None and self.last_counted_press_time is not None:
                time_taken = self.last_counted_press_time - self.first_press_time
                if time_taken > 0:
                    self.frequency = (self.count / time_taken) * 60

            print(f"按压结束！总数: {self.count}, 频率: {self.frequency:.1f} 次/分")
            return True

        return False


class BreathTracker:
    def __init__(self):
        self.total_count = 0
        self.reset_round()

    def reset_round(self):
        self.round_count = 0
        self.is_breathing = False
        self.breath_counted = False
        self.timer_start = None
        self.last_breath_time = 0.0
        self.current_iou = 0.0

    def update(self, boxes_head, boxes_body, current_time):
        doc_head = get_first_box(boxes_head, 0)
        dummy_head = get_first_box(boxes_body, 0)
        self.current_iou = 0.0

        if doc_head is not None and dummy_head is not None:
            self.current_iou = compute_iou(doc_head, dummy_head)

            if self.current_iou > BREATH_IOU_THRESHOLD:
                if not self.is_breathing:
                    self.timer_start = current_time
                    self.is_breathing = True

                elapsed = current_time - self.timer_start
                if elapsed > HOLD_TIME_BREATH and not self.breath_counted:
                    self.total_count += 1
                    self.round_count += 1
                    self.breath_counted = True
                    print(f"=== 成功记录1次人工呼吸！累计: {self.total_count} 次 ===")

                self.last_breath_time = current_time
            else:
                self.is_breathing = False
                self.breath_counted = False
        else:
            self.is_breathing = False
            self.breath_counted = False

        if self.last_breath_time > 0 and current_time - self.last_breath_time > BREATH_TIMEOUT:
            print(f"=== 第 {self.round_count} 次人工呼吸计数，本轮人工呼吸环节结束 ===")
            return True

        return False


def make_landmarker():
    base_options = mp.tasks.BaseOptions(model_asset_path=MP_MODEL_PATH)
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)


def reset_classifier_state(frame_buffer):
    frame_buffer.clear()
    return {
        "hits": 0,
        "last_pred": "none",
        "last_conf": 0.0,
    }


def draw_ui(
    frame,
    state,
    round_index,
    classifier_state,
    compression_tracker,
    breath_tracker,
    state_msg,
    color=(255, 255, 255),
):
    h, w, _ = frame.shape
    cv2.rectangle(frame, (0, 0), (w, 96), (0, 0, 0), -1)

    draw_text(
        frame,
        state_msg,
        (20, 36),
        0.8,
        color,
        2,
    )
    draw_text(
        frame,
        f"Round: {round_index}/{TOTAL_ROUNDS} | State: {state}",
        (20, 72),
        0.65,
        (220, 220, 220),
        2,
    )

    pred_text = (
        f"Classifier: {classifier_state['last_pred']} "
        f"{classifier_state['last_conf']:.2f} "
        f"hits={classifier_state['hits']}/{CLASSIFIER_STABLE_HITS}"
    )
    draw_text(
        frame,
        pred_text,
        (20, h - 70),
        0.65,
        (255, 255, 255),
        2,
    )

    cpr_text = (
        f"CPR: {compression_tracker.count} presses, "
        f"{compression_tracker.frequency:.1f} bpm"
    )
    draw_text(
        frame,
        cpr_text,
        (20, h - 40),
        0.65,
        (0, 255, 0),
        2,
    )

    breath_text = (
        f"Breaths: total={breath_tracker.total_count}, "
        f"round={breath_tracker.round_count}, IoU={breath_tracker.current_iou:.3f}"
    )
    draw_text(
        frame,
        breath_text,
        (20, h - 12),
        0.65,
        (0, 150, 255),
        2,
    )


def print_transition(message):
    print("=" * 60)
    print(message)
    print("=" * 60)


def main():
    configure_console_encoding()

    print("=" * 70)
    print("CPR 考核汇总脚本")
    print("=" * 70)

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {VIDEO_PATH}")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    action_model = load_action_model(find_model_file(MODEL_DIR), device)

    print("加载 YOLO 模型...")
    model_hand = YOLO(YOLO_HAND)
    model_body = YOLO(YOLO_BODY)
    model_head = YOLO(YOLO_HEAD)

    print("加载 MediaPipe 手部关键点模型...")
    landmarker = make_landmarker()

    frame_buffer = deque()
    classifier_state = reset_classifier_state(frame_buffer)
    compression_tracker = CompressionTracker()
    breath_tracker = BreathTracker()
    round_stats = []

    # 暂时跳过动作1：原始入口为 state = "STEP_1"。
    # state = "STEP_1"
    # step2 和 step3 顺序已对换：跳过动作1后先检测 STEP_3，再检测 STEP_2。
    state = "STEP_3"
    round_index = 1
    frame_index = 0
    last_timestamp_ms = -1

    # 暂时跳过动作1：原始提示为“系统启动，进入步骤 1: 轻拍双肩”。
    # print_transition("系统启动，进入步骤 1: 轻拍双肩")
    print_transition("系统启动，已跳过步骤 1，进入步骤 3: 检查颈动脉")

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("视频读取结束")
                break

            frame_index += 1
            current_time = time.time()
            h, w, _ = frame.shape

            timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
            if timestamp_ms <= last_timestamp_ms:
                timestamp_ms = last_timestamp_ms + 1
            last_timestamp_ms = timestamp_ms

            state_msg = ""
            ui_color = (255, 255, 255)

            if state in STEP_TARGETS:
                append_classifier_frame(frame_buffer, frame, timestamp_ms)
                step_label, target_classes = STEP_TARGETS[state]
                if isinstance(target_classes, str):
                    accepted_classes = (target_classes,)
                else:
                    accepted_classes = target_classes

                state_msg = f"[{step_label}] Target: {'/'.join(accepted_classes)}"
                ui_color = (255, 255, 255)

                should_predict = (
                    classifier_window_ready(frame_buffer)
                    and frame_index % CLASSIFIER_INTERVAL == 0
                )

                if should_predict:
                    pred_class, confidence = predict_action_window(
                        action_model,
                        sample_classifier_window(frame_buffer),
                        device,
                    )
                    classifier_state["last_pred"] = pred_class
                    classifier_state["last_conf"] = confidence

                    # 不考虑置信度阈值，只取概率最高的 top1 预测类别作为识别结果。
                    if pred_class in accepted_classes:
                        classifier_state["hits"] += 1
                    else:
                        classifier_state["hits"] = 0

                    print(
                        f"{step_label}: pred={pred_class}, "
                        f"conf={confidence:.3f}, "
                        f"hits={classifier_state['hits']}/{CLASSIFIER_STABLE_HITS}"
                    )

                    if classifier_state["hits"] >= CLASSIFIER_STABLE_HITS:
                        print_transition(f"{step_label} 完成")
                        classifier_state = reset_classifier_state(frame_buffer)

                        # 暂时跳过动作1：STEP_1 -> STEP_2 的分支保留在这里，恢复动作1时再启用。
                        # if state == "STEP_1":
                        #     state = "STEP_2"
                        if state == "STEP_3":
                            state = "STEP_2"
                        elif state == "STEP_2":
                            state = "COMPRESS"
                            compression_tracker.reset_round()
                            print_transition(f"进入第 {round_index} 轮: 按压")
                        # 暂时跳过动作5：STEP_5 -> BREATH 的分支保留在这里，恢复动作5时再启用。
                        # elif state == "STEP_5":
                        #     state = "BREATH"
                        #     breath_tracker.reset_round()
                        #     print_transition(f"进入第 {round_index} 轮: 人工呼吸")
                        elif state == "STEP_7":
                            state = "STEP_8"
                        elif state == "STEP_8":
                            state = "DONE"
                            print_transition("全部考核流程完成")

            elif state == "COMPRESS":
                state_msg = f"[4.按压] Round {round_index}/{TOTAL_ROUNDS}: {compression_tracker.count}"
                ui_color = (0, 255, 255)

                boxes_hand, boxes_body, boxes_head = detect_yolo(
                    model_hand,
                    model_body,
                    model_head,
                    frame,
                    need_head=False,
                )
                draw_yolo_boxes(frame, boxes_hand, boxes_body, boxes_head)

                mp_landmarks = detect_hand_landmarks(landmarker, frame, timestamp_ms)
                compression_done = compression_tracker.update(mp_landmarks, current_time)

                if compression_done:
                    round_stats.append(
                        {
                            "round": round_index,
                            "presses": compression_tracker.count,
                            "frequency": compression_tracker.frequency,
                            "breaths": None,
                        }
                    )

                    if round_index == 1:
                        # 暂时跳过动作5：原始逻辑是进入 STEP_5 检测清理口腔异物。
                        # state = "STEP_5"
                        # classifier_state = reset_classifier_state(frame_buffer)
                        # print_transition("第 1 轮按压完成，进入步骤 5: 清理口腔异物")
                        state = "BREATH"
                        breath_tracker.reset_round()
                        print_transition("第 1 轮按压完成，已跳过步骤 5，进入人工呼吸")
                    else:
                        state = "BREATH"
                        breath_tracker.reset_round()
                        print_transition(f"第 {round_index} 轮按压完成，进入人工呼吸")

            elif state == "BREATH":
                state_msg = (
                    f"[6.人工呼吸] Round {round_index}/{TOTAL_ROUNDS}: "
                    f"{breath_tracker.round_count}"
                )
                ui_color = (0, 150, 255)

                boxes_hand, boxes_body, boxes_head = detect_yolo(
                    model_hand,
                    model_body,
                    model_head,
                    frame,
                    need_head=True,
                )
                draw_yolo_boxes(frame, boxes_hand, boxes_body, boxes_head)

                breath_done = breath_tracker.update(boxes_head, boxes_body, current_time)
                if breath_tracker.current_iou > 0:
                    cv2.putText(
                        frame,
                        f"Head IoU: {breath_tracker.current_iou:.3f}",
                        (20, h - 100),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.75,
                        (255, 100, 100),
                        2,
                    )

                if breath_done:
                    if round_stats and round_stats[-1]["round"] == round_index:
                        round_stats[-1]["breaths"] = breath_tracker.round_count

                    if round_index < TOTAL_ROUNDS:
                        round_index += 1
                        state = "COMPRESS"
                        compression_tracker.reset_round()
                        print_transition(f"进入第 {round_index} 轮: 按压")
                    else:
                        state = "STEP_7"
                        classifier_state = reset_classifier_state(frame_buffer)
                        print_transition("5 轮完成，进入步骤 7: 再次检查颈动脉")

            elif state == "DONE":
                state_msg = "[DONE] CPR Assessment Finished"
                ui_color = (0, 255, 0)

            draw_ui(
                frame,
                state,
                round_index,
                classifier_state,
                compression_tracker,
                breath_tracker,
                state_msg,
                ui_color,
            )

            display = cv2.resize(frame, (1280, 720)) if w > 1280 else frame
            cv2.imshow("CPR AI Assessment Summary", display)

            if cv2.waitKey(10) & 0xFF == ord("q"):
                print("用户按 q 退出")
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()

    print("=" * 70)
    print("考核统计")
    for item in round_stats:
        breaths = item["breaths"] if item["breaths"] is not None else 0
        print(
            f"第 {item['round']} 轮: "
            f"按压 {item['presses']} 次, "
            f"频率 {item['frequency']:.1f} 次/分, "
            f"人工呼吸 {breaths} 次"
        )
    print(f"累计人工呼吸: {breath_tracker.total_count} 次")
    print("=" * 70)


if __name__ == "__main__":
    main()
