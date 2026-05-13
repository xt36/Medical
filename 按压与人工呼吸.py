import cv2
import mediapipe as mp
import numpy as np
import time
from collections import deque
from ultralytics import YOLO

# ================= 参数配置 =================
VIDEO_PATH = '21.mp4'

# --- 阈值与时间参数 ---
FINGER_DISTANCE_THRESHOLD = 0.05
STABILITY_THRESHOLD = 0.003
HOLD_TIME_CAROTID = 1.0  # 触摸颈动脉稳定时间 (秒)
HOLD_TIME_HAND2 = 0.5 # 准备按压(hand2在身体内)稳定时间 (秒)
HOLD_TIME_NOSE = 1.0  # 捏鼻翼手与鼻子重叠保持时间 (秒)
HOLD_TIME_BREATH = 1.2  # 人工呼吸重合持续时间 (秒)
CPR_TIMEOUT = 3.0  # 超过此时间未按压，判定一轮CPR结束
BREATH_TIMEOUT = 3.0  # 吹气离开超过此时间，判定人工呼吸环节结束

# --- CPR 按压参数 ---
SMOOTH_WINDOW = 5
MOVEMENT_THRESHOLD = 0.002
MIN_PRESS_INTERVAL = 0.3
EMA_ALPHA = 0.4

# --- 模型路径 ---
MP_MODEL_PATH = "hand_landmarker.task"
YOLO_HAND = "hand.pt"
YOLO_BODY = "body.pt"
YOLO_HEAD = "head.pt"


# ================= 辅助函数 =================
def compute_iou(boxA, boxB):
    """计算两个矩形框的交并比(IoU)，用于判断重合"""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    if interArea == 0:
        return 0
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return interArea / float(boxAArea + boxBArea - interArea)


def check_overlap(boxA, boxB):
    """仅仅判断两个框是否有重叠部分 (只要碰在一起就返回 True)"""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    return (xB > xA) and (yB > yA)


def is_point_in_box(point, box):
    """判断点(x,y)是否在框(x1,y1,x2,y2)内"""
    return box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]


# ================= 1. 初始化模型 =================
print("正在加载 YOLOv12 模型...")
model_hand = YOLO(YOLO_HAND)
model_body = YOLO(YOLO_BODY)
model_head = YOLO(YOLO_HEAD)

print("正在加载 MediaPipe 模型...")
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MP_MODEL_PATH),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1
)
landmarker = HandLandmarker.create_from_options(options)
cap = cv2.VideoCapture(VIDEO_PATH)

# ================= 2. 状态机与全局变量 =================
current_state = 1

# 通用追踪变量
prev_landmarks = None
timer_start = None

# CPR追踪变量
y_history = deque(maxlen=SMOOTH_WINDOW)
smooth_y, prev_smooth_y = None, None
cpr_count = 0
last_cpr_stage = "IDLE"
last_press_time = 0
cpr_first_press_time = None
cpr_last_press_time = None
cpr_frequency = 0

# 新增：警告消息变量 (用于状态3按压次数不足提示)
warning_msg = ""
warning_time = 0

# 新增：人工呼吸状态变量
total_breath_count = 0
is_breathing = False
breath_counted = False
last_breath_time = 0

print("系统启动，进入状态 1: 检测颈动脉触摸...")

# ================= 3. 主循环 =================
while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    h, w, _ = frame.shape
    timestamp = int(cap.get(cv2.CAP_PROP_POS_MSEC))
    current_time = time.time()

    # --- 运行 YOLO 检测 ---
    res_hand = model_hand.predict(frame, verbose=False)[0]
    res_body = model_body.predict(frame, verbose=False)[0]
    res_head = model_head.predict(frame, verbose=False)[0]

    boxes_hand = res_hand.boxes.data.cpu().numpy() if len(res_hand.boxes) else []
    boxes_body = res_body.boxes.data.cpu().numpy() if len(res_body.boxes) else []
    boxes_head = res_head.boxes.data.cpu().numpy() if len(res_head.boxes) else []

    # 绘制 YOLO 框
    for box in boxes_hand:
        x1, y1, x2, y2, conf, cls = box
        label = "hand1" if int(cls) == 0 else "hand2"
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255, 100, 0), 2)
        cv2.putText(frame, label, (int(x1), int(y1) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 100, 0), 1)

    for box in boxes_body:
        x1, y1, x2, y2, conf, cls = box
        label = {0: 'dummy_head', 1: 'dummy_body', 2: 'nose'}.get(int(cls), 'unknown')
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 2)
        cv2.putText(frame, label, (int(x1), int(y1) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    # for box in boxes_head:
    #     x1, y1, x2, y2, conf, cls = box
    #     cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 255), 2)
    #     cv2.putText(frame, "doc_head", (int(x1), int(y1) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)

    # --- 运行 MediaPipe 检测 ---
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    mp_result = landmarker.detect_for_video(mp_image, timestamp)

    mp_landmarks = []
    if mp_result.hand_landmarks:
        hand = mp_result.hand_landmarks[0]
        mp_landmarks = np.array([[lm.x, lm.y] for lm in hand])
        for lm in mp_landmarks:
            cv2.circle(frame, (int(lm[0] * w), int(lm[1] * h)), 3, (0, 255, 0), -1)

    # ================= 状态机逻辑 =================
    state_msg = ""
    ui_color = (255, 255, 255)

    # ---------------- 状态 1: 触摸颈动脉 ----------------
    if current_state == 1:
        state_msg = "[STATE 1] Checking Carotid Artery"
        if len(mp_landmarks) > 0:
            index_tip, middle_tip = mp_landmarks[8], mp_landmarks[12]
            dist = np.linalg.norm(index_tip - middle_tip)

            if dist < FINGER_DISTANCE_THRESHOLD:
                if prev_landmarks is not None:
                    movement = np.mean(np.linalg.norm(mp_landmarks - prev_landmarks, axis=1))
                    if movement < STABILITY_THRESHOLD:
                        if timer_start is None: timer_start = current_time
                        elapsed = current_time - timer_start
                        state_msg += f" - Holding ({elapsed:.1f}s)"

                        if elapsed > HOLD_TIME_CAROTID:
                            print("状态 1 完成 -> 进入状态 2")
                            current_state = 2
                            timer_start = None
                    else:
                        timer_start = None
            else:
                timer_start = None
            prev_landmarks = mp_landmarks

    # ---------------- 状态 2: 等待按压 hand2 ----------------
    elif current_state == 2:
        state_msg = "[STATE 2] Waiting for CPR Position"
        hand2_box = next((b for b in boxes_hand if int(b[5]) == 1), None)
        dummy_body = next((b for b in boxes_body if int(b[5]) == 1), None)

        if hand2_box is not None and dummy_body is not None:
            center_x = (hand2_box[0] + hand2_box[2]) / 2
            center_y = (hand2_box[1] + hand2_box[3]) / 2

            if is_point_in_box((center_x, center_y), dummy_body):
                if timer_start is None: timer_start = current_time
                elapsed = current_time - timer_start
                state_msg += f" - Ready ({elapsed:.1f}s)"

                if elapsed > HOLD_TIME_HAND2:
                    print("状态 2 完成 -> 进入状态 3 (开始按压)")
                    current_state = 3
                    timer_start = None
                    cpr_count = 0
                    cpr_first_press_time = None
                    y_history.clear()
            else:
                timer_start = None
        else:
            timer_start = None

    # ---------------- 状态 3: CPR 按压 ----------------
    elif current_state == 3:
        state_msg = f"[STATE 3] CPR Compressions: {cpr_count}"
        ui_color = (0, 255, 255)

        if len(mp_landmarks) > 0:
            palm_y = (mp_landmarks[0][1] + mp_landmarks[9][1]) / 2

            smooth_y = palm_y if smooth_y is None else EMA_ALPHA * palm_y + (1 - EMA_ALPHA) * smooth_y
            y_history.append(smooth_y)

            if prev_smooth_y is not None:
                delta_y = smooth_y - prev_smooth_y
                current_cpr_stage = last_cpr_stage

                if delta_y > MOVEMENT_THRESHOLD:
                    current_cpr_stage = "PRESSING"
                elif delta_y < -MOVEMENT_THRESHOLD:
                    current_cpr_stage = "RELEASING"

                # 计数逻辑
                if last_cpr_stage == "PRESSING" and current_cpr_stage == "RELEASING":
                    if current_time - last_press_time > MIN_PRESS_INTERVAL:
                        cpr_count += 1
                        last_press_time = current_time
                        cpr_last_press_time = current_time
                        if cpr_first_press_time is None:
                            cpr_first_press_time = current_time

                if abs(delta_y) > MOVEMENT_THRESHOLD:
                    last_cpr_stage = current_cpr_stage

            prev_smooth_y = smooth_y

        # ================== 优化点 2：按压少于5次不跳转 ==================
        if last_press_time > 0 and (current_time - last_press_time > CPR_TIMEOUT):
            if cpr_count < 5:
                # 按压次数不足，触发警告并停留在状态 3
                print(f"【警告】按压中断！当前按压仅 {cpr_count} 次 (<5次)，请继续按压！")
                warning_msg = f"KEEP PRESSING! Count: {cpr_count} < 5"
                warning_time = current_time
                last_press_time = 0  # 重置判定时间，挂起超时检测，等待下一次按压
            else:
                # 按压次数达标，正常结算并跳转
                if cpr_count > 0 and cpr_last_press_time != cpr_first_press_time:
                    time_taken = cpr_last_press_time - cpr_first_press_time
                    if time_taken > 0:
                        cpr_frequency = (cpr_count / time_taken) * 60
                    print(f"按压结束！总数: {cpr_count}, 频率: {cpr_frequency:.1f} 次/分")

                print("状态 3 完成 -> 进入状态 4")
                current_state = 4
                timer_start = None
                prev_landmarks = None

    # ---------------- 状态 4: 清理呼吸道/捏鼻翼 ----------------
    elif current_state == 4:
        state_msg = f"[STATE 4] Airway/Nose Pinch (Freq: {cpr_frequency:.1f})"

        nose_box = next((b for b in boxes_body if int(b[5]) == 2), None)

        if nose_box is not None and len(boxes_hand) > 0:
            is_touching = False
            for hand_box in boxes_hand:
                if check_overlap(hand_box, nose_box):
                    is_touching = True
                    break

            if is_touching:
                if timer_start is None:
                    timer_start = current_time

                elapsed = current_time - timer_start
                state_msg += f" -> OVERLAP ({elapsed:.1f}/{HOLD_TIME_NOSE}s)"
                ui_color = (0, 255, 255)

                if elapsed > HOLD_TIME_NOSE:
                    print("=== 状态 4 完成 -> 进入状态 5 ===")
                    current_state = 5
                    timer_start = None
            else:
                timer_start = None
        else:
            timer_start = None

    # ---------------- 状态 5: 人工呼吸 ----------------
    elif current_state == 5:
        # ================== 优化点 1：人工呼吸持续统计次数 ==================
        state_msg = f"[STATE 5] Artificial Respiration (Breaths: {total_breath_count})"

        doc_head = next((b for b in boxes_head if int(b[5]) == 0), None)
        dummy_head = next((b for b in boxes_body if int(b[5]) == 0), None)

        if doc_head is not None and dummy_head is not None:
            iou = compute_iou(doc_head, dummy_head)
            cv2.putText(frame, f"Head IoU: {iou:.3f}", (20, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 100, 100), 2)

            if iou > 0.05:
                # 刚开始重叠，启动呼吸计时
                if not is_breathing:
                    timer_start = current_time
                    is_breathing = True

                elapsed = current_time - timer_start
                state_msg += f" -> BREATHING ({elapsed:.1f}/{HOLD_TIME_BREATH}s)"
                ui_color = (0, 150, 255)

                # 满足单次呼吸时长，且该次还没被统计过
                if elapsed > HOLD_TIME_BREATH and not breath_counted:
                    total_breath_count += 1
                    breath_counted = True
                    print(f"=== 成功记录1次人工呼吸！累计: {total_breath_count} 次 ===")

                # 更新最后有效吹气时间
                last_breath_time = current_time
            else:
                # 头部离开，重置本次吹气标记，等待下一次吹气
                is_breathing = False
                breath_counted = False
        else:
            is_breathing = False
            breath_counted = False

        # 核心跳转逻辑：如果医生头部离开假人满 BREATH_TIMEOUT (3秒)，判定整个吹气环节结束
        if last_breath_time > 0 and (current_time - last_breath_time > BREATH_TIMEOUT):
            print("=== 人工呼吸环节结束 -> 循环回到状态 2 (准备下一轮按压) ===")
            current_state = 2
            last_breath_time = 0  # 重置时间，防止下次误触发
            is_breathing = False
            breath_counted = False
            timer_start = None

    # ================= 渲染顶部 UI 和 警告 =================
    cv2.rectangle(frame, (0, 0), (w, 60), (0, 0, 0), -1)
    cv2.putText(frame, state_msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, ui_color, 2)

    # 显示上一轮的统计信息
    if current_state > 3:
        cv2.putText(frame, f"Last CPR: {cpr_count} presses, {cpr_frequency:.1f} bpm",
                    (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # 全局显示累计人工呼吸次数
    cv2.putText(frame, f"Total Breaths: {total_breath_count}",
                (w - 250, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 150, 255), 2)

    # 渲染状态 3 的次数不足警告文本 (持续显示 3 秒钟)
    if warning_msg and (current_time - warning_time < 3.0):
        # 将警告文字居中放大显示
        cv2.putText(frame, warning_msg, (w // 2 - 300, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 4)

    # 缩放显示
    display = cv2.resize(frame, (1280, 720)) if w > 1280 else frame
    cv2.imshow("CPR AI Assessment", display)

    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
landmarker.close()