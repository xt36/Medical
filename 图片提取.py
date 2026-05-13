import argparse
from pathlib import Path

import cv2


DEFAULT_DATA_DIR = Path("data")
DEFAULT_OUTPUT_DIR = Path("images")
DEFAULT_FRAME_COUNT = 4
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".wmv"}


def parse_args():
    parser = argparse.ArgumentParser(description="从 data 目录下的视频中分别抽取图片帧。")
    parser.add_argument(
        "--data-dir",
        default=str(DEFAULT_DATA_DIR),
        help=f"视频根目录，默认：{DEFAULT_DATA_DIR}",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help=f"图片输出目录，默认：{DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=DEFAULT_FRAME_COUNT,
        help=f"每个视频抽取帧数，默认：{DEFAULT_FRAME_COUNT}",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="重新抽取并覆盖已存在的目标帧。",
    )
    return parser.parse_args()


def find_videos(data_dir):
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"视频目录不存在：{data_dir}")

    videos = [
        path
        for path in data_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES
    ]
    return sorted(videos)


def get_sample_indices(total_frames, sample_count):
    if total_frames <= 0:
        raise ValueError("无法获取视频总帧数")

    sample_count = max(1, min(sample_count, total_frames))

    if sample_count == 1:
        return [total_frames // 2]

    start = int(total_frames * 0.10)
    end = int(total_frames * 0.90)

    if end <= start:
        start = 0
        end = total_frames - 1

    step = (end - start) / (sample_count - 1)
    return [
        max(0, min(total_frames - 1, round(start + i * step)))
        for i in range(sample_count)
    ]


def target_image_paths(video_path, output_dir, frame_count):
    frame_dir = Path(output_dir) / Path(video_path).stem
    image_paths = [
        frame_dir / f"frame_{index:04d}.jpg"
        for index in range(1, frame_count + 1)
    ]
    return frame_dir, image_paths


def extract_video_frames(video_path, output_dir, frame_count, overwrite=False):
    video_path = Path(video_path)
    frame_dir, image_paths = target_image_paths(video_path, output_dir, frame_count)

    if not overwrite and all(path.exists() for path in image_paths):
        return {
            "video": video_path,
            "frame_dir": frame_dir,
            "saved": len(image_paths),
            "status": "skipped",
            "message": "目标图片已存在，跳过抽取",
        }

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {
            "video": video_path,
            "frame_dir": frame_dir,
            "saved": 0,
            "status": "failed",
            "message": "无法打开视频",
        }

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    try:
        indices = get_sample_indices(total_frames, frame_count)
    except ValueError as exc:
        cap.release()
        return {
            "video": video_path,
            "frame_dir": frame_dir,
            "saved": 0,
            "status": "failed",
            "message": str(exc),
        }

    frame_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    for image_path, frame_index in zip(image_paths, indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        success, frame = cap.read()

        if not success:
            print(f"警告：{video_path} 读取第 {frame_index} 帧失败。")
            continue

        if cv2.imwrite(str(image_path), frame):
            saved += 1
        else:
            print(f"警告：保存失败：{image_path}")

    cap.release()

    if saved == 0:
        status = "failed"
        message = "没有成功保存任何图片"
    else:
        status = "ok"
        message = f"已保存 {saved} 张图片"

    return {
        "video": video_path,
        "frame_dir": frame_dir,
        "saved": saved,
        "status": status,
        "message": message,
    }


def main():
    args = parse_args()

    try:
        videos = find_videos(args.data_dir)
    except FileNotFoundError as exc:
        print(f"错误：{exc}")
        return 1

    if not videos:
        print(f"错误：未在 {args.data_dir} 下找到视频文件。")
        return 1

    print(f"找到 {len(videos)} 个视频，每个视频抽取 {args.frames} 帧。")
    print("=" * 60)

    failed_count = 0
    for video_path in videos:
        result = extract_video_frames(
            video_path=video_path,
            output_dir=args.output_dir,
            frame_count=args.frames,
            overwrite=args.overwrite,
        )

        if result["status"] == "failed":
            failed_count += 1

        print(f"视频：{result['video']}")
        print(f"目录：{result['frame_dir']}")
        print(f"结果：{result['message']}")
        print("-" * 60)

    if failed_count:
        print(f"完成，但有 {failed_count} 个视频抽帧失败。")
        return 1

    print("全部视频处理完成。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
