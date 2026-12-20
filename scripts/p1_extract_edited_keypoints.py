"""p1: 컷편집 영상에서 프레임별 골격 좌표를 추출합니다.

입력: 선정 JSON의 영상, 또는 --video로 지정한 새 영상 한 개
출력: CSV(사람이 확인), NPZ(다음 단계가 읽음), JSON(설정/품질), 확인 이미지
중요: 정답 라벨 연결은 p2에서 합니다. p1은 학습하거나 영상을 자르지 않습니다.
"""
import argparse
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from pipeline_common import ROOT, file_hash, read_json, save_csv, save_json


def make_review_tile(frame, image_points, visibility, frame_index):
    """작은 확인 이미지에서도 읽히도록 축소한 뒤 굵은 녹색 골격을 그립니다."""
    scale = min(216 / frame.shape[1], 384 / frame.shape[0])
    resized = cv2.resize(frame, None, fx=scale, fy=scale)
    height, width = resized.shape[:2]
    # thickness는 정수만 받으므로 2배 크기에서 5픽셀로 그리고 절반으로 줄입니다.
    # 최종 출력 기준 목표 굵기는 2.5픽셀입니다. 경계는 안티앨리어싱으로 표현됩니다.
    draw_width, draw_height = width * 2, height * 2
    drawing = cv2.resize(frame, (draw_width, draw_height), interpolation=cv2.INTER_AREA)

    # OpenCV 색상은 RGB가 아닌 BGR 순서입니다. (0, 230, 0)은 선명한 녹색입니다.
    # 추정 좌표나 신뢰도를 바꾸는 것이 아니라, 확인용 그림의 모양만 바꿉니다.
    pixels = {}
    for joint, (point, confidence) in enumerate(zip(image_points, visibility)):
        if np.isfinite(point).all() and confidence >= 0.5:
            x, y = float(point[0]), float(point[1])
            if 0 <= x <= 1 and 0 <= y <= 1:
                pixels[joint] = (min(int(x * draw_width), draw_width - 1),
                                 min(int(y * draw_height), draw_height - 1))

    # 먼저 검은 테두리, 그 위에 녹색 선: 흰 옷과 밝은 배경에서도 잘 보입니다.
    # 검은 테두리는 최종 5픽셀, 녹색 선은 최종 2.5픽셀로 맞춥니다.
    for color, thickness in [((0, 0, 0), 10), ((0, 230, 0), 5)]:
        for start, end in mp.solutions.pose.POSE_CONNECTIONS:
            if start in pixels and end in pixels:
                cv2.line(drawing, pixels[start], pixels[end], color, thickness, cv2.LINE_AA)
    for point in pixels.values():
        cv2.circle(drawing, point, 8, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(drawing, point, 4, (0, 255, 255), -1, cv2.LINE_AA)
    resized = cv2.resize(drawing, (width, height), interpolation=cv2.INTER_AREA)

    tile = np.full((416, 216, 3), 255, dtype=np.uint8)
    x, y = (216 - width) // 2, 32 + (384 - height) // 2
    tile[y:y + height, x:x + width] = resized
    cv2.putText(tile, f'frame {frame_index}', (5, 22),
                cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 1)
    return tile


def refresh_review(video_path, output_dir):
    """이미 저장된 영상 좌표로 JPG만 재생성합니다. MediaPipe 추출은 호출하지 않습니다."""
    pose_path = output_dir / (video_path.stem + '.npz')
    record_path = output_dir / (video_path.stem + '.json')
    if not pose_path.is_file() or not record_path.is_file():
        raise FileNotFoundError('저장된 p1의 NPZ·JSON이 필요합니다. 먼저 추출 완료 여부를 확인하세요.')
    record = read_json(record_path)
    if file_hash(video_path) != record['fingerprint']['video_sha256']:
        raise ValueError('영상이 추출 당시와 다릅니다. 기존 좌표를 다른 영상에 그리지 않습니다.')
    with np.load(pose_path, allow_pickle=False) as data:
        image_points = data['image_landmarks']
        visibility = data['visibility']
    wanted = set(np.linspace(0, len(image_points) - 1, min(5, len(image_points)), dtype=int).tolist())
    previews = []
    cap = cv2.VideoCapture(str(video_path))
    try:
        index = 0
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            if index in wanted:
                previews.append(make_review_tile(frame, image_points[index], visibility[index], index))
            index += 1
            if index > max(wanted):
                break
    finally:
        cap.release()
    if len(previews) != len(wanted):
        raise RuntimeError('확인용 프레임을 모두 읽지 못했습니다. 기존 JPG는 유지합니다.')
    path = output_dir / (video_path.stem + '_review.jpg')
    ok, encoded = cv2.imencode('.jpg', np.hstack(previews), [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise RuntimeError('JPG 변환에 실패했습니다.')
    encoded.tofile(str(path))
    print(f'JPG만 갱신했습니다: {path}\n좌표 CSV·NPZ·JSON은 변경하지 않았습니다.')


def extract_one(video_path, output_dir):
    # 1. 검출 설정입니다. 기존 수업 예제와 같은 MediaPipe Pose를 사용합니다.
    # confidence는 모델의 검출/추적 기준이며, 실제 관절 위치의 정확도 점수는 아닙니다.
    settings = dict(static_image_mode=False, model_complexity=2, smooth_landmarks=True,
                    enable_segmentation=False, min_detection_confidence=0.5,
                    min_tracking_confidence=0.5)
    stem = video_path.stem
    record_path = output_dir / (stem + '.json')
    fingerprint = dict(video_sha256=file_hash(video_path), settings=settings,
                       mediapipe=mp.__version__, schema_version=2)
    if record_path.exists():
        record = read_json(record_path)
        files = [output_dir / (stem + suffix) for suffix in ('.npz', '.csv', '_review.jpg')]
        if record['fingerprint'] == fingerprint and all(p.is_file() for p in files):
            print(f'이미 완료된 동일 입력은 건너뜁니다: {video_path.name}', flush=True)
            return record['quality']
        raise FileExistsError('이름이 같은 다른 추출 결과가 있습니다. 덮어쓰지 않습니다.')
    if any((output_dir / (stem + suffix)).exists() for suffix in ('.npz', '.csv', '_review.jpg')):
        raise FileExistsError('미완료 결과가 있습니다. 상태를 확인한 뒤 다른 출력 폴더를 사용하세요.')

    # 2. 실제 영상의 크기, FPS, 전체 프레임 수를 읽습니다.
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f'영상을 열 수 없습니다: {video_path}')
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not np.isclose(fps, 30) or count < 1:
        cap.release()
        raise ValueError('현재 데이터와 같은 30 FPS의 유효한 영상이 필요합니다.')

    # 3. 한 프레임에 관절 33개, 관절마다 x/y/z 좌표 3개가 있습니다.
    # 검출 실패는 NaN으로 남깁니다. 실패 프레임을 삭제하면 마커 시간과 어긋납니다.
    world = np.full((count, 33, 3), np.nan, dtype=np.float32)
    image_points = np.full_like(world, np.nan)
    visibility = np.full((count, 33), np.nan, dtype=np.float32)
    detected = np.zeros(count, dtype=bool)
    sample_frames = set(np.linspace(0, count - 1, min(5, count), dtype=int).tolist())
    previews = []
    frame_index = 0
    try:
        # 영상마다 추적기를 새로 만들어 이전 영상의 추적 상태가 섞이지 않게 합니다.
        with mp.solutions.pose.Pose(**settings) as pose:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_index >= count:
                    raise RuntimeError('영상 메타데이터보다 많은 프레임이 읽혔습니다.')
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                result = pose.process(rgb)
                if result.pose_world_landmarks and result.pose_landmarks:
                    detected[frame_index] = True
                    # world: 추정 3D 좌표. 기존 코드/Viser와 맞추기 위해 y 부호를 바꿉니다.
                    world[frame_index] = [[p.x, -p.y, p.z]
                                          for p in result.pose_world_landmarks.landmark]
                    # image: 원본 영상 위에 그릴 수 있는 정규화된 영상 좌표입니다.
                    image_points[frame_index] = [[p.x, p.y, p.z]
                                                 for p in result.pose_landmarks.landmark]
                    visibility[frame_index] = [p.visibility
                                               for p in result.pose_world_landmarks.landmark]
                if frame_index in sample_frames:
                    previews.append(make_review_tile(frame, image_points[frame_index],
                                                     visibility[frame_index], frame_index))
                frame_index += 1
                if frame_index % 60 == 0:
                    print(f'{video_path.name}: {frame_index}/{count}', flush=True)
    finally:
        cap.release()
    if frame_index != count:
        raise RuntimeError(f'{count}장 중 {frame_index}장만 읽었습니다. 완료 결과로 저장하지 않습니다.')

    # 4. p2가 읽을 배열을 저장합니다. 이 파일에는 아직 동작 정답이 없습니다.
    np.savez_compressed(output_dir / (stem + '.npz'), world_landmarks=world,
                        image_landmarks=image_points, visibility=visibility, detected=detected,
                        frame=np.arange(count), time_seconds=np.arange(count) / fps,
                        fps=np.array(fps), source_video=np.array(video_path.name))
    fields = ['frame', 'time_seconds', 'detected']
    fields += [f'j{j}_{axis}' for j in range(33) for axis in ('x', 'y', 'z', 'visibility')]
    import csv
    with (output_dir / (stem + '.csv')).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for i in range(count):
            values = np.column_stack([world[i], visibility[i]]).ravel()
            writer.writerow([i, f'{i / fps:.6f}', int(detected[i])]
                            + [float(v) if np.isfinite(v) else '' for v in values])
    cv2.imencode('.jpg', np.hstack(previews), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(
        str(output_dir / (stem + '_review.jpg')))
    quality = dict(video=video_path.name, frames=count, detected_frames=int(detected.sum()),
                   detection_rate=float(detected.mean()), missing_frames=np.flatnonzero(~detected).tolist())
    save_json(record_path, dict(fingerprint=fingerprint, quality=quality,
              note='검출률은 정확도나 인물 추적 안정성을 보장하지 않습니다. 확인 이미지와 Viser로 점검하세요.'))
    print(f"DONE: {video_path.name}, {detected.sum()}/{count}프레임 검출", flush=True)
    return quality


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--video-prefix', help='예: 01이면 선정 영상 중 01번만 추출')
    group.add_argument('--video', type=Path, help='최종 테스트용 새 영상 한 개. 학습 목록에는 추가하지 않음')
    parser.add_argument('--output', type=Path, help='미지정 시 학습/테스트용 기본 폴더 사용')
    parser.add_argument('--review-only', action='store_true',
                        help='이미 저장한 좌표로 확인 JPG만 다시 그리기. 추출·학습은 하지 않음')
    args = parser.parse_args()
    if args.video:
        videos = [args.video.resolve()]
        default_output = ROOT / 'data/processed/test_pose'
    else:
        selection = read_json(ROOT / 'data/annotations/dataset_selection.json')
        videos = [ROOT / 'data/raw_videos' / name for name in selection['included_videos']
                  if not args.video_prefix or name.startswith(args.video_prefix)]
        default_output = ROOT / 'data/processed/pose_v1'
    if not videos or any(not p.is_file() for p in videos):
        raise FileNotFoundError('처리할 영상이 없거나 파일 경로가 맞지 않습니다.')
    output = args.output or default_output
    if args.review_only:
        # 이 분기는 extract_one을 호출하지 않으므로 골격 추출을 반복하지 않습니다.
        for video in videos:
            refresh_review(video, output)
        return
    output.mkdir(parents=True, exist_ok=True)
    records = [extract_one(video, output) for video in videos]
    report_name = 'quality_summary' + ('_' + args.video_prefix if args.video_prefix else '') + '.csv'
    save_csv(output / report_name, records)
    print('다음: _review.jpg와 check_skeleton_viser.py로 골격을 확인하세요. p2는 별도 실행입니다.')


if __name__ == '__main__':
    main()
