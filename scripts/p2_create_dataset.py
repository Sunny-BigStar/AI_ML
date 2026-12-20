"""p2: p1의 골격 좌표에 마커 정답을 연결해 학습 데이터를 저장합니다.

입력: data/processed/pose_v1/*.npz + data/annotations/action_segments.csv
출력: data/dataset/<실험 이름>/dataset.npz, config.json, report.json
학습은 하지 않습니다. 모델의 가중치는 p3에서 처음 학습합니다.
"""
import argparse
from pathlib import Path

import numpy as np

from pipeline_common import (ROOT, check_config, file_hash, labels_from_segments,
                             make_windows, normalize_pose, read_csv, read_json, save_json)


def create_dataset(config_path):
    # 1. 먼저 실험 설정을 읽습니다. 15프레임은 파일에 들어 있는 초기 제안일 뿐입니다.
    config = read_json(config_path)
    check_config(config)
    output = ROOT / "data/dataset" / config["name"]
    if output.exists():
        raise FileExistsError(f"기존 데이터셋은 보존합니다. 새 실험 이름을 사용하세요: {output}")

    selection_path = ROOT / "data/annotations/dataset_selection.json"
    annotations_path = ROOT / "data/annotations/action_segments.csv"
    selection = read_json(selection_path)
    videos = selection["included_videos"]
    annotations = read_csv(annotations_path)
    if len(set(videos)) != len(videos) or {r["video"] for r in annotations} != set(videos):
        raise ValueError("선정 영상과 정답 CSV의 영상 목록이 다릅니다.")

    inputs, targets, groups, frame_numbers, stable_flags = [], [], [], [], []
    reports, source_hashes = [], []
    for video_id, video_name in enumerate(videos):
        # 2. p1이 만든 파일을 읽습니다. 파일이 없으면 p1을 먼저 실행해야 합니다.
        pose_path = ROOT / "data/processed/pose_v1" / (Path(video_name).stem + ".npz")
        if not pose_path.is_file():
            raise FileNotFoundError(f"p1 결과가 없습니다: {pose_path}")
        with np.load(pose_path, allow_pickle=False) as pose:
            points = pose["world_landmarks"].copy()
            detected = pose["detected"].copy()
            frames = pose["frame"].copy()
            fps = float(pose["fps"])
        if fps != 30 or not np.array_equal(frames, np.arange(len(points))):
            raise ValueError("p1 결과의 FPS 또는 프레임 번호가 맞지 않습니다.")
        if points.shape[1:] != (33, 3) or detected.shape != (len(points),):
            raise ValueError("골격 배열 크기가 맞지 않습니다.")

        # 3. 이 단계에서 정답 y를 붙입니다. action_1~5를 숫자 0~4로 바꿉니다.
        segments = [r for r in annotations if r["video"] == video_name]
        frame_labels = labels_from_segments(segments, len(points))

        # 4. 좌표 보정 후 입력 X를 만듭니다. p4도 반드시 같은 보정을 사용합니다.
        points = normalize_pose(points, config["normalization"])
        x, centers = make_windows(points, detected, config["window_frames"], config["stride_frames"])
        y = frame_labels[centers]
        if len(y) == 0 or np.any(np.bincount(y, minlength=5) == 0):
            raise ValueError(f"{video_name}: 입력 길이·결측 때문에 표본이 없는 동작이 있습니다.")

        # 5. 같은 영상의 비슷한 프레임들이 학습/검증에 섞이지 않게 영상 ID도 저장합니다.
        inputs.append(x)
        targets.append(y)
        groups.append(np.full(len(y), video_id, dtype=np.int64))
        frame_numbers.append(centers)
        boundaries = [int(r["end_frame_exclusive"]) for r in segments if r["label"] != "action_5"]
        stable = np.array([all(abs(int(c) - b) > config["boundary_radius_frames"]
                               for b in boundaries) for c in centers])
        stable_flags.append(stable)
        reports.append({"video": video_name, "total_frames": len(points),
                        "usable_samples": len(y), "coverage": len(y) / len(points),
                        "class_counts": np.bincount(y, minlength=5).tolist()})
        source_hashes.append({"video": video_name, "pose_sha256": file_hash(pose_path)})
        print(f"{video_name}: 입력 {len(y)}개, 동작별 {reports[-1]['class_counts']}", flush=True)

    # 6. 모든 검사를 통과한 뒤 별도 폴더에 저장합니다. 원본 영상/골격은 바꾸지 않습니다.
    output.mkdir(parents=True)
    np.savez_compressed(output / "dataset.npz", X=np.concatenate(inputs), y=np.concatenate(targets),
                        groups=np.concatenate(groups), frames=np.concatenate(frame_numbers),
                        stable=np.concatenate(stable_flags), video_names=np.asarray(videos))
    save_json(output / "config.json", config)
    save_json(output / "report.json", {"videos": reports, "sources": source_hashes,
        "annotations_sha256": file_hash(annotations_path), "selection_sha256": file_hash(selection_path),
        "center_delay_seconds": (config["window_frames"] // 2) / 30,
        "note": "입력 길이 비교 시 공통 평가 프레임을 별도로 확인해야 합니다."})
    print(f"p2 완료: {output}\n여기서는 학습하지 않았습니다. 다음 단계는 p3입니다.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="사용자가 선택한 실험 설정 JSON")
    create_dataset(parser.parse_args().config)
