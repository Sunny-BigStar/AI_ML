"""CNN 실험의 구조, 입력 검증, 이미지 변환. MLP 코드는 변경하지 않습니다."""
from pathlib import Path

import cv2
import numpy as np

from pipeline_common import ROOT, CLASS_NAMES, file_hash, read_csv, read_json


REFERENCE_KEYS = ("window_frames", "stride_frames", "label_position", "normalization",
                  "boundary_radius_frames", "missing_policy")


def read_config(path):
    config = read_json(path)
    if config.get("model_type") not in {"cnn1d", "cnn2d"}:
        raise ValueError("model_type은 cnn1d 또는 cnn2d여야 합니다.")
    if config["name"] in {"", ".", ".."} or Path(config["name"]).name != config["name"]:
        raise ValueError("name에는 실험 폴더 이름만 지정하세요.")
    positive = list(config["conv_channels"]) + [config["hidden_size"], config["kernel_size"],
                                              config["batch_size"], config["epochs"]]
    if not config["conv_channels"] or any(type(n) is not int or n < 1 for n in positive):
        raise ValueError("층별 필터 수, 은닉 뉴런, 커널, 배치, 에포크는 양의 정수여야 합니다.")
    if config["model_type"] == "cnn2d" and config["kernel_size"] % 2 != 1:
        raise ValueError("현재 CNN2D는 홀수 커널을 사용하세요.")
    if config["activation"] not in {"relu", "tanh"} or not 0 <= config["dropout"] < 1:
        raise ValueError("활성화는 relu/tanh, dropout은 0 이상 1 미만입니다.")
    if config["learning_rate"] <= 0 or config["optimizer"] != "adam":
        raise ValueError("현재 비교는 양의 학습률과 Adam을 사용합니다.")
    if config["loss_function"] not in {"softmax_manual_cross_entropy", "cross_entropy"}:
        raise ValueError("지원하지 않는 손실 함수입니다.")
    if (config["device"], config["evaluation"]) != ("cpu", "fixed_holdout"):
        raise ValueError("현재 비교는 CPU·고정 영상 분할을 사용합니다.")
    stopping = config.get("early_stopping")
    if stopping is not None:
        if (not isinstance(stopping, dict)
                or type(stopping.get("patience")) is not int or stopping["patience"] < 1
                or stopping.get("monitor") != "val_loss"
                or type(stopping.get("min_delta", 0.0)) not in (int, float)
                or not np.isfinite(stopping.get("min_delta", 0.0))
                or stopping.get("min_delta", 0.0) < 0):
            raise ValueError("early_stopping은 monitor=val_loss, 양의 정수 patience, 0 이상 min_delta를 사용하세요.")
        if config["checkpoint_selection"] != "best_val_loss":
            raise ValueError("얼리 스토핑은 checkpoint_selection=best_val_loss를 사용하세요.")
    elif config["checkpoint_selection"] != "last_epoch":
        raise ValueError("얼리 스토핑을 사용하지 않으면 checkpoint_selection=last_epoch를 사용하세요.")
    if config["validation_videos"] != ["01_NEON_카메라무빙.mp4", "02_NEON_거울모드_어린이.mp4"]:
        raise ValueError("MLP와 같은 01·02번 검증 영상을 유지하세요.")
    if len(config["seeds"]) != 1 or type(config["seeds"][0]) is not int or config["seeds"][0] < 0:
        raise ValueError("seeds에는 0 이상의 시드 한 개를 지정하세요.")
    reference = config["reference_input"]
    if (type(reference["window_frames"]) is not int or reference["window_frames"] < 1
            or reference["window_frames"] % 2 != 1 or reference["stride_frames"] < 1
            or reference["label_position"] != "center"):
        raise ValueError("양의 홀수 입력 길이·양의 이동 간격·중심 라벨을 사용하세요.")
    if config["model_type"] == "cnn2d":
        if (type(config["image_size"]) is not int or type(config["spatial_pool_size"]) is not int
                or config["image_size"] < 2 ** len(config["conv_channels"])
                or not 1 <= config["spatial_pool_size"] <= config["image_size"] // 2 ** len(config["conv_channels"])):
            raise ValueError("이미지/풀링 크기가 합성곱 블록 수에 비해 너무 작거나 큽니다.")
        if (config["image_resize"], config["image_scaling"]) != ("letterbox", "divide_by_255"):
            raise ValueError("현재 이미지 입력은 비율 유지 여백 채움·255 나누기를 사용합니다.")
    return config


def load_reference(folder, config):
    folder = Path(folder)
    prepared = read_json(folder / "config.json")
    if any(prepared[k] != config["reference_input"][k] for k in REFERENCE_KEYS):
        raise ValueError("MLP 기준 데이터셋의 입력 설정과 다릅니다. 맞는 --dataset을 지정하세요.")
    report = read_json(folder / "report.json")
    for name, key in [("action_segments.csv", "annotations_sha256"),
                      ("dataset_selection.json", "selection_sha256")]:
        if file_hash(ROOT / "data/annotations" / name) != report[key]:
            raise ValueError("p2 이후 정답이나 영상 선정이 바뀌었습니다. 기준 데이터셋을 확인하세요.")
    with np.load(folder / "dataset.npz", allow_pickle=False) as saved:
        data = {key: saved[key].copy() for key in saved.files}
    count = len(data["y"])
    if (data["X"].shape != (count, prepared["window_frames"], 99)
            or not count or not np.isfinite(data["X"]).all()
            or not np.isin(data["y"], range(5)).all()):
        raise ValueError("기준 골격 데이터의 크기·좌표·정답이 맞지 않습니다.")
    if any(data[k].shape != (count,) for k in ["groups", "frames", "stable"]):
        raise ValueError("표본별 영상 ID·프레임·경계 정보 길이가 다릅니다.")
    if len(set(zip(data["groups"].tolist(), data["frames"].tolist()))) != count:
        raise ValueError("기준 데이터에 같은 영상/프레임의 중복 표본이 있습니다.")
    if not np.isin(data["groups"], range(len(data["video_names"]))).all():
        raise ValueError("영상 ID가 영상 이름 목록 범위를 벗어났습니다.")
    return data, report


def verify_mlp_comparison(folder, data, config, validation_indices):
    """MLP가 실제로 검증했던 영상/프레임/정답과 같은지 확인합니다."""
    run = ROOT / "runs" / config["mlp_reference_run"]
    plan = read_json(run / "experiment_plan.json")
    if plan["dataset_sha256"] != file_hash(Path(folder) / "dataset.npz"):
        raise ValueError("지정한 MLP와 CNN의 기준 데이터셋 해시가 다릅니다.")
    names = data["video_names"].tolist()
    expected = {(names[int(data["groups"][i])], int(data["frames"][i]), int(data["y"][i]))
                for i in validation_indices}
    rows = read_csv(run / "predictions.csv")
    actual = {(r["video"], int(r["frame"]), int(r["true"])) for r in rows}
    if expected != actual or len(rows) != len(validation_indices):
        raise ValueError("MLP와 CNN의 검증 프레임 또는 정답이 다릅니다.")
    summary = read_json(run / "summary.json")
    return {"run": config["mlp_reference_run"], "validation_frames": len(rows),
            "predictions_sha256": file_hash(run / "predictions.csv"),
            "accuracy": summary["metrics"]["accuracy"], "macro_f1": summary["metrics"]["macro_f1"]}


def build_cnn(config):
    # 모델 파일에는 state_dict만 저장하므로 이 함수로 같은 구조를 재구성합니다.
    from torch import nn

    class TimeToLast(nn.Module):
        def forward(self, inputs):
            return inputs.transpose(1, 2)  # [배치, 시간, 99] -> [배치, 99, 시간]

    activation = nn.ReLU if config["activation"] == "relu" else nn.Tanh
    temporal = config["model_type"] == "cnn1d"
    layers = [TimeToLast()] if temporal else []
    previous = 99 if temporal else 3
    kernel = config["kernel_size"]
    for channels in config["conv_channels"]:
        conv = nn.Conv1d if temporal else nn.Conv2d
        # CNN1D는 짝수 커널도 시간 길이를 유지합니다.
        # 커널 4의 same 패딩은 왼쪽 1칸, 오른쪽 2칸이며 홀수 커널은 기존과 같습니다.
        padding = "same" if temporal else kernel // 2
        layers.extend([conv(previous, channels, kernel, padding=padding), activation()])
        if not temporal:
            layers.append(nn.MaxPool2d(2))
        if config["dropout"]:
            layers.append(nn.Dropout(config["dropout"]))
        previous = channels
    if temporal:
        flattened = previous * config["reference_input"]["window_frames"]
    else:
        spatial = config["spatial_pool_size"]
        layers.append(nn.AdaptiveAvgPool2d((spatial, spatial)))
        flattened = previous * spatial * spatial
    layers.extend([nn.Flatten(), nn.Linear(flattened, config["hidden_size"]), activation()])
    if config["dropout"]:
        layers.append(nn.Dropout(config["dropout"]))
    layers.append(nn.Linear(config["hidden_size"], len(CLASS_NAMES)))
    if config["loss_function"] == "softmax_manual_cross_entropy":
        layers.append(nn.Softmax(dim=1))
    return nn.Sequential(*layers)


def prepare_batch(inputs, config):
    # CNN1D는 기존 hip_torso 좌표, CNN2D는 RGB 픽셀을 0~1로 변환합니다.
    return inputs.float() / 255 if config["model_type"] == "cnn2d" else inputs.float()


def letterbox_rgb(frame, size):
    """종횡비를 유지해 정사각형 안에 넣고 검은 여백을 추가합니다. CHW/RGB/uint8."""
    height, width = frame.shape[:2]
    scale = min(size / width, size / height)
    new_width, new_height = max(1, round(width * scale)), max(1, round(height * scale))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(frame, (new_width, new_height), interpolation=interpolation)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    left, top = (size - new_width) // 2, (size - new_height) // 2
    canvas[top:top + new_height, left:left + new_width] = resized
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).copy()


def extract_images(video_path, frame_numbers, size, expected_count=None):
    wanted = np.asarray(frame_numbers, dtype=np.int64)
    if wanted.ndim != 1 or not len(wanted) or wanted.min() < 0 or len(set(wanted.tolist())) != len(wanted):
        raise ValueError("추출할 원래 프레임 번호가 올바르지 않습니다.")
    positions = {int(frame): i for i, frame in enumerate(wanted)}
    images = np.empty((len(wanted), 3, size, size), dtype=np.uint8)
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise FileNotFoundError(f"영상을 열 수 없습니다: {video_path}")
        if abs(cap.get(cv2.CAP_PROP_FPS) - 30) > 1e-3:
            raise ValueError(f"30 FPS 영상이 필요합니다: {video_path}")
        if expected_count is not None and round(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != expected_count:
            raise ValueError(f"기준 골격과 원본 영상의 프레임 수가 다릅니다: {video_path}")
        found, frame_id = 0, 0
        while frame_id <= int(wanted.max()):
            ok, frame = cap.read()
            if not ok:
                break
            if frame_id in positions:
                images[positions[frame_id]] = letterbox_rgb(frame, size)
                found += 1
            frame_id += 1
        if found != len(wanted):
            raise ValueError(f"요청 프레임을 모두 읽지 못했습니다: {video_path}")
    finally:
        cap.release()
    return images
