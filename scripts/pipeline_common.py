"""p2·p3·p4가 같은 규칙을 쓰도록 모아 둔 작은 공통 함수들.

이 파일은 직접 실행하는 단계가 아닙니다. 학습과 테스트에 서로 다른
좌표 보정이나 모델 구조가 적용되는 실수를 막기 위해 함께 사용합니다.
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = [f"action_{i}" for i in range(1, 6)]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def save_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def file_hash(path):
    # 파일 이름이 같아도 내용이 바뀔 수 있으므로 내용을 식별하는 해시를 기록합니다.
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def check_config(config):
    """현재 구현한 MLP 실험 범위 밖의 설정은 조용히 무시하지 않고 알립니다."""
    window = config["window_frames"]
    if not isinstance(window, int) or window < 1 or window % 2 != 1:
        raise ValueError("가운데 프레임을 정답으로 쓰므로 입력 길이는 양의 홀수여야 합니다.")
    if config["stride_frames"] < 1:
        raise ValueError("이동 간격은 1 이상이어야 합니다.")
    if config["label_position"] != "center":
        raise ValueError("현재 구현은 가운데 프레임 정답 방식입니다.")
    if config["normalization"] not in {"none", "hip", "hip_torso"}:
        raise ValueError("지원하는 좌표 보정: none, hip, hip_torso")
    if config["missing_policy"] != "exclude_windows_with_missing_pose":
        raise ValueError("현재는 결측을 포함한 입력 묶음을 제외하는 방식입니다.")
    if not config["hidden_sizes"] or any(n < 1 for n in config["hidden_sizes"]):
        raise ValueError("은닉층의 뉴런 수는 1 이상이어야 합니다.")
    if config.get("activation") not in {"tanh", "relu"}:
        raise ValueError("activation을 tanh 또는 relu로 지정하세요. MNIST 초기 설정은 tanh입니다.")
    if config.get("loss_function") not in {"softmax_manual_cross_entropy", "cross_entropy"}:
        raise ValueError("손실 계산 방식을 명시하세요. 예전 비교 파일은 새 기준에서 복사해 다시 준비하세요.")
    if config.get("optimizer") != "adam":
        raise ValueError("현재 구현한 optimizer는 수업 예제와 같은 adam입니다.")
    if not 0 <= config["dropout"] < 1:
        raise ValueError("드롭아웃 비율은 0 이상 1 미만이어야 합니다.")
    if config["epochs"] < 1 or config["batch_size"] < 1 or config["learning_rate"] <= 0:
        raise ValueError("학습 횟수·배치 크기·학습률은 양수여야 합니다.")
    if config["evaluation"] != "fixed_holdout" or config["device"] != "cpu":
        raise ValueError("현재 방식은 고정 분할 검증입니다. --config로 최신 설정을 지정하세요.")
    validation_videos = config.get("validation_videos", [])
    if len(validation_videos) != 2 or len(set(validation_videos)) != 2:
        raise ValueError("고정 검증 영상 두 개를 validation_videos에 지정하세요.")
    if config["checkpoint_selection"] != "last_epoch":
        raise ValueError("검증 영상으로 최적 epoch를 고르지 않고 마지막 모델을 평가합니다.")
    if len(config["seeds"]) != 1:
        raise ValueError("현재는 한 번만 학습합니다. seeds에 시드 한 개를 지정하세요.")


def fixed_video_split(config, video_names, groups):
    """사용자가 정한 01·02번을 검증에 고정하고, 나머지 6개만 학습에 사용합니다.

    프레임을 섞어서 80:20으로 자르지 않습니다. 같은 영상은 한쪽에만 둡니다.
    8개 중 2개를 검증으로 두므로 실제 영상 개수 비율은 75:25입니다.
    """
    validation_names = list(config["validation_videos"])
    if len(video_names) != 8 or len(set(video_names)) != 8:
        raise ValueError("현재 고정 실험은 선정 영상 8개를 기준으로 합니다.")
    if not set(validation_names).issubset(video_names):
        raise ValueError("검증 영상 이름이 p2 데이터셋에 없습니다. 파일명을 확인하세요.")
    validation_ids = [video_names.index(name) for name in validation_names]
    validation_mask = np.isin(groups, validation_ids)
    train_indices = np.flatnonzero(~validation_mask)
    validation_indices = np.flatnonzero(validation_mask)
    train_names = [name for name in video_names if name not in validation_names]
    if len(train_names) != 6 or not len(train_indices) or not len(validation_indices):
        raise ValueError("학습 6개·검증 2개 분할을 만들 수 없습니다.")
    if set(groups[train_indices]) & set(groups[validation_indices]):
        raise ValueError("학습과 검증에 같은 영상이 섞였습니다.")
    return train_indices, validation_indices, train_names, validation_names


def normalize_pose(points, method):
    """학습과 새 영상에 똑같이 적용할 좌표 보정. 원본 배열은 바꾸지 않습니다."""
    result = np.asarray(points, dtype=np.float32).copy()
    if method == "none":
        return result
    if method not in {"hip", "hip_torso"}:
        raise ValueError(method)
    # MediaPipe 번호 23·24는 양쪽 엉덩이입니다. 그 중점을 기준 위치로 둡니다.
    hips = (result[:, 23] + result[:, 24]) / 2
    result -= hips[:, None, :]
    if method == "hip_torso":
        # 프레임마다 몸통 길이로 나눕니다. 다른 영상의 통계를 사용하지 않습니다.
        torso = np.linalg.norm((result[:, 11] + result[:, 12]) / 2, axis=1)
        torso[torso < 1e-6] = np.nan
        result /= torso[:, None, None]
    return result


def make_windows(points, detected, window, stride):
    """연속 W프레임 입력과 그 입력의 가운데 프레임 번호를 반환합니다.

    예: W=15이면 중심의 앞 7장 + 중심 1장 + 뒤 7장입니다.
    검출 실패를 지워서 이어 붙이지 않습니다. 결측이 든 묶음만 제외합니다.
    """
    half = window // 2
    samples, centers = [], []
    for center in range(half, len(points) - half, stride):
        start, end = center - half, center + half + 1
        clip = points[start:end]
        if not detected[start:end].all() or not np.isfinite(clip).all():
            continue
        samples.append(clip.reshape(window, 33 * 3))
        centers.append(center)
    if not samples:
        return np.empty((0, window, 99), dtype=np.float32), np.array([], dtype=np.int64)
    return np.asarray(samples, dtype=np.float32), np.asarray(centers, dtype=np.int64)


def labels_from_segments(rows, frame_count):
    """CSV의 [시작, 종료) 규칙에 따라 프레임마다 정답을 붙입니다."""
    labels = np.full(frame_count, -1, dtype=np.int64)
    if len(rows) != 5 or {r["label"] for r in rows} != set(CLASS_NAMES):
        raise ValueError("영상마다 동작1~5의 구간이 하나씩 필요합니다.")
    for row in rows:
        start, end = int(row["start_frame"]), int(row["end_frame_exclusive"])
        if int(row["fps"]) != 30 or not 0 <= start < end <= frame_count:
            raise ValueError("정답 구간의 FPS 또는 프레임 범위가 맞지 않습니다.")
        if np.any(labels[start:end] != -1):
            raise ValueError("정답 구간이 겹칩니다.")
        labels[start:end] = CLASS_NAMES.index(row["label"])
    if np.any(labels == -1):
        raise ValueError("정답이 지정되지 않은 프레임이 있습니다.")
    return labels


def build_model(config):
    # p1·p2에서 이 파일을 읽는 것만으로 PyTorch가 필요하지 않게 함수 안에서 import합니다.
    from torch import nn

    # 입력 W×99개 숫자를 한 줄로 펴고, 설정에 적힌 은닉층을 차례로 연결합니다.
    layers = [nn.Flatten()]
    previous_size = config["window_frames"] * 99
    for neurons in config["hidden_sizes"]:
        layers.append(nn.Linear(previous_size, neurons))
        # 첫 기준은 수업 MNIST와 같은 Tanh입니다. ReLU는 이후 한 요소 비교용입니다.
        layers.append(nn.Tanh() if config["activation"] == "tanh" else nn.ReLU())
        if config["dropout"] > 0:
            layers.append(nn.Dropout(config["dropout"]))
        previous_size = neurons
    layers.append(nn.Linear(previous_size, len(CLASS_NAMES)))
    # 수업 예제: Softmax 확률을 출력하고 원핫 정답으로 교차엔트로피를 직접 계산합니다.
    # 이후 cross_entropy 방식과 비교한다면 Softmax를 빼야 이중 적용되지 않습니다.
    if config["loss_function"] == "softmax_manual_cross_entropy":
        layers.append(nn.Softmax(dim=1))
    return nn.Sequential(*layers)


def classification_loss(outputs, targets, config):
    """수업 MNIST와 같은 손실식을 사용하되 원핫 정답은 5개 동작으로 만듭니다."""
    import torch
    from torch.nn import functional as F

    if config["loss_function"] == "softmax_manual_cross_entropy":
        one_hot = F.one_hot(targets, num_classes=len(CLASS_NAMES)).to(dtype=outputs.dtype)
        # 수업 예제와 같은 식입니다. clamp는 log(0)이 되는 것을 막습니다.
        return -torch.sum(one_hot * torch.log(outputs.clamp_min(1e-8)), dim=1).mean()
    # 선택적으로 이 방식을 쓸 때 모델은 Softmax 없는 점수를 반환합니다.
    return F.cross_entropy(outputs, targets)


def prediction_probabilities(outputs, config):
    """모델에 Softmax가 이미 있으면 그대로 사용하고, 없을 때만 확률로 바꿉니다."""
    if config["loss_function"] == "softmax_manual_cross_entropy":
        return outputs
    return outputs.softmax(dim=1)


def classification_metrics(truth, predicted):
    """행=정답, 열=예측인 혼동행렬과 동작별 지표를 계산합니다."""
    truth = np.asarray(truth, dtype=np.int64)
    predicted = np.asarray(predicted, dtype=np.int64)
    if len(truth) == 0 or truth.shape != predicted.shape:
        raise ValueError("평가할 정답과 예측이 같은 길이로 있어야 합니다.")
    if not np.isin(truth, range(5)).all() or not np.isin(predicted, range(5)).all():
        raise ValueError("평가 라벨은 0~4여야 합니다.")
    matrix = np.bincount(truth * 5 + predicted, minlength=25).reshape(5, 5)
    correct = matrix.diagonal().astype(float)
    precision = np.divide(correct, matrix.sum(0), out=np.zeros(5), where=matrix.sum(0) > 0)
    recall = np.divide(correct, matrix.sum(1), out=np.zeros(5), where=matrix.sum(1) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(5), where=(precision + recall) > 0)
    return {"accuracy": float(correct.sum() / matrix.sum()), "macro_f1": float(f1.mean()),
            "confusion_matrix": matrix.tolist(), "precision": precision.tolist(),
            "recall": recall.tolist(), "f1": f1.tolist(), "support": matrix.sum(1).tolist()}
