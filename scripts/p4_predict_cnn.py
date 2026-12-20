"""전체 8개로 학습한 CNN으로 새 영상을 예측합니다. 가중치는 바꾸지 않습니다."""
import argparse
from pathlib import Path

import numpy as np
import torch

from cnn_common import build_cnn, extract_images
from p3_train_cnn import predict_batches
from pipeline_common import (CLASS_NAMES, classification_metrics, file_hash,
                             labels_from_segments, make_windows, normalize_pose,
                             read_csv, read_json, save_csv, save_json)


def confusion_png(matrix, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    counts = np.asarray(matrix)
    totals = counts.sum(1, keepdims=True)
    percentages = np.divide(counts * 100., totals,
                            out=np.zeros_like(counts, dtype=float), where=totals > 0)
    fig, axis = plt.subplots(figsize=(8.5, 7.5))
    plot = axis.imshow(percentages, vmin=0, vmax=100, cmap="Blues")
    for row in range(5):
        for col in range(5):
            axis.text(col, row, f"{percentages[row, col]:.1f}%\n({counts[row, col]}회)",
                      ha="center", va="center", fontsize=12,
                      color="white" if percentages[row, col] >= 55 else "#0F172A")
    labels = [f"안무 {i}" for i in range(1, 6)]
    axis.set_xticks(range(5), labels)
    axis.set_yticks(range(5), labels)
    axis.set_xlabel("예측한 안무")
    axis.set_ylabel("실제 안무")
    axis.set_title(title, pad=16)
    fig.colorbar(plot, ax=axis, fraction=.046, pad=.04).set_label("행별 비율(%)")
    fig.tight_layout()
    fig.savefig(path, dpi=220, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="CNN p3 --mode final의 체크포인트")
    parser.add_argument("--pose", type=Path, required=True, help="MLP와 같은 평가 프레임을 정할 p1 NPZ")
    parser.add_argument("--video", type=Path, help="CNN2D에 사용할 동일 원본 영상")
    parser.add_argument("--labels", type=Path, help="새 영상의 실제 정답 구간 CSV")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("기존 결과는 보존합니다. 다른 --output을 지정하세요.")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint.get("model_role") != "final":
        raise ValueError("MLP의 전체8개 학습 모델과 비교하려면 CNN도 p3 --mode final부터 실행하세요.")
    # JSON 파일을 다시 읽지 않고 저장 모델의 설정을 그대로 사용합니다.
    config = checkpoint["config"]
    if config.get("model_type") not in {"cnn1d", "cnn2d"}:
        raise ValueError("CNN 체크포인트를 지정하세요. MLP 모델은 기존 p4를 사용합니다.")
    with np.load(args.pose, allow_pickle=False) as pose:
        raw = pose["world_landmarks"].copy()
        detected = pose["detected"].copy()
        frames = pose["frame"].copy()
        fps = float(pose["fps"])
        video_name = str(pose["source_video"])
    if fps != 30 or not np.array_equal(frames, np.arange(len(raw))):
        raise ValueError("30 FPS·원래 프레임 번호를 유지한 골격 파일이 필요합니다.")
    if video_name in checkpoint["training_videos"]:
        raise ValueError("학습에 쓰지 않은 새 영상을 지정하세요.")
    reference = config["reference_input"]
    points = normalize_pose(raw, reference["normalization"])
    inputs, centers = make_windows(points, detected, reference["window_frames"], reference["stride_frames"])
    if not len(inputs):
        raise ValueError("평가할 유효 프레임이 없습니다.")
    video_hash = None
    if config["model_type"] == "cnn2d":
        if args.video is None:
            parser.error("CNN2D에는 --video로 원본 영상도 지정하세요.")
        if args.video.name != video_name:
            raise ValueError("영상 파일명과 골격의 source_video가 다릅니다.")
        metadata = read_json(args.pose.with_suffix(".json"))
        video_hash = file_hash(args.video)
        if video_hash != metadata["fingerprint"]["video_sha256"]:
            raise ValueError("이미지 원본 영상이 골격을 추출했던 영상과 다릅니다.")
        inputs = extract_images(args.video, centers, config["image_size"], len(raw))
    torch.set_num_threads(2)
    model = build_cnn(config)
    model.load_state_dict(checkpoint["state_dict"])
    probabilities = predict_batches(model, inputs, config)
    predicted = probabilities.argmax(1)
    records = [{"video": video_name, "frame": int(frame), "time_seconds": float(frame / fps),
                "predicted_label": CLASS_NAMES[pred], "confidence": float(prob[pred])}
               for frame, pred, prob in zip(centers, predicted, probabilities)]
    summary = {"video": video_name, "frames": len(raw), "evaluated_frames": len(centers),
               "coverage": len(centers) / len(raw), "model_type": config["model_type"],
               "model_role": "final", "training_videos": checkpoint["training_videos"],
               "checkpoint_sha256": file_hash(args.checkpoint), "pose_sha256": file_hash(args.pose),
               "video_sha256": video_hash, "ground_truth_available": args.labels is not None,
               "frame_policy": "MLP와 같은 골격 결측/중심 프레임 규칙을 공유. CNN2D 입력은 RGB 한 장.",
               "evaluation_role": "additional_development" if video_name == "09_NEON_카메라무빙.mp4"
                                  else "new_video_evaluation"}
    if args.labels:
        segments = [r for r in read_csv(args.labels) if r["video"] == video_name]
        truth = labels_from_segments(segments, len(raw))[centers]
        summary["metrics"] = classification_metrics(truth, predicted)
        summary["labels_sha256"] = file_hash(args.labels)
        for row, target in zip(records, truth):
            row["true_label"] = CLASS_NAMES[target]
    args.output.mkdir(parents=True)
    save_csv(args.output / "predictions.csv", records)
    save_json(args.output / "summary.json", summary)
    if args.labels:
        save_csv(args.output / "errors.csv", [r for r in records if r["true_label"] != r["predicted_label"]])
        confusion_png(summary["metrics"]["confusion_matrix"],
                      f"{config['model_type'].upper()} · {Path(video_name).stem}",
                      args.output / "confusion_matrix.png")
        print(f"정확도 {summary['metrics']['accuracy']:.2%}, Macro F1 {summary['metrics']['macro_f1']:.4f}")
    print(f"평가 {len(centers)}프레임. 저장 위치: {args.output}")


if __name__ == "__main__":
    main()
