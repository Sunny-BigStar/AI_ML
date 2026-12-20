"""CNN1D/CNN2D를 MLP와 같은 표본·영상 분할로 학습합니다. 사용자가 실행합니다."""
import argparse
from copy import deepcopy
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from cnn_common import (build_cnn, load_reference, prepare_batch, read_config,
                        verify_mlp_comparison)
from experiment_plots import plots
from pipeline_common import (ROOT, classification_loss, classification_metrics, file_hash,
                             fixed_video_split, prediction_probabilities, read_json,
                             save_csv, save_json)


def make_loader(x, y, config, shuffle=False):
    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    return DataLoader(dataset, batch_size=config["batch_size"], shuffle=shuffle,
                      generator=torch.Generator().manual_seed(config["seeds"][0]))


def predict_batches(model, x, config):
    """이미지를 배치로 나눠 평가해 한 번에 모든 이미지를 모델에 넣지 않습니다."""
    model.eval()
    probabilities = []
    with torch.no_grad():
        for start in range(0, len(x), config["batch_size"]):
            inputs = prepare_batch(torch.from_numpy(x[start:start + config["batch_size"]]), config)
            scores = model(inputs)
            probabilities.append(prediction_probabilities(scores, config).numpy())
    return np.concatenate(probabilities)


def load_images(folder, reference_folder, reference, config):
    saved = read_json(folder / "config.json")
    for key in ["image_size", "image_resize", "image_scaling", "reference_input"]:
        if saved[key] != config[key]:
            raise ValueError(f"이미지 준비 설정이 다릅니다: {key}. p2_create_cnn_images.py부터 확인하세요.")
    report = read_json(folder / "report.json")
    if report["reference_dataset_sha256"] != file_hash(reference_folder / "dataset.npz"):
        raise ValueError("이미지와 골격의 기준 데이터셋이 다릅니다.")
    with np.load(folder / "dataset.npz", allow_pickle=False) as data:
        for key in ["y", "groups", "frames", "stable", "video_names"]:
            if not np.array_equal(data[key], reference[key]):
                raise ValueError(f"MLP와 이미지 표본의 순서·정답이 다릅니다: {key}")
        images = data["X"].copy()
    size = config["image_size"]
    if images.shape != (len(reference["y"]), 3, size, size) or images.dtype != np.uint8:
        raise ValueError("이미지 배열이 RGB/uint8/CHW 형식이 아닙니다.")
    return images


def train(model, config, x, y, validation=None):
    stopping = config.get("early_stopping")
    if stopping is not None and validation is None:
        raise ValueError("얼리 스토핑에는 검증 데이터가 필요합니다.")
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    loader = make_loader(x, y, config, shuffle=True)
    validation_loader = make_loader(*validation, config) if validation is not None else None
    history = []
    best_loss, best_epoch, best_state = float("inf"), None, None
    reference_loss, wait = float("inf"), 0
    stopped_early = False
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        loss_sum, correct = 0.0, 0
        for inputs, targets in loader:
            optimizer.zero_grad()
            outputs = model(prepare_batch(inputs, config))
            loss = classification_loss(outputs, targets, config)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(targets)
            correct += int((outputs.argmax(1) == targets).sum())
        row = {"seed": config["seeds"][0], "epoch": epoch,
               "train_loss": loss_sum / len(y), "train_accuracy": correct / len(y)}
        if validation_loader is not None:
            model.eval()
            val_loss, val_correct = 0.0, 0
            with torch.no_grad():
                for inputs, targets in validation_loader:
                    outputs = model(prepare_batch(inputs, config))
                    val_loss += float(classification_loss(outputs, targets, config)) * len(targets)
                    val_correct += int((outputs.argmax(1) == targets).sum())
            row.update(val_loss=val_loss / len(validation[1]),
                       val_accuracy=val_correct / len(validation[1]))
            if not np.isfinite(row["val_loss"]):
                raise ValueError("검증 손실이 유한하지 않습니다. 입력과 학습률을 확인하세요.")
            if stopping is not None:
                # 저장 모델은 실제 최소 손실, patience는 min_delta 이상 개선 여부로 판단합니다.
                if row["val_loss"] < best_loss:
                    best_loss, best_epoch = row["val_loss"], epoch
                    best_state = deepcopy(model.state_dict())
                if row["val_loss"] < reference_loss - stopping.get("min_delta", 0.0):
                    reference_loss, wait = row["val_loss"], 0
                else:
                    wait += 1
        history.append(row)
        message = (f"Epoch {epoch:02d}/{config['epochs']} | "
                   f"Train Loss {row['train_loss']:.4f} | Train Acc {row['train_accuracy']:.2%}")
        if validation_loader is not None:
            message += f" | Val Loss {row['val_loss']:.4f} | Val Acc {row['val_accuracy']:.2%}"
        print(message, flush=True)
        if stopping is not None and wait >= stopping["patience"]:
            stopped_early = True
            print(f"얼리 스토핑: {epoch}에포크 종료 "
                  f"(검증 손실 {wait}회 연속 개선 없음)", flush=True)
            break
    if stopping is not None:
        model.load_state_dict(best_state)
        print(f"최저 검증 손실 모델 복원: {best_epoch}에포크, Loss {best_loss:.4f}", flush=True)
    training = {"max_epochs": config["epochs"], "epochs_completed": len(history),
                "stopped_early": stopped_early,
                "checkpoint_selection": config["checkpoint_selection"],
                "selected_epoch": best_epoch if stopping is not None else len(history),
                "best_val_loss": best_loss if stopping is not None else None,
                "early_stopping": stopping}
    return history, training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="비교 기준인 기존 MLP/p2 데이터")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--images", type=Path, help="CNN2D용 p2 이미지 데이터. CNN1D에는 불필요")
    parser.add_argument("--hypothesis", required=True, help="이번 실험에서 확인할 질문")
    parser.add_argument("--mode", choices=["validate", "final"], default="validate")
    args = parser.parse_args()
    config = read_config(args.config)
    reference, _ = load_reference(args.dataset, config)
    names = reference["video_names"].tolist()
    train_indices, val_indices, train_names, val_names = fixed_video_split(config, names, reference["groups"])
    comparison = verify_mlp_comparison(args.dataset, reference, config, val_indices)
    if config["model_type"] == "cnn2d":
        if args.images is None:
            parser.error("CNN2D에는 --images로 준비한 이미지 데이터셋을 지정하세요.")
        x = load_images(args.images, args.dataset, reference, config)
        input_path = args.images / "dataset.npz"
    else:
        if args.images is not None:
            parser.error("CNN1D에는 --images가 필요하지 않습니다.")
        x = reference["X"]
        input_path = args.dataset / "dataset.npz"
    y = reference["y"]
    output = ROOT / "runs" / config["name"]
    seed = config["seeds"][0]
    final = args.mode == "final"
    final_epochs = None
    if final and config.get("early_stopping") is not None:
        summary_path = output / "summary.json"
        if not summary_path.is_file():
            parser.error("얼리 스토핑 설정은 먼저 검증 모드로 실행해 최적 에포크를 선택하세요.")
        final_epochs = read_json(summary_path).get("training", {}).get("selected_epoch")
        if type(final_epochs) is not int or not 1 <= final_epochs <= config["epochs"]:
            parser.error("검증 결과에 유효한 selected_epoch가 없습니다.")
    checkpoint_path = output / (f"final_seed_{seed}.pth" if final else "model.pth")
    history_path = output / (f"final_seed_{seed}_history.csv" if final else "history.csv")
    if not final and output.exists():
        raise FileExistsError(f"기존 실험은 보존합니다. 새 name을 지정하세요: {output}")
    if checkpoint_path.exists() or history_path.exists():
        raise FileExistsError("동일한 학습 결과가 이미 있습니다. 새 실험 이름을 사용하세요.")
    if final and output.exists() and (not (output / "config.json").is_file()
                                      or read_json(output / "config.json") != config):
        raise ValueError("최종 학습 설정이 저장된 검증 실험 설정과 다릅니다.")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    model = build_cnn(config)
    parameter_count = sum(p.numel() for p in model.parameters())
    plan = {"hypothesis": args.hypothesis, "mode": args.mode, "seed": seed,
            "model_type": config["model_type"], "parameters": parameter_count,
            "training_videos": names if final else train_names,
            "validation_videos": [] if final else val_names,
            "reference_dataset_sha256": file_hash(args.dataset / "dataset.npz"),
            "input_dataset_sha256": file_hash(input_path), "mlp_comparison": comparison,
            "final_fixed_epochs_from_validation": final_epochs,
            "note": "CNN2D는21프레임 묶음의 중심 RGB 한 장을 입력하며 시간 흐름을 직접 학습하지 않습니다."}
    output.mkdir(parents=True, exist_ok=final)
    save_json(output / "config.json", config)
    save_json(output / (f"final_seed_{seed}_plan.json" if final else "experiment_plan.json"), plan)
    print(f"모델: {config['model_type']} | 파라미터 {parameter_count:,}개", flush=True)
    print(f"학습 표본 {len(y) if final else len(train_indices)}개 | "
          f"검증 표본 {0 if final else len(val_indices)}개", flush=True)
    if final:
        effective_config = deepcopy(config)
        if final_epochs is not None:
            effective_config.update(epochs=final_epochs, early_stopping=None,
                                    checkpoint_selection="last_epoch")
            print(f"검증에서 선택한 {final_epochs}에포크로 전체8개를 고정 학습합니다.", flush=True)
        history, training = train(model, effective_config, x, y)
        training["fixed_epochs_from_validation"] = final_epochs
    else:
        history, training = train(model, config, x[train_indices], y[train_indices],
                                  validation=(x[val_indices], y[val_indices]))
    save_csv(history_path, history)
    torch.save({"state_dict": model.state_dict(), "config": config, "seed": seed,
                "training_videos": plan["training_videos"], "validation_videos": plan["validation_videos"],
                "model_role": "final" if final else "development_holdout",
                "training": training,
                "reference_dataset_sha256": plan["reference_dataset_sha256"]}, checkpoint_path)
    save_json(output / (f"final_seed_{seed}_training_summary.json" if final
                        else "training_summary.json"), training)
    if final:
        print(f"전체8개 학습 완료: {checkpoint_path}")
        return
    probabilities = predict_batches(model, x[val_indices], config)
    predicted = probabilities.argmax(1)
    metrics = classification_metrics(y[val_indices], predicted)
    records = []
    for index, pred, probability in zip(val_indices, predicted, probabilities):
        records.append({"seed": seed, "video": names[int(reference["groups"][index])],
                        "frame": int(reference["frames"][index]),
                        "time_seconds": float(reference["frames"][index] / 30),
                        "true": int(y[index]), "pred": int(pred),
                        "confidence": float(probability[pred]), "stable": int(reference["stable"][index])})
    video_metrics = []
    for name in val_names:
        mask = reference["groups"][val_indices] == names.index(name)
        score = classification_metrics(y[val_indices][mask], predicted[mask])
        video_metrics.append({"video": name, "frames": int(mask.sum()),
                              "accuracy": score["accuracy"], "macro_f1": score["macro_f1"]})
    save_csv(output / "predictions.csv", records)
    save_csv(output / "errors.csv", [r for r in records if r["true"] != r["pred"]])
    save_csv(output / "validation_metrics.csv", video_metrics)
    save_json(output / "summary.json", {"evaluation": "fixed_holdout", "seed": seed,
              "model_type": config["model_type"], "parameters": parameter_count,
              "training_videos": train_names, "validation_videos": val_names,
              "evaluated_frames": len(val_indices), "metrics": metrics,
              "training": training,
              "mlp_comparison": comparison, "final_user_test_evaluated": False})
    plots(output, history, records, val_names)
    print(f"검증 완료: 정확도 {metrics['accuracy']:.2%}, Macro F1 {metrics['macro_f1']:.4f}")
    print(f"MLP 기준: 정확도 {comparison['accuracy']:.2%}, Macro F1 {comparison['macro_f1']:.4f}")
    print(f"저장 위치: {output}")


if __name__ == "__main__":
    main()
