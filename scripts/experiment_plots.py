"""저장된 결과를 한글 그래프로 그립니다. 재그리기는 학습을 실행하지 않습니다."""
import argparse
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np

from pipeline_common import ROOT, read_json, read_csv, classification_metrics


def plots(out, histories, predictions, names):
    font = Path('C:/Windows/Fonts/malgun.ttf')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({'axes.unicode_minus': False, 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False})
    labels = read_json(ROOT / 'data/annotations/label_names.json')
    display_names = [labels[f'action_{i}'] for i in range(1, 6)]
    seed_count = len({int(p['seed']) for p in predictions})
    repeats = len(names) * seed_count
    config = read_json(out / 'config.json')
    fixed_holdout = config.get('evaluation') == 'fixed_holdout'
    curve_note = ('학습 6개 · 검증 01·02번 고정 · 1회 학습' if fixed_holdout else
                  f'영상별 분리 검증 {len(names)}개 × 시드 {seed_count}개 · 총 {repeats}회 평균')
    matrix_note = ('검증 영상 01·02번의 예측만 집계' if fixed_holdout else
                   f'{len(names)}개 검증 영상 × 시드 {seed_count}개 합산 · 동일 프레임의 반복 예측 포함')
    epochs = sorted({int(r['epoch']) for r in histories})

    # 값은 기존 CSV 그대로입니다. 학습 조건이나 지표를 수정하지 않습니다.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7))
    for axis, keys, title in zip(axes,
            [('train_loss', 'val_loss'), ('train_accuracy', 'val_accuracy')],
            ['손실 변화 · 낮을수록 좋음', '정확도 변화 · 높을수록 좋음']):
        for key, label, color, style in zip(keys, ['학습', '검증'], ['#2563EB', '#EA580C'], ['-', '--']):
            values = [np.mean([float(r[key]) for r in histories if int(r['epoch']) == epoch]) for epoch in epochs]
            if 'accuracy' in key:
                values = np.asarray(values) * 100
            axis.plot(epochs, values, label=label, color=color, linestyle=style, linewidth=2.5)
        axis.set_title(title, fontsize=13, pad=12)
        axis.set_xlabel('학습 반복 횟수(에포크)')
        axis.set_xticks(epochs)
        axis.grid(axis='y', alpha=.18)
        axis.legend(frameon=False)
    axes[0].set_ylabel('교차엔트로피 손실')
    axes[0].set_ylim(bottom=0)
    axes[1].set_ylabel('정확도(%)')
    axes[1].set_ylim(0, 100)
    fig.suptitle('기준 모델의 학습·검증 결과', fontsize=17, fontweight='bold')
    fig.text(.5, .01, curve_note, ha='center', color='#475569')
    fig.tight_layout(rect=(0, .05, 1, .94))
    fig.savefig(out / 'learning_curves.png', dpi=220, facecolor='white')
    plt.close(fig)

    # 각 행을 100%로 맞춥니다. 숫자 아래 횟수는 시드별 반복 예측을 합친 값입니다.
    result = classification_metrics([int(p['true']) for p in predictions], [int(p['pred']) for p in predictions])
    matrix = np.asarray(result['confusion_matrix'])
    totals = matrix.sum(axis=1, keepdims=True)
    percent = np.divide(matrix * 100., totals, out=np.zeros((5, 5)), where=totals > 0)
    fig, axis = plt.subplots(figsize=(8.5, 7.5))
    heatmap = axis.imshow(percent, vmin=0, vmax=100, cmap='Blues')
    for i in range(5):
        for j in range(5):
            axis.text(j, i, f'{percent[i,j]:.1f}%\n({matrix[i,j]:,}회)', ha='center', va='center',
                      fontsize=12, color='white' if percent[i,j] >= 55 else '#0F172A')
    axis.set_xticks(range(5), display_names)
    axis.set_yticks(range(5), display_names)
    axis.set_xlabel('모델이 예측한 안무', labelpad=13)
    axis.set_ylabel('실제 정답 안무', labelpad=13)
    axis.set_title('안무별 혼동행렬', fontsize=18, fontweight='bold', pad=18)
    bar = fig.colorbar(heatmap, ax=axis, fraction=.046, pad=.04)
    bar.set_label('정답 안무 내 예측 비율(%)')
    fig.text(.5, .035, '각 행의 합계는 100%입니다. 대각선은 올바른 예측입니다.', ha='center', fontsize=10)
    fig.text(.5, .009, matrix_note,
             ha='center', fontsize=9, color='#64748B')
    fig.tight_layout(rect=(0, .07, 1, 1))
    fig.savefig(out / 'confusion_matrix.png', dpi=220, facecolor='white')
    plt.close(fig)

    first_seed = min(int(p['seed']) for p in predictions)
    fig, axes = plt.subplots(len(names), 1, figsize=(11, 2.3 * len(names)), squeeze=False)
    for axis, name in zip(axes[:, 0], names):
        records = sorted([p for p in predictions if p['video'] == name and int(p['seed']) == first_seed],
                         key=lambda p: int(p['frame']))
        # 예측하지 않은 프레임을 빈칸으로 유지해 누락 구간을 선으로 연결하지 않습니다.
        count = max(int(p['frame']) for p in records) + 1
        truth, predicted = np.full(count, np.nan), np.full(count, np.nan)
        for row in records:
            truth[int(row['frame'])] = int(row['true']) + 1
            predicted[int(row['frame'])] = int(row['pred']) + 1
        times = np.arange(count) / 30
        axis.plot(times, truth, color='#2563EB', linewidth=2.2, label='정답')
        axis.scatter(times, predicted, color='#EA580C', s=8, label='예측', alpha=.75)
        axis.set_yticks(range(1,6), display_names)
        axis.set_ylim(.6, 5.4)
        title = Path(name).stem.replace('_NEON_', ' · ').replace('_', ' ')
        axis.set_title(title, loc='left', fontsize=12)
        axis.grid(axis='y', alpha=.18)
        axis.legend(loc='upper right', frameon=False, ncol=2, fontsize=9)
    axes[-1,0].set_xlabel('영상 시간(초)')
    fig.suptitle(f'영상별 정답과 예측 비교 · 시드 {first_seed}', fontsize=17, fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, .97))
    fig.savefig(out / 'timelines.png', dpi=170, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='기존 CSV로 그래프만 다시 저장합니다. 학습하지 않습니다.')
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    histories = read_csv(args.run / 'history.csv')
    predictions = read_csv(args.run / 'predictions.csv')
    if not histories or not predictions:
        raise ValueError('학습 완료 후의 history.csv와 predictions.csv가 필요합니다.')
    names = list(dict.fromkeys(row['video'] for row in predictions))
    backup = args.run / 'plots_before_korean'
    backup.mkdir(exist_ok=True)
    for name in ['learning_curves.png', 'confusion_matrix.png', 'timelines.png']:
        source = args.run / name
        if source.is_file() and not (backup / name).exists():
            shutil.copy2(source, backup / name)
    plots(args.run, histories, predictions, names)
    print('한글 그래프 3개 갱신 완료. 모델과 예측 CSV는 변경하지 않았습니다.')
