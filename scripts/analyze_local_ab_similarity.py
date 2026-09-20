#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Private LoRA A/B 矩阵相似性分析（双维度）。

维度 1 — Within-task cross-client similarity:
    同一任务内不同客户端之间的 A/B 矩阵余弦相似度。
    评估学到的表示是否在客户端间共享。

维度 2 — Cross-task cross-client similarity:
    不同任务、不同客户端之间的 A/B 矩阵余弦相似度。
    评估学到的表示是否在任务间共享。

验证假设：
  - A 矩阵表征 client-general knowledge → A 的 cross-client 相似度高，
    且对任务变化不敏感（A_within ≈ A_cross）。
  - B 矩阵表征 task-specific knowledge → B 的 within-task 相似度高，
    但 cross-task 相似度显著低（B_within >> B_cross）。

用法：
    cd /root/autodl-fs/file/FedPOD-LoRAmain
    python scripts/analyze_local_ab_similarity.py
"""

import os
import sys
import csv
import glob
from itertools import combinations

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT_DIR = os.path.join(BASE_DIR, 'glue.ckpt')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')

TASK_CONFIGS = {
    'MNLI':  {'pattern': 'mnli'},
    'SST-2': {'pattern': 'sst2'},
    'QNLI':  {'pattern': 'qnli'},
    'QQP':   {'pattern': 'qqp'},
    'RTE':   {'pattern': 'rte'},
}

TASK_ORDER = ['MNLI', 'SST-2', 'QNLI', 'QQP', 'RTE']


def find_local_ckpts(task_pattern):
    """查找某个任务的所有 client_*_local.ckpt 文件"""
    pattern = os.path.join(CKPT_DIR, f'client_*_{task_pattern}*_local.ckpt')
    files = sorted(glob.glob(pattern))
    if not files:
        pattern = os.path.join(CKPT_DIR, f'client_*{task_pattern}*_local.ckpt')
        files = sorted(glob.glob(pattern))
    return files


def load_local_adapter(ckpt_path):
    """加载 *_local.ckpt，返回 state_dict"""
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    if isinstance(ckpt, dict) and 'model' in ckpt:
        return ckpt['model']
    return ckpt


def extract_ab_vectors(state_dict):
    """
    提取所有 LoRA layer 的 A 和 B 矩阵，分别展平并拼接。
    PEFT LoRA key: ...lora_A.{adapter}.weight / ...lora_B.{adapter}.weight
    """
    a_parts = []
    b_parts = []
    n_layers = 0

    for key in sorted(state_dict.keys()):
        if 'lora_A' in key and key.endswith('.weight'):
            a_parts.append(state_dict[key].detach().cpu().float().flatten().numpy())
            n_layers += 1
        elif 'lora_B' in key and key.endswith('.weight'):
            b_parts.append(state_dict[key].detach().cpu().float().flatten().numpy())

    if not a_parts or not b_parts:
        raise ValueError(
            f'未找到 lora_A/lora_B 权重。前 10 个 key: {list(state_dict.keys())[:10]}')

    a_vec = np.concatenate(a_parts)
    b_vec = np.concatenate(b_parts)
    return a_vec, b_vec, n_layers


def load_task_vectors(task_name, task_cfg):
    """加载某个任务所有客户端的 A/B 向量"""
    files = find_local_ckpts(task_cfg['pattern'])
    if not files:
        print(f'[WARNING] 未找到任务 {task_name} 的 *_local.ckpt')
        return None

    a_vectors = []
    b_vectors = []
    for f in files:
        sd = load_local_adapter(f)
        a_vec, b_vec, n_layers = extract_ab_vectors(sd)
        a_vectors.append(a_vec)
        b_vectors.append(b_vec)

    a_len = len(a_vectors[0])
    for i, (a, b) in enumerate(zip(a_vectors, b_vectors)):
        assert len(a) == a_len, f'{task_name} client {i} A 向量长度不一致'
        assert len(b) == a_len, f'{task_name} client {i} B 向量长度不一致'

    print(f'  {task_name}: {len(files)} 个客户端, {n_layers} 个 LoRA layer, '
          f'向量长度={a_len}')
    return {
        'a_vectors': a_vectors,
        'b_vectors': b_vectors,
        'n_clients': len(files),
        'n_layers': n_layers,
    }


def cosine_sim(v1, v2):
    """余弦相似度"""
    denom = np.linalg.norm(v1) * np.linalg.norm(v2)
    if denom == 0:
        return 0.0
    return float(np.dot(v1, v2) / denom)


def compute_within_task(task_data):
    """
    维度 1: Within-task cross-client similarity。
    对每个任务，计算同任务不同客户端 pair 的 A/B 余弦相似度，求平均。
    """
    results = []
    for task in TASK_ORDER:
        if task not in task_data:
            continue
        data = task_data[task]
        n = data['n_clients']
        if n < 2:
            continue

        sims_a = []
        sims_b = []
        for i, j in combinations(range(n), 2):
            sims_a.append(cosine_sim(data['a_vectors'][i], data['a_vectors'][j]))
            sims_b.append(cosine_sim(data['b_vectors'][i], data['b_vectors'][j]))

        avg_a = float(np.mean(sims_a))
        avg_b = float(np.mean(sims_b))
        results.append({
            'task': task,
            'A_within': avg_a,
            'B_within': avg_b,
        })
        print(f'  {task}: A_within={avg_a:.6f}, B_within={avg_b:.6f} '
              f'({len(sims_a)} pairs)')

    return results


def compute_cross_task(task_data):
    """
    维度 2: Cross-task cross-client similarity。
    对每对任务，计算所有跨任务客户端 pair 的 A/B 余弦相似度，求平均。
    """
    results = []
    for t1, t2 in combinations(TASK_ORDER, 2):
        if t1 not in task_data or t2 not in task_data:
            continue

        d1 = task_data[t1]
        d2 = task_data[t2]

        sims_a = []
        sims_b = []
        for vi in d1['a_vectors']:
            for vj in d2['a_vectors']:
                sims_a.append(cosine_sim(vi, vj))
        for vi in d1['b_vectors']:
            for vj in d2['b_vectors']:
                sims_b.append(cosine_sim(vi, vj))

        avg_a = float(np.mean(sims_a))
        avg_b = float(np.mean(sims_b))
        results.append({
            'task_pair': f'{t1}-{t2}',
            'A_cross': avg_a,
            'B_cross': avg_b,
        })
        print(f'  {t1}-{t2}: A_cross={avg_a:.6f}, B_cross={avg_b:.6f} '
              f'({len(sims_a)} pairs)')

    return results


def plot_four_bar(a_within, a_cross, b_within, b_cross, out_dir):
    """柱状图: A_within, A_cross, B_within, B_cross"""
    fig, ax = plt.subplots(figsize=(5, 3.5))

    labels = ['A_within', 'A_cross', 'B_within', 'B_cross']
    values = [a_within, a_cross, b_within, b_cross]
    colors = ['#4C72B0', '#779ECB', '#DD8452', '#E6A878']

    bars = ax.bar(labels, values, color=colors, width=0.55,
                  edgecolor='black', linewidth=0.5)

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f'{val:.4f}', ha='center', va='bottom', fontsize=8,
                fontweight='bold')

    ax.set_ylabel('Average Cosine Similarity', fontsize=9)
    ax.set_title('Within-task vs Cross-task Similarity of Private LoRA',
                 fontsize=9.5, fontweight='bold')
    ax.set_ylim(0, max(max(values), 0.01) * 1.3)
    ax.tick_params(axis='x', labelsize=8, rotation=15)
    ax.tick_params(axis='y', labelsize=8)

    delta_a = a_within - a_cross
    delta_b = b_within - b_cross
    text_str = (f'Δ_A = {delta_a:.4f}\n'
                f'Δ_B = {delta_b:.4f}')
    ax.text(0.98, 0.97, text_str, transform=ax.transAxes,
            fontsize=7, va='top', ha='right',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='wheat',
                      alpha=0.8))

    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, 'AB_within_cross_bar.png'),
                dpi=600, bbox_inches='tight')
    fig.savefig(os.path.join(out_dir, 'AB_within_cross_bar.pdf'),
                bbox_inches='tight')
    plt.close(fig)
    print('  -> AB_within_cross_bar.png/pdf')


def plot_within_heatmap(within_results, matrix_type, out_path):
    """
    Within-task cross-client similarity heatmap。
    横轴: 任务, 纵轴: 任务。对角线 = within-task 相似度, 非对角线 = 0（不比较）。
    """
    n = len(TASK_ORDER)
    task_to_idx = {t: i for i, t in enumerate(TASK_ORDER)}

    mat = np.full((n, n), np.nan)
    for r in within_results:
        idx = task_to_idx[r['task']]
        val = r[f'{matrix_type}_within']
        mat[idx][idx] = val

    fig, ax = plt.subplots(figsize=(5, 4.5))

    masked = np.ma.masked_invalid(mat)
    cmap = plt.cm.YlOrRd.copy()
    cmap.set_bad(color='#f0f0f0')
    im = ax.imshow(masked, cmap=cmap, vmin=0, vmax=1)

    for i in range(n):
        for j in range(n):
            if i == j and not np.isnan(mat[i][j]):
                text_color = 'white' if mat[i][j] > 0.5 else 'black'
                ax.text(j, i, f'{mat[i][j]:.3f}', ha='center', va='center',
                        fontsize=12, color=text_color, fontweight='bold')

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(TASK_ORDER, fontsize=9, rotation=45, ha='right')
    ax.set_yticklabels(TASK_ORDER, fontsize=9)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8)

    plt.tight_layout()
    fig.savefig(out_path, dpi=600, bbox_inches='tight')
    fig.savefig(out_path.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close(fig)
    print(f'  -> {os.path.basename(out_path)}')


def plot_cross_heatmap(cross_results, matrix_type, out_path):
    """
    Cross-task similarity heatmap。
    对角线 = 1, 非对角线 = cross-task 相似度。
    """
    n = len(TASK_ORDER)
    task_to_idx = {t: i for i, t in enumerate(TASK_ORDER)}

    mat = np.ones((n, n))
    for r in cross_results:
        t1, t2 = r['task_pair'].split('-', 1)
        if t1 not in task_to_idx:
            parts = r['task_pair'].split('-')
            for k in range(len(parts) - 1, 0, -1):
                t1 = '-'.join(parts[:k])
                t2 = '-'.join(parts[k:])
                if t1 in task_to_idx and t2 in task_to_idx:
                    break
        i, j = task_to_idx[t1], task_to_idx[t2]
        val = r[f'{matrix_type}_cross']
        mat[i][j] = val
        mat[j][i] = val

    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(mat, cmap='YlOrRd', vmin=0, vmax=1)

    for i in range(n):
        for j in range(n):
            text_color = 'white' if mat[i][j] > 0.5 else 'black'
            ax.text(j, i, f'{mat[i][j]:.3f}', ha='center', va='center',
                    fontsize=12, color=text_color)

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(TASK_ORDER, fontsize=9, rotation=45, ha='right')
    ax.set_yticklabels(TASK_ORDER, fontsize=9)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8)

    plt.tight_layout()
    fig.savefig(out_path, dpi=600, bbox_inches='tight')
    fig.savefig(out_path.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close(fig)
    print(f'  -> {os.path.basename(out_path)}')


def main():
    print('=' * 60)
    print('  Private LoRA A/B 矩阵相似性分析（双维度）')
    print('=' * 60)
    print(f'  CKPT 目录: {CKPT_DIR}')
    print(f'  结果输出:  {RESULTS_DIR}')
    print()

    os.makedirs(RESULTS_DIR, exist_ok=True)

    print('[1/5] 加载各任务私有 LoRA checkpoint...')
    task_data = {}
    for task_name in TASK_ORDER:
        cfg = TASK_CONFIGS[task_name]
        data = load_task_vectors(task_name, cfg)
        if data is not None:
            task_data[task_name] = data

    if len(task_data) < 2:
        print(f'\n[ERROR] 至少需要 2 个任务，当前只有 {len(task_data)} 个。')
        sys.exit(1)

    available_tasks = [t for t in TASK_ORDER if t in task_data]

    # 2. Within-task cross-client similarity
    print('\n[2/5] 计算 Within-task cross-client similarity...')
    within_results = compute_within_task(task_data)

    a_within = float(np.mean([r['A_within'] for r in within_results]))
    b_within = float(np.mean([r['B_within'] for r in within_results]))

    # 3. Cross-task cross-client similarity
    print('\n[3/5] 计算 Cross-task cross-client similarity...')
    cross_results = compute_cross_task(task_data)

    a_cross = float(np.mean([r['A_cross'] for r in cross_results]))
    b_cross = float(np.mean([r['B_cross'] for r in cross_results]))

    delta_a = a_within - a_cross
    delta_b = b_within - b_cross

    print(f'\n  {"":.<30s} {"A":>10s} {"B":>10s}')
    print(f'  {"Within-task (cross-client)":.<30s} {a_within:>10.6f} {b_within:>10.6f}')
    print(f'  {"Cross-task (cross-client)":.<30s} {a_cross:>10.6f} {b_cross:>10.6f}')
    print(f'  {"Delta (within - cross)":.<30s} {delta_a:>10.6f} {delta_b:>10.6f}')

    print(f'\n  解读:')
    print(f'    A: within={a_within:.4f}, cross={a_cross:.4f}, '
          f'Δ={delta_a:.4f} → '
          f'{"client-general (对任务不敏感)" if abs(delta_a) < abs(delta_b) else "task-sensitive"}')
    print(f'    B: within={b_within:.4f}, cross={b_cross:.4f}, '
          f'Δ={delta_b:.4f} → '
          f'{"task-specific (对任务敏感)" if abs(delta_b) > abs(delta_a) else "client-general"}')

    print('\n[4/5] 保存结果文件...')

    # within_task_similarity.csv
    within_csv = os.path.join(RESULTS_DIR, 'within_task_similarity.csv')
    with open(within_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['task', 'A_within', 'B_within'])
        writer.writeheader()
        for r in within_results:
            writer.writerow({
                'task': r['task'],
                'A_within': f'{r["A_within"]:.6f}',
                'B_within': f'{r["B_within"]:.6f}',
            })
        writer.writerow({
            'task': 'Average',
            'A_within': f'{a_within:.6f}',
            'B_within': f'{b_within:.6f}',
        })
    print('  -> within_task_similarity.csv')

    # cross_task_similarity.csv
    cross_csv = os.path.join(RESULTS_DIR, 'cross_task_similarity.csv')
    with open(cross_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['task_pair', 'A_cross', 'B_cross'])
        writer.writeheader()
        for r in cross_results:
            writer.writerow({
                'task_pair': r['task_pair'],
                'A_cross': f'{r["A_cross"]:.6f}',
                'B_cross': f'{r["B_cross"]:.6f}',
            })
        writer.writerow({
            'task_pair': 'Average',
            'A_cross': f'{a_cross:.6f}',
            'B_cross': f'{b_cross:.6f}',
        })
    print('  -> cross_task_similarity.csv')

    # summary.csv
    summary_csv = os.path.join(RESULTS_DIR, 'similarity_summary.csv')
    with open(summary_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'A_within', 'A_cross', 'B_within', 'B_cross',
            'Delta_A', 'Delta_B'])
        writer.writeheader()
        writer.writerow({
            'A_within': f'{a_within:.6f}',
            'A_cross': f'{a_cross:.6f}',
            'B_within': f'{b_within:.6f}',
            'B_cross': f'{b_cross:.6f}',
            'Delta_A': f'{delta_a:.6f}',
            'Delta_B': f'{delta_b:.6f}',
        })
    print('  -> similarity_summary.csv')

    print('\n[5/5] 生成可视化图表...')

    plot_four_bar(a_within, a_cross, b_within, b_cross, RESULTS_DIR)

    # 1. A within-task heatmap
    plot_within_heatmap(within_results, 'A',
                        os.path.join(RESULTS_DIR, 'A_within_heatmap.png'))

    # 2. B within-task heatmap
    plot_within_heatmap(within_results, 'B',
                        os.path.join(RESULTS_DIR, 'B_within_heatmap.png'))

    # 3. A cross-task heatmap
    plot_cross_heatmap(cross_results, 'A',
                       os.path.join(RESULTS_DIR, 'A_cross_heatmap.png'))

    # 4. B cross-task heatmap
    plot_cross_heatmap(cross_results, 'B',
                       os.path.join(RESULTS_DIR, 'B_cross_heatmap.png'))

    print('\n' + '=' * 60)
    print('  分析完成！结果保存在:', RESULTS_DIR)
    print('=' * 60)
    print(f'\n  A_within = {a_within:.6f}  A_cross = {a_cross:.6f}  Δ_A = {delta_a:.6f}')
    print(f'  B_within = {b_within:.6f}  B_cross = {b_cross:.6f}  Δ_B = {delta_b:.6f}')
    print(f'\n  结论:')
    print(f'    A 的 Δ({delta_a:.4f}) < B 的 Δ({delta_b:.4f})? '
          f'{"YES → A 更 client-general, B 更 task-specific" if abs(delta_a) < abs(delta_b) else "NO"}')


if __name__ == '__main__':
    main()
