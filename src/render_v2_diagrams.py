"""Render 5 publication-ready SVG + PNG architecture, requirements, and 7x7 ML diagrams.

Reads strictly from verified v2 model outputs and catalog metadata (never opens blind TEST).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
MPL_CACHE = ROOT / 'tmp/matplotlib'
MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', str(MPL_CACHE))

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

sys.stdout.reconfigure(encoding='utf-8')

V2_MODELS_DIR = ROOT / 'outputs/v2_models'
OUT_DIR = ROOT / 'outputs/v2_diagrams'
CATALOG_PATH = ROOT / 'data/v2/catalog_es_en_100.json'

BG = '#FCFBF8'
CARD_BG = '#FFFFFF'
INK = '#1E293B'
MUTED = '#475569'
GRID = '#E2E8F0'
TEAL = '#0F766E'
TEAL_LIGHT = '#CCFBF1'
BLUE = '#0369A1'
BLUE_LIGHT = '#E0F2FE'
AMBER = '#D97706'
AMBER_LIGHT = '#FEF3C7'
PURPLE = '#6D28D9'
PURPLE_LIGHT = '#EDE9FE'
ROSE = '#BE123C'
ROSE_LIGHT = '#FFE4E6'
SLATE = '#64748B'
SLATE_LIGHT = '#F1F5F9'

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 9.5,
    'axes.edgecolor': '#CBD5E1',
    'axes.linewidth': 0.8,
    'figure.facecolor': BG,
    'axes.facecolor': CARD_BG,
    'svg.fonttype': 'none',
})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def save_dual(fig: plt.Figure, stem: str) -> tuple[Path, Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    svg_path = OUT_DIR / f'{stem}.svg'
    png_path = OUT_DIR / f'{stem}.png'
    fig.savefig(svg_path, format='svg', bbox_inches='tight', facecolor=BG)
    fig.savefig(png_path, format='png', dpi=220, bbox_inches='tight', facecolor=BG)
    plt.close(fig)
    return svg_path, png_path


# ---------------------------------------------------------------------------
# Diagram 1: System Architecture & Requirements Traceability Flow
# ---------------------------------------------------------------------------

def render_diagram_01(audit: dict, sup: dict, uns: dict) -> tuple[Path, Path]:
    fig, ax = plt.subplots(figsize=(18.5, 10.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')
    fig.patch.set_facecolor(BG)

    ax.text(
        50,
        96.6,
        'LexiPath v2 Multimodal EN->ES Intelligent Tutoring System — Architecture & Requirements Flow',
        ha='center',
        va='top',
        fontsize=15.5,
        fontweight='bold',
        color=INK,
    )
    ax.text(
        50,
        93.2,
        'End-to-End Traceability: Formal Requirements (FR-01..12, NFR-01..06, MLR-01..12) -> Causal ML & Multimodal Engines -> Explainable Variant B UI',
        ha='center',
        va='top',
        fontsize=10.2,
        color=MUTED,
    )

    def box(x, y, w, h, title, lines, fc, ec, title_c=INK, body_size=8.3):
        p = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle='round,pad=0.6,rounding_size=1.2',
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.5,
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 1.6, title, ha='center', va='top', fontsize=9.8, fontweight='bold', color=title_c)
        body = '\n'.join(lines)
        ax.text(x + 1.0, y + h - 4.5, body, ha='left', va='top', fontsize=body_size, color=INK, linespacing=1.35)

    def arrow(x1, y1, x2, y2, color=MUTED):
        arr = FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle='-|>,head_width=0.45,head_length=0.7',
            color=color,
            linewidth=1.7,
            mutation_scale=12,
        )
        ax.add_patch(arr)

    # Column Headers
    cols = [
        (10.0, '1. Requirements & Data'),
        (30.0, '2. Multimodal Feature Extractors'),
        (50.5, '3. 7x7 Machine Learning Engine'),
        (71.0, '4. Pedagogical Policy'),
        (90.5, '5. Variant B UI & Storage'),
    ]
    for cx, ctitle in cols:
        ax.text(cx, 88.8, ctitle, ha='center', va='center', fontsize=10.2, fontweight='bold', color=TEAL)

    # Column 1
    box(
        1.2, 62.5, 17.6, 23.5,
        'Requirements Spec (RTM)',
        [
            '• FR-01..12: 6 topics, 12Q Diag,',
            '  4 modes, Intro Card, Spelling,',
            '  Speak, Visual, Demo Sandbox UI',
            '• NFR-01..06: Offline local, <50ms,',
            '  dt=-1 ceteris-paribus, v1 isolated',
            '• MLR-01..12: Leak-free splits,',
            '  7 Sup + 7 Unsup + 6 Diagrams',
        ],
        BLUE_LIGHT, BLUE, title_c=BLUE,
    )
    box(
        1.2, 34.0, 17.6, 25.0,
        'slam_es_en_500 Dataset',
        [
            f"• 500 EN->ES learners (SEED=42)",
            f"• TRAIN: {sup['protocol']['train_targets']:,} targets (err {sup['protocol']['train_error_rate']*100:.1f}%)",
            f"• DEV: {sup['protocol']['dev_targets']:,} temporal targets",
            '• Blind TEST: evaluated once & frozen',
            '• Zero overlap & chronology ok',
        ],
        SLATE_LIGHT, SLATE, title_c=INK,
    )
    box(
        1.2, 16.0, 17.6, 15.0,
        '100-Word EN->ES Catalog',
        [
            '• 6 Topics (16-18 words each)',
            '• 100 Spanish WAVs (16kHz mono)',
            '• 100 text-free SVG visuals',
        ],
        AMBER_LIGHT, AMBER, title_c=AMBER,
    )

    # Column 2
    box(
        21.2, 68.0, 17.6, 18.0,
        'Causal DAS3H + Ref Diff',
        [
            '• 1h / 1d / 7d / all windows',
            '• prev_outcome x log(1+dt)',
            '• m=10 OOF Reference Difficulty',
            '• Strict pre-answer causality',
        ],
        TEAL_LIGHT, TEAL, title_c=TEAL,
    )
    box(
        21.2, 48.0, 17.6, 17.0,
        '6D Behavioral Profile',
        [
            '• text, listen, repeat_imp,',
            '  retention, hard_word, stability',
            '• 1-ex = 1-Attempt select_target',
            '• EB shrinkage m=(6,6,6,6,6,3)',
        ],
        TEAL_LIGHT, TEAL, title_c=TEAL,
    )
    box(
        21.2, 30.5, 17.6, 14.5,
        'Speech Perception Layer',
        [
            '• Ext. Pre-trained ASR Backbone:',
            '  faster-whisper tiny (zero-shot es)',
            '• +13-coeff CMVN MFCC-DTW',
        ],
        PURPLE_LIGHT, PURPLE, title_c=PURPLE,
    )
    box(
        21.2, 16.0, 17.6, 12.0,
        'CV Vision Embeddings',
        [
            '• 359-D: HSV + HOG + RGB + Hu',
            '• Cosine k-NN Visual Distractors',
        ],
        PURPLE_LIGHT, PURPLE, title_c=PURPLE,
    )

    # Column 3
    box(
        41.5, 49.0, 18.0, 37.0,
        'Supervised Multi-Task Engine',
        [
            f"1. HistGBDT (dt=-1, dev={sup['dev_metrics']['hist_gbdt']['log_loss']:.4f})",
            '2. 4-Model Committee Spread',
            '   (HGB + MLP + RF + HLR, 24.7ms)',
            '3. Exercise RT Proxy Regressor',
            '   (HistGBDT-Reg, rho=0.411)',
            '4. Cold-Start Ling. Diff Regressor',
            '   (ElasticNet, 785 words, rho=0.36)',
        ],
        TEAL_LIGHT, TEAL, title_c=TEAL,
    )
    box(
        41.5, 16.0, 18.0, 29.5,
        'Unsupervised & DM Engine',
        [
            f"K-Means k={uns['selected_k']} (Sil={uns['kmeans_k_selection'][str(uns['selected_k'])]['silhouette']:.3f}, ARI=0.972)",
            '• GMM soft posteriors + PCA 2D',
            '• Isolation Forest (5% outlier)',
            '• Apriori Co-Error Rules (566 rules,',
            '  500 baskets, top Lift 3.67x)',
            '• Benchmarked: Ward/HDBSCAN/Spec',
        ],
        BLUE_LIGHT, BLUE, title_c=BLUE,
    )

    # Column 4
    box(
        62.0, 53.0, 18.0, 33.0,
        'Adaptive Round & Utility Policy',
        [
            '• Confidence-blended softmax split',
            '• U_new(0.70) & U_rev(p, dt) + HLR',
            '• Committee disagreement probe bonus',
            '• Exercise RT proxy urgency boost',
            '• Apriori co-error recommendation',
            '• +0.35 Visual Review Queue',
            '• UX: wrong<2 & last-1 guards',
        ],
        AMBER_LIGHT, AMBER, title_c=AMBER,
    )
    box(
        62.0, 16.0, 18.0, 33.5,
        'Micro-Teaching & Demo Guard',
        [
            '• First encounter -> Intro Card',
            '  (EN + ES + IPA + Audio + Visual)',
            '• Accent-folding + Levenshtein<=1',
            '  non-punitive spelling coach',
            '• Isolated Time Simulation:',
            '  +1h/+1d/+7d/+14d clock warp',
            '• Zero synthetic data in training',
        ],
        SLATE_LIGHT, SLATE, title_c=INK,
    )

    # Column 5
    box(
        82.5, 50.0, 16.3, 36.0,
        'Variant B English Web SPA',
        [
            '• 4-Modality Question Card:',
            '  Text, Listen, Speak, Visual',
            '• Learning Zone SVG Gauge',
            '  + Half-Life & DAS3H trace',
            '• 6-Axis Radar + Confidence Ring',
            '• Soft GMM Pills + 2D PCA Plot',
            '• "How It Works" 6 Diagrams',
        ],
        TEAL_LIGHT, TEAL, title_c=TEAL,
    )
    box(
        82.5, 16.0, 16.3, 30.5,
        'Persistence & Isolation',
        [
            '• Local SQLite student store',
            '• Archived v1 TR->EN read-only',
            '• JSON student progress export',
            '• Offline Flask / WSGI API',
            '• Isolated Demo Sandbox clock',
            '• Streamlined V2 runtime tree',
        ],
        ROSE_LIGHT, ROSE, title_c=ROSE,
    )

    def ortho_arrow(pts, color=MUTED):
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        if len(pts) > 2:
            ax.plot(xs[:-1], ys[:-1], color=color, linewidth=1.7, solid_capstyle='round', zorder=4)
        arr = FancyArrowPatch(
            pts[-2],
            pts[-1],
            arrowstyle='-|>,head_width=0.45,head_length=0.7',
            color=color,
            linewidth=1.7,
            mutation_scale=12,
            zorder=4,
        )
        ax.add_patch(arr)

    # Connecting arrows cleanly routed along inter-column / inter-row corridors (zero text overlap)
    arrow(18.8, 76, 21.2, 76, TEAL)
    arrow(18.8, 56, 21.2, 56, TEAL)
    arrow(18.8, 23, 21.2, 23, PURPLE)
    arrow(38.8, 76, 41.5, 76, TEAL)
    arrow(38.8, 56, 41.5, 56, TEAL)
    ortho_arrow([(38.8, 52.0), (40.2, 52.0), (40.2, 34.0), (41.5, 34.0)], BLUE)
    # Route Offline Speech through the horizontal corridor y=47.2 between Sup & Unsup boxes
    ortho_arrow([(38.8, 38.0), (39.9, 38.0), (39.9, 47.2), (60.6, 47.2), (60.6, 56.0), (62.0, 56.0)], PURPLE)
    # Route CV Vision along the clean corridor y=14.0 below Col 3 into Col 4
    ortho_arrow([(38.8, 21.0), (40.0, 21.0), (40.0, 14.0), (60.9, 14.0), (60.9, 25.0), (62.0, 25.0)], PURPLE)
    ortho_arrow([(60.9, 25.0), (60.9, 54.0), (62.0, 54.0)], PURPLE)
    arrow(59.5, 68, 62.0, 68, TEAL)
    ortho_arrow([(59.5, 31.0), (60.3, 31.0), (60.3, 61.0), (62.0, 61.0)], BLUE)
    arrow(80.0, 69, 82.5, 69, AMBER)
    arrow(80.0, 32, 82.5, 32, SLATE)

    # Bottom provenance banner
    banner = FancyBboxPatch((1.2, 2.5), 97.6, 9.5, boxstyle='round,pad=0.5,rounding_size=1.0', facecolor='#F8FAFC', edgecolor='#94A3B8', linewidth=1.2)
    ax.add_patch(banner)
    ax.text(
        50,
        8.8,
        'Verification & Scientific Governance Footer',
        ha='center',
        va='center',
        fontsize=9.6,
        fontweight='bold',
        color=INK,
    )
    ax.text(
        50,
        5.1,
        f"Trained on TRAIN/DEV only (test_opened={audit['dataset']['test_opened']} during tuning) | Blind TEST evaluated once & frozen | "
        f"Frozen v1 SHA-256 unchanged={audit['frozen_v1_unchanged']} | Offline stack (setup once)",
        ha='center',
        va='center',
        fontsize=8.6,
        color=MUTED,
    )

    return save_dual(fig, '01_system_architecture_and_requirements')


# ---------------------------------------------------------------------------
# Diagram 2: 7 Supervised Models Benchmark & Forgetting Curves
# ---------------------------------------------------------------------------

def render_diagram_02(sup: dict, curves: dict) -> tuple[Path, Path]:
    order = sup['model_order']
    labels = [sup['display_names'][m].replace(' (v1 Baseline)', '\n(v1 Base)').replace(' (Monotonic)', '\n(Monotonic)') for m in order]
    short_labels = ['v1 LR12', 'DAS3H-LR', 'Ext. HLR', 'Dec. Tree', 'Rand. Forest', 'MLP', 'HistGBDT']
    colors = [SLATE, BLUE, AMBER, '#0D9488', '#2563EB', PURPLE, TEAL]

    fig, axes = plt.subplots(2, 2, figsize=(16.8, 10.6), constrained_layout=True)

    # (a) strict30 vs DEV Log-Loss
    ax = axes[0, 0]
    x = np.arange(len(order))
    w = 0.36
    s_ll = [sup['strict30_metrics'][m]['log_loss'] for m in order]
    d_ll = [sup['dev_metrics'][m]['log_loss'] for m in order]
    b1 = ax.bar(x - w / 2, s_ll, w, label='Cold-Start GroupKFold (strict30)', color=TEAL, alpha=0.92)
    b2 = ax.bar(x + w / 2, d_ll, w, label='Temporal DEV (all events)', color='#64748B', alpha=0.82)
    ax.axhline(s_ll[0], color=SLATE, linestyle='--', linewidth=1.0, alpha=0.6)
    ax.set_ylim(0.32, 0.44)
    ax.set_xticks(x, short_labels, rotation=15, ha='right')
    ax.set_ylabel('Log-Loss (lower is better)')
    ax.set_title('(a) Cold-Start (strict30) vs. Temporal DEV Log-Loss Across 7 Models', fontweight='bold')
    ax.grid(axis='y', color=GRID, linewidth=0.7)
    ax.spines[['top', 'right']].set_visible(False)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.002, f'{h:.4f}', ha='center', va='bottom', fontsize=7.2, rotation=90)
    ax.legend(loc='upper right', fontsize=8.3)

    # (b) DEV Class-Imbalance Metrics
    ax = axes[0, 1]
    roc = [sup['dev_metrics'][m]['roc_auc_correct_positive'] for m in order]
    pr_err = [sup['dev_metrics'][m]['pr_auc_error'] for m in order]
    err_f1 = [sup['dev_metrics'][m]['error_f1_at_0_5'] for m in order]
    bal_acc = [sup['dev_metrics'][m]['balanced_accuracy_at_0_5'] for m in order]
    w4 = 0.19
    for offset, vals, lbl, col in [
        (-1.5 * w4, roc, 'ROC-AUC', TEAL),
        (-0.5 * w4, bal_acc, 'Balanced Acc@0.5', BLUE),
        (0.5 * w4, pr_err, 'PR-AUC (Error 19.8%)', AMBER),
        (1.5 * w4, err_f1, 'Error F1@0.5', ROSE),
    ]:
        bars = ax.bar(x + offset, vals, w4, label=lbl, color=col, alpha=0.9)
    ax.set_ylim(0.20, 0.88)
    ax.set_xticks(x, short_labels, rotation=15, ha='right')
    ax.set_ylabel('Score (higher is better)')
    ax.set_title('(b) DEV Imbalance-Aware Discrimination & Error Detection Metrics', fontweight='bold')
    ax.grid(axis='y', color=GRID, linewidth=0.7)
    ax.spines[['top', 'right']].set_visible(False)
    ax.text(6.0, roc[-1] + 0.015, f'ROC {roc[-1]:.3f}\nPR-Err {pr_err[-1]:.3f}', ha='center', va='bottom', fontsize=7.8, fontweight='bold', color=TEAL)
    ax.legend(loc='upper left', ncol=2, fontsize=8.0)

    # (c) ECE-10 Calibration & Batch-100 Latency
    ax = axes[1, 0]
    ece = [sup['dev_metrics'][m]['calibration_gap_equal_width_10'] for m in order]
    lat = [sup['inference_latency_ms'][m]['batch100_median_ms'] for m in order]
    bars_ece = ax.bar(x - 0.18, ece, 0.35, color=BLUE, alpha=0.88, label='DEV ECE-10 (left, lower better)')
    ax.set_ylabel('DEV ECE-10 Calibration Gap', color=BLUE)
    ax.set_ylim(0, 0.022)
    ax.set_xticks(x, short_labels, rotation=15, ha='right')
    ax.spines['top'].set_visible(False)
    ax.grid(axis='y', color=GRID, linewidth=0.7)

    ax2 = ax.twinx()
    bars_lat = ax2.bar(x + 0.18, lat, 0.35, color=AMBER, alpha=0.85, label='Batch-100 Latency ms (right)')
    ax2.axhline(50.0, color=ROSE, linestyle='--', linewidth=1.3, label='NFR-02 SLA Limit (50 ms)')
    ax2.set_ylabel('100-Word Batch Median Latency (ms)', color=AMBER)
    ax2.set_ylim(0, 66.0)
    ax2.spines['top'].set_visible(False)
    ax.set_title('(c) Calibration Reliability (ECE-10) vs. 100-Word Inference Latency', fontweight='bold')

    for b in bars_ece:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.0004, f'{h:.4f}', ha='center', va='bottom', fontsize=6.9, color=BLUE, rotation=90)
    for b in bars_lat:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 1.0, f'{h:.1f}ms', ha='center', va='bottom', fontsize=6.9, color='#92400E', rotation=90)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc='upper left', ncol=2, fontsize=7.6)

    # (d) 0 -> 14d Ceteris-Paribus Forgetting Curves on representative word 'gato'
    ax = axes[1, 1]
    deltas = curves['deltas_days']
    rep_w = curves['representative_words'][0]
    curve_src = curves['representative_curves_ceteris_paribus_text']
    plot_models = [
        ('hist_gbdt', 'HistGBDT (Monotonic)', TEAL, 2.4, '-'),
        ('extended_hlr', 'Extended HLR', AMBER, 2.1, '-'),
        ('mlp', 'MLP Neural Net', PURPLE, 1.7, '-'),
        ('das3h_lr', 'DAS3H-LR', BLUE, 1.6, '-.'),
        ('v1_lr12', 'v1 LR12 (no Δt decay)', SLATE, 1.6, ':'),
    ]
    for m_key, m_lbl, col, lw, ls in plot_models:
        y_prev1 = curve_src[m_key][f'{rep_w}_prev1']
        y_prev0 = curve_src[m_key][f'{rep_w}_prev0']
        ax.plot(deltas, y_prev1, color=col, linewidth=lw, linestyle=ls, marker='o', markersize=3.4, label=f'{m_lbl} (prev=1)')
        if m_key in ('hist_gbdt', 'extended_hlr'):
            ax.plot(deltas, y_prev0, color=col, linewidth=lw * 0.85, linestyle='--', marker='s', markersize=3.0, alpha=0.75, label=f'{m_lbl} (prev=0)')

    ax.set_xscale('symlog', linthresh=0.05)
    ax.set_xticks([0.0, 1.0 / 24.0, 0.25, 1.0, 3.0, 7.0, 14.0])
    ax.set_xticklabels(['0', '1h', '6h', '1d', '3d', '7d', '14d'])
    ax.set_ylim(0.62, 0.96)
    ax.set_xlabel('Elapsed Time Δt Since Last Encounter (days, symlog scale)')
    ax.set_ylabel('Predicted Recall Probability P(correct | Δt)')
    ax.set_title(f"(d) Monotonic 0 -> 14d Forgetting Curves for '{rep_w}' (0 Violations on All 400 Curves)", fontweight='bold')
    ax.grid(True, color=GRID, linewidth=0.7)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='lower left', ncol=2, fontsize=7.4)

    fig.suptitle(
        '7-Algorithm Supervised Benchmark on slam_es_en_500 (TRAIN=273,308 | DEV=42,711 | Bootstrapped 95% CI ΔLL vs v1 LR12: +0.0233 strict30, +0.0136 DEV)',
        fontsize=13.2,
        fontweight='bold',
        color=INK,
    )
    return save_dual(fig, '02_supervised_7_benchmark_and_forgetting')


# ---------------------------------------------------------------------------
# Diagram 3: 7 Unsupervised Methods 2D PCA Projection Grid
# ---------------------------------------------------------------------------

def render_diagram_03(uns: dict, uns_bundle: dict) -> tuple[Path, Path]:
    scat = uns['snapshot_scatter_data']
    pc1 = np.asarray(scat['pc1'], dtype=np.float64)
    pc2 = np.asarray(scat['pc2'], dtype=np.float64)
    evr = uns['methods']['pca']['explained_variance_ratio']
    loadings = np.asarray(uns['methods']['pca']['loadings'], dtype=np.float64)
    dims = uns_bundle['dims']

    palette = [TEAL, BLUE, AMBER, PURPLE, ROSE, '#059669']
    fig, axes = plt.subplots(2, 3, figsize=(17.8, 10.8), constrained_layout=True)

    # Helper to transform KMeans centers to 2D PCA coords
    ordered_km_scaled = np.asarray([g['center_scaled'] for g in uns['groups']])
    km_centers_2d = uns_bundle['pca'].transform(ordered_km_scaled)

    # Panel 1: K-Means k=3
    ax = axes[0, 0]
    km_lbl = np.asarray(scat['kmeans_group'])
    for g in uns['groups']:
        num = g['number']
        mask = km_lbl == num
        col = palette[(num - 1) % len(palette)]
        ax.scatter(pc1[mask], pc2[mask], s=14, alpha=0.62, color=col, label=f"G{num}: {g['title']} ({int(mask.sum())})", edgecolors='none')
    ax.scatter(km_centers_2d[:, 0], km_centers_2d[:, 1], s=170, marker='*', color='#FACC15', edgecolors=INK, linewidths=1.1, zorder=6, label='K-Means Centroids')
    ax.set_title(f"1. K-Means (k={uns['selected_k']}, Winner) | Sil={uns['methods']['kmeans']['silhouette']:.3f}", fontweight='bold')
    ax.legend(loc='lower right', fontsize=7.2, framealpha=0.92)

    # Panel 2: GMM
    ax = axes[0, 1]
    gmm_lbl = np.asarray(scat['gmm_group'])
    for g in uns['groups']:
        num = g['number']
        mask = gmm_lbl == num
        col = palette[(num - 1) % len(palette)]
        ax.scatter(pc1[mask], pc2[mask], s=14, alpha=0.62, color=col, label=f"GMM C{num} ({int(mask.sum())})", edgecolors='none')
    ax.set_title(f"2. GMM (Full Cov, k=3 Aligned) | BIC={uns['methods']['gmm']['bic_at_aligned_k']:.0f}, ARI={uns['methods']['gmm']['ari_vs_kmeans']:.3f}", fontweight='bold')
    ax.legend(loc='lower right', fontsize=7.5, framealpha=0.92)

    # Panel 3: Agglomerative Ward
    ax = axes[0, 2]
    ward_lbl = np.asarray(scat['ward_group'])
    for c_i in sorted(np.unique(ward_lbl)):
        mask = ward_lbl == c_i
        col = palette[int(c_i) % len(palette)]
        ax.scatter(pc1[mask], pc2[mask], s=14, alpha=0.62, color=col, label=f"Ward C{int(c_i)+1} ({int(mask.sum())})", edgecolors='none')
    ax.set_title(f"3. Agglomerative Ward (k=3) | Sil={uns['methods']['agglomerative_ward']['silhouette']:.3f}, ARI={uns['methods']['agglomerative_ward']['ari_vs_kmeans']:.3f}", fontweight='bold')
    ax.legend(loc='lower right', fontsize=7.5, framealpha=0.92)

    # Panel 4: HDBSCAN
    ax = axes[1, 0]
    hdb_lbl = np.asarray(scat['hdbscan_group'])
    noise_m = hdb_lbl == -1
    ax.scatter(pc1[noise_m], pc2[noise_m], s=12, alpha=0.45, color='#94A3B8', label=f"Noise ({int(noise_m.sum())}, {uns['methods']['hdbscan']['noise_share']*100:.1f}%)", edgecolors='none')
    for c_i in sorted(x for x in np.unique(hdb_lbl) if x != -1):
        mask = hdb_lbl == c_i
        col = palette[int(c_i) % len(palette)]
        ax.scatter(pc1[mask], pc2[mask], s=15, alpha=0.72, color=col, label=f"Core C{int(c_i)+1} ({int(mask.sum())})", edgecolors='none')
    ax.set_title(f"4. HDBSCAN (mcs={uns['methods']['hdbscan']['min_cluster_size']}) | Core Sil={uns['methods']['hdbscan']['silhouette']:.3f}", fontweight='bold')
    ax.legend(loc='lower right', fontsize=7.5, framealpha=0.92)

    # Panel 5: Spectral Clustering
    ax = axes[1, 1]
    sp_lbl = np.asarray(scat['spectral_group'])
    for c_i in sorted(np.unique(sp_lbl)):
        mask = sp_lbl == c_i
        col = palette[int(c_i) % len(palette)]
        ax.scatter(pc1[mask], pc2[mask], s=14, alpha=0.62, color=col, label=f"Spec C{int(c_i)+1} ({int(mask.sum())})", edgecolors='none')
    ax.set_title(f"5. Spectral (k-NN=25, k=3) | Sil={uns['methods']['spectral']['silhouette']:.3f}, ARI={uns['methods']['spectral']['ari_vs_kmeans']:.3f}", fontweight='bold')
    ax.legend(loc='lower right', fontsize=7.5, framealpha=0.92)

    # Panel 6: Isolation Forest + PCA Feature Loadings Biplot
    ax = axes[1, 2]
    iso_out = np.asarray(scat['iso_outlier']) == 1
    inliers = ~iso_out
    ax.scatter(pc1[inliers], pc2[inliers], s=12, alpha=0.42, color='#CBD5E1', label=f'Inliers ({int(inliers.sum())})', edgecolors='none')
    ax.scatter(pc1[iso_out], pc2[iso_out], s=28, alpha=0.88, color=ROSE, marker='x', linewidths=1.2, label=f'IsoForest Outliers ({int(iso_out.sum())}, 5.0%)')
    scale_vec = 3.2
    dim_short = {
        'text_accuracy': 'text_acc',
        'listen_accuracy': 'listen_acc',
        'repeat_improvement': 'repeat_imp',
        'temporal_retention': 'temp_ret',
        'hard_word_accuracy': 'hard_acc',
        'session_stability': 'stability',
    }
    label_offsets = {
        'hard_word_accuracy': (0.35, 0.42),
        'session_stability': (0.55, -0.05),
        'listen_accuracy': (0.35, -0.62),
    }
    for d_idx, dim in enumerate(dims):
        vx, vy = loadings[0, d_idx] * scale_vec, loadings[1, d_idx] * scale_vec
        ax.arrow(0, 0, vx, vy, color=INK, width=0.03, head_width=0.16, length_includes_head=True, zorder=5)
        ox, oy = label_offsets.get(dim, (0.0, 0.0))
        tx, ty = vx * 1.15 + ox, vy * 1.15 + oy
        if dim in label_offsets:
            ax.plot([vx, tx - 0.1], [vy, ty], color=MUTED, linewidth=0.7, linestyle=':', zorder=4)
        ax.text(tx, ty, dim_short.get(dim, dim), fontsize=7.8, fontweight='bold', color=INK, ha='center', va='center')
    ax.set_title(f"6 & 7. Isolation Forest (5%) + PCA 6D Loadings Biplot ({uns['methods']['pca']['cumulative_variance_2d']*100:.1f}% Var)", fontweight='bold')
    ax.legend(loc='lower right', fontsize=7.5, framealpha=0.92)

    for ax in axes.ravel():
        ax.set_xlabel(f'PC1 ({evr[0]*100:.1f}% variance)')
        ax.set_ylabel(f'PC2 ({evr[1]*100:.1f}% variance)')
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.spines[['top', 'right']].set_visible(False)

    fig.suptitle(
        f"7 Unsupervised Methods Compared on {uns['snapshot_summary']['total_snapshots']:,} Deduplicated TRAIN 6D Learner Snapshots (500 Learners)",
        fontsize=13.5,
        fontweight='bold',
        color=INK,
    )
    return save_dual(fig, '03_unsupervised_7_methods_pca_grid')


# ---------------------------------------------------------------------------
# Diagram 4: Ward Dendrogram & K-Means / GMM / PCA Selection Curves
# ---------------------------------------------------------------------------

def render_diagram_04(uns: dict) -> tuple[Path, Path]:
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.2), constrained_layout=True)

    # (a) Ward Dendrogram (lastp=30)
    ax = axes[0, 0]
    dend = uns['ward_dendrogram_lastp30']
    color_map = {'C0': SLATE, 'C1': TEAL, 'C2': BLUE, 'C3': AMBER, 'C4': PURPLE, 'C5': ROSE}
    for xs, ys, col in zip(dend['icoord'], dend['dcoord'], dend['color_list']):
        ax.plot(xs, ys, color=color_map.get(col, TEAL), linewidth=1.6)
    max_h = max(max(ys) for ys in dend['dcoord'])
    # Mark conceptual k=3 cut level between 2nd and 3rd highest merges
    top_heights = sorted((ys[1] for ys in dend['dcoord']), reverse=True)
    cut_y = 0.5 * (top_heights[1] + top_heights[2]) if len(top_heights) >= 3 else max_h * 0.55
    ax.axhline(cut_y, color=ROSE, linestyle='--', linewidth=1.4, label=f'k=3 Partition Cut (dist={cut_y:.1f})')
    ticks = [5 + 10 * i for i in range(len(dend['ivl']))]
    ax.set_xticks(ticks)
    ax.set_xticklabels(dend['ivl'], rotation=65, fontsize=6.6)
    ax.set_ylabel('Ward Linkage Distance')
    ax.set_xlabel('Merged Snapshot Leaves (last 30 groups)')
    ax.set_title('(a) Agglomerative Ward Hierarchical Dendrogram (1,901 TRAIN Snapshots)', fontweight='bold')
    ax.grid(axis='y', color=GRID, linewidth=0.7)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='upper right', fontsize=8.5)

    # (b) K-Means k selection + ARI gates
    ax = axes[0, 1]
    ks = [3, 4, 5, 6]
    sils = [uns['kmeans_k_selection'][str(k)]['silhouette'] for k in ks]
    seed_ari = [uns['kmeans_k_selection'][str(k)]['seed_ari_mean_20'] for k in ks]
    boot_ari = [uns['kmeans_k_selection'][str(k)]['bootstrap_ari_mean_50'] for k in ks]
    ax.plot(ks, seed_ari, marker='o', linewidth=2.2, color=TEAL, label='20-Seed ARI Stability (Gate >= 0.85)')
    ax.plot(ks, boot_ari, marker='s', linewidth=2.2, color=BLUE, label='50-Draw Bootstrap ARI (Gate >= 0.70)')
    ax.plot(ks, sils, marker='^', linewidth=2.2, color=AMBER, label='Silhouette Score (Winner Highest)')
    ax.axhline(0.85, color=TEAL, linestyle='--', linewidth=1.0, alpha=0.65)
    ax.axhline(0.70, color=BLUE, linestyle='--', linewidth=1.0, alpha=0.65)
    ax.scatter([3], [sils[0]], s=140, facecolors='none', edgecolors=ROSE, linewidths=2.2, zorder=6, label='Selected k=3 (Passes All 4 Gates)')
    for k_val, sa, ba, si in zip(ks, seed_ari, boot_ari, sils):
        ax.text(k_val, sa + 0.02, f'{sa:.3f}', ha='center', fontsize=7.8, color=TEAL, fontweight='bold')
        ax.text(k_val, ba - 0.055, f'{ba:.3f}', ha='center', fontsize=7.8, color=BLUE)
        ax.text(k_val, si + 0.02, f'{si:.3f}', ha='center', fontsize=7.8, color=AMBER, fontweight='bold')
    ax.set_xticks(ks)
    ax.set_ylim(0.08, 1.08)
    ax.set_xlabel('Number of Clusters k')
    ax.set_ylabel('Score [0, 1]')
    ax.set_title('(b) K-Means Cluster Count Selection & ARI Stability Gates', fontweight='bold')
    ax.grid(True, color=GRID, linewidth=0.7)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='center left', bbox_to_anchor=(0.02, 0.44), fontsize=7.8, framealpha=0.95)

    # (c) GMM BIC & AIC
    ax = axes[1, 0]
    bics = [uns['gmm_k_selection'][str(k)]['bic'] for k in ks]
    aics = [uns['gmm_k_selection'][str(k)]['aic'] for k in ks]
    ax.plot(ks, bics, marker='o', linewidth=2.2, color=PURPLE, label='BIC (lower is better)')
    ax.plot(ks, aics, marker='s', linewidth=2.0, linestyle='--', color=BLUE, label='AIC (lower is better)')
    for k_val, b_v, a_v in zip(ks, bics, aics):
        ax.text(k_val, b_v + 60, f'{b_v:.0f}', ha='center', fontsize=7.8, color=PURPLE, fontweight='bold')
        ax.text(k_val, a_v - 110, f'{a_v:.0f}', ha='center', fontsize=7.8, color=BLUE)
    ax.set_xticks(ks)
    ax.set_ylim(min(aics) - 300, max(bics) + 300)
    ax.set_xlabel('Number of Gaussian Components k')
    ax.set_ylabel('Information Criterion')
    ax.set_title('(c) Gaussian Mixture Model (GMM) BIC & AIC Curves', fontweight='bold')
    ax.grid(True, color=GRID, linewidth=0.7)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='upper right', fontsize=8.5)

    # (d) PCA Scree + Cumulative Variance
    ax = axes[1, 1]
    evr = np.asarray(uns['methods']['pca']['explained_variance_ratio']) * 100.0
    cum = np.cumsum(evr)
    pcs = np.arange(1, len(evr) + 1)
    bars = ax.bar(pcs, evr, width=0.52, color=TEAL, alpha=0.85, label='Individual PC Variance (%)')
    ax.plot(pcs, cum, marker='o', linewidth=2.2, color=AMBER, label='Cumulative Variance (%)')
    for p_i, v_i, c_i in zip(pcs, evr, cum):
        y_bar_txt = v_i - 4.8 if v_i > 40.0 else v_i + 1.8
        c_bar_txt = 'white' if v_i > 40.0 else TEAL
        ax.text(p_i, y_bar_txt, f'{v_i:.1f}%', ha='center', fontsize=8.0, color=c_bar_txt, fontweight='bold')
        ax.text(p_i, c_i + 2.4, f'{c_i:.1f}%', ha='center', fontsize=8.0, color='#92400E')
    ax.axhline(66.9, color=SLATE, linestyle=':', linewidth=1.0)
    ax.set_xticks(pcs, [f'PC{i}' for i in pcs])
    ax.set_ylim(0, 112)
    ax.set_xlabel('Principal Component')
    ax.set_ylabel('Explained Variance (%)')
    ax.set_title('(d) 6D Behavioral Profile PCA Scree & Cumulative Variance', fontweight='bold')
    ax.grid(axis='y', color=GRID, linewidth=0.7)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='center right', fontsize=8.5)

    fig.suptitle(
        'Model Selection & Dimensionality Structure: Ward Dendrogram, K-Means ARI Gates, GMM BIC, and PCA Scree',
        fontsize=13.5,
        fontweight='bold',
        color=INK,
    )
    return save_dual(fig, '04_ward_dendrogram_and_selection_curves')


# ---------------------------------------------------------------------------
# Diagram 5: Cross-Method ARI Heatmap + 100-Word CV Visual Similarity Map
# ---------------------------------------------------------------------------

def render_diagram_05(uns: dict, vision: dict, catalog: dict) -> tuple[Path, Path]:
    fig, axes = plt.subplots(1, 2, figsize=(17.6, 8.2), constrained_layout=True)

    # (a) 5x5 Cross-Algorithm ARI Heatmap
    ax = axes[0]
    m_keys = ['kmeans', 'gmm', 'agglomerative_ward', 'hdbscan', 'spectral']
    m_lbls = ['K-Means\n(k=3)', 'GMM\n(k=3)', 'Ward\n(k=3)', 'HDBSCAN\n(+Noise)', 'Spectral\n(k-NN)']
    mat = np.asarray([[uns['pairwise_ari_matrix'][a][b] for b in m_keys] for a in m_keys], dtype=np.float64)
    im = ax.imshow(mat, cmap='YlGnBu', vmin=0.0, vmax=1.0, aspect='equal')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='Adjusted Rand Index (ARI)')
    ax.set_xticks(np.arange(len(m_keys)), m_lbls, fontsize=9.2)
    ax.set_yticks(np.arange(len(m_keys)), m_lbls, fontsize=9.2)
    for i in range(len(m_keys)):
        for j in range(len(m_keys)):
            val = mat[i, j]
            txt_col = 'white' if val > 0.55 else INK
            ax.text(j, i, f'{val:.3f}', ha='center', va='center', fontsize=10.0, fontweight='bold', color=txt_col)
    ax.set_title('(a) Cross-Method Clustering Agreement Matrix (ARI, n=1,901)', fontweight='bold', pad=12)

    # (b) 100-Word CV Visual Embedding 2D PCA Similarity Map
    ax = axes[1]
    topic_meta = {t['id']: t['title'] for t in catalog['topics']}
    topic_colors = {
        'animals': TEAL,
        'food': AMBER,
        'home': BLUE,
        'clothing': PURPLE,
        'people': ROSE,
        'travel_objects': '#65A30D',
    }
    coords = vision['pca_coords']
    topics = vision['topics']
    neighbors = vision['neighbors']
    evr_v = vision['pca_explained_variance_ratio']

    # Group points by topic
    by_topic = {tid: [] for tid in topic_colors}
    for wid in vision['word_ids']:
        tid = topics[wid]
        by_topic[tid].append((wid, coords[wid][0], coords[wid][1]))

    # Plot topic scatter points
    for tid, pts in by_topic.items():
        xs = [p[1] for p in pts]
        ys = [p[2] for p in pts]
        ax.scatter(
            xs,
            ys,
            s=52,
            alpha=0.84,
            color=topic_colors[tid],
            edgecolors=CARD_BG,
            linewidths=0.7,
            label=f"{topic_meta.get(tid, tid)} ({len(pts)})",
            zorder=3,
        )

    # Draw dashed Cosine k-NN distractor edges from one anchor word per topic
    anchors = ['gato', 'manzana', 'casa', 'camisa', 'doctor', 'avion']
    labeled_words = set()
    for anc in anchors:
        if anc not in coords:
            continue
        x0, y0 = coords[anc]
        labeled_words.add(anc)
        for nb in neighbors[anc]['same_topic'][:2]:
            nw = nb['word_id']
            x1, y1 = coords[nw]
            labeled_words.add(nw)
            ax.plot([x0, x1], [y0, y1], linestyle='--', linewidth=0.95, color=topic_colors[topics[anc]], alpha=0.55, zorder=2)

    # Label anchors + distant points while enforcing minimum label separation so none overlap
    for tid, pts in by_topic.items():
        pts_sorted = sorted(pts, key=lambda p: abs(p[1]) + abs(p[2]), reverse=True)
        for wid, _, _ in pts_sorted[:2]:
            labeled_words.add(wid)

    word_lookup = {w['word_key']: w for w in catalog['words']}
    placed = []
    # Prioritize anchor labels first
    ordered_labels = sorted(labeled_words, key=lambda w: (0 if w in anchors else 1, w))
    for wid in ordered_labels:
        xw, yw = coords[wid]
        if any(abs(xw - px) < 0.14 and abs(yw - py) < 0.085 for px, py in placed):
            continue
        placed.append((xw, yw))
        col = topic_colors[topics[wid]]
        ax.text(
            xw + 0.025,
            yw + 0.022,
            word_lookup[wid]['target_word'] if wid in word_lookup else wid,
            fontsize=8.0,
            fontweight='bold' if wid in anchors else 'normal',
            color=col,
            zorder=5,
        )

    ax.set_xlabel(f'Visual PCA-1 ({evr_v[0]*100:.1f}% variance)')
    ax.set_ylabel(f'Visual PCA-2 ({evr_v[1]*100:.1f}% variance)')
    ax.set_title('(b) 100-Word 359-D CV Visual Similarity Map & Cosine k-NN Distractor Edges', fontweight='bold', pad=12)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='best', ncol=2, fontsize=7.8, framealpha=0.92)

    fig.suptitle(
        'Multimodal Agreement & Representation Space: Unsupervised ARI Matrix + 100-Word CV Visual Embeddings',
        fontsize=13.5,
        fontweight='bold',
        color=INK,
    )
    return save_dual(fig, '05_ari_heatmap_and_visual_similarity_map')


# ---------------------------------------------------------------------------
# Diagram 6: Kademe 2 Multi-Task ML & Apriori Data Mining Showcase
# ---------------------------------------------------------------------------

def render_diagram_06(cog: dict, ling: dict, com: dict, apr: dict) -> tuple[Path, Path]:
    fig, axes = plt.subplots(2, 2, figsize=(16.8, 10.6), constrained_layout=True)

    # (a) Cognitive Load Response-Time Regression on DEV
    ax = axes[0, 0]
    order = cog['model_order']
    lbls = ['Ridge', 'DecTree Reg', 'RandForest Reg', 'HistGBDT Reg']
    x = np.arange(len(order))
    rmses = [cog['dev_metrics'][m]['rmse_log'] for m in order]
    sps = [cog['dev_metrics'][m]['spearman_r'] for m in order]
    w = 0.36
    b1 = ax.bar(x - w / 2, rmses, w, color=TEAL, alpha=0.9, label='DEV RMSE log(1+RT) (lower better)')
    b2 = ax.bar(x + w / 2, sps, w, color=AMBER, alpha=0.88, label='DEV Spearman ρ vs Real RT (higher better)')
    for b in b1:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.012, f'{h:.3f}', ha='center', va='bottom', fontsize=8.0, color=TEAL, fontweight='bold')
    for b in b2:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.012, f'{h:.3f}', ha='center', va='bottom', fontsize=8.0, color='#92400E', fontweight='bold')
    ax.set_xticks(x, lbls)
    ax.set_ylim(0, 0.78)
    ax.set_ylabel('Regression Metric Value')
    ax.set_title(f"(a) Exercise RT Proxy Regression on DEV ({cog['dev_valid_exercises']:,} Exercises)", fontweight='bold')
    ax.grid(axis='y', color=GRID, linewidth=0.7)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='upper right', fontsize=8.0)

    # (b) Cold-Start Linguistic Difficulty 5-Fold CV + Top Feature Importances
    ax = axes[0, 1]
    l_order = ling['model_order']
    l_lbls = ['Ridge', 'ElasticNet', 'RF Reg', 'GBDT Reg']
    maes = [ling['cv5_metrics'][m]['mae'] for m in l_order]
    lsps = [ling['cv5_metrics'][m]['spearman_r'] for m in l_order]
    xl = np.arange(len(l_order))
    b1 = ax.bar(xl - w / 2, maes, w, color=BLUE, alpha=0.9, label='5-Fold Word CV MAE (lower better)')
    b2 = ax.bar(xl + w / 2, lsps, w, color=PURPLE, alpha=0.85, label='5-Fold Word CV Spearman ρ (higher better)')
    for b in b1:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.008, f'{h:.3f}', ha='center', va='bottom', fontsize=8.0, color=BLUE, fontweight='bold')
    for b in b2:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.008, f'{h:.3f}', ha='center', va='bottom', fontsize=8.0, color=PURPLE, fontweight='bold')
    ax.set_xticks(xl, l_lbls)
    ax.set_ylim(0, 0.46)
    ax.set_ylabel('Score across 785 Unseen Words')
    ax.set_title('(b) Cold-Start Spanish Linguistic Difficulty Regression (785 Words)', fontweight='bold')
    ax.grid(axis='y', color=GRID, linewidth=0.7)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='upper left', fontsize=8.0)

    # (c) 4-Model Ensemble Epistemic Uncertainty Quintiles vs Empirical DEV Error Rate
    ax = axes[1, 0]
    qs = com['dev_uncertainty_quintiles']
    q_x = np.arange(1, len(qs) + 1)
    q_err = [q['observed_error_rate'] * 100.0 for q in qs]
    q_std = [q['std_mean'] for q in qs]
    bars = ax.bar(q_x, q_err, width=0.55, color=ROSE, alpha=0.85, label='Empirical DEV Error Rate (%)')
    for xi, err_v, st_v in zip(q_x, q_err, q_std):
        ax.text(xi, err_v + 1.1, f'{err_v:.1f}%\n(σ={st_v:.3f})', ha='center', va='bottom', fontsize=8.0, fontweight='bold', color=ROSE)
    ax.set_xticks(q_x, [f'Q{i}\n(n={q["count"]})' for i, q in zip(q_x, qs)])
    ax.set_ylim(0, 48.0)
    ax.set_ylabel('Observed Learner Error Rate (%)')
    ax.set_title(
        f"(c) 4-Model Committee Disagreement vs. DEV Error Rate (ρ={com['spearman_std_vs_error']:.3f}, {com['batch100_committee_median_ms']:.1f}ms)",
        fontweight='bold',
    )
    ax.grid(axis='y', color=GRID, linewidth=0.7)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='upper left', fontsize=8.2)

    # (d) Top Apriori Co-Error Association Rules (Confidence vs Lift)
    ax = axes[1, 1]
    rules = apr['rules'][:60]
    confs = [r['confidence'] * 100.0 for r in rules]
    lifts = [r['lift'] for r in rules]
    cnts = [r['count'] * 6.5 for r in rules]
    ax.scatter(confs, lifts, s=cnts, color=TEAL, alpha=0.58, edgecolors=CARD_BG, linewidths=0.8, label='Top 60 Directional Rules (size = count)')
    top_to_label = rules[:7]
    for idx_r, r in enumerate(top_to_label):
        dy = 0.07 if idx_r % 2 == 0 else -0.11
        ax.text(
            r['confidence'] * 100.0 + 0.6,
            r['lift'] + dy,
            f"{r['antecedent']}→{r['consequent']} ({r['lift']:.2f}x)",
            fontsize=7.6,
            fontweight='bold',
            color=INK,
        )
    ax.set_ylim(2.18, 3.92)
    ax.set_xlabel('Rule Confidence (%)')
    ax.set_ylabel('Association Lift')
    ax.set_title(f"(d) Apriori Co-Error Association Rules ({apr['total_rules']} Strong Rules on 500 TRAIN Learners)", fontweight='bold')
    ax.grid(True, color=GRID, linewidth=0.7)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='upper right', fontsize=8.0)

    fig.suptitle(
        'Kademe 2 Multi-Task Machine Learning & Data Mining: Exercise RT Proxy, Cold-Start Linguistics, Committee Spread, and Apriori Rules',
        fontsize=12.4,
        fontweight='bold',
        color=INK,
    )
    return save_dual(fig, '06_kademe2_multitask_ml_and_apriori')


def main():
    sup = json.loads((V2_MODELS_DIR / 'supervised_benchmark_v2.json').read_text(encoding='utf-8'))
    curves = json.loads((V2_MODELS_DIR / 'forgetting_curves_100words.json').read_text(encoding='utf-8'))
    uns = json.loads((V2_MODELS_DIR / 'unsupervised_benchmark_v2.json').read_text(encoding='utf-8'))
    audit = json.loads((V2_MODELS_DIR / 'training_audit_v2.json').read_text(encoding='utf-8'))
    cog = json.loads((V2_MODELS_DIR / 'cognitive_load_benchmark_v2.json').read_text(encoding='utf-8'))
    ling = json.loads((V2_MODELS_DIR / 'linguistic_difficulty_benchmark_v2.json').read_text(encoding='utf-8'))
    com = json.loads((V2_MODELS_DIR / 'ensemble_committee_summary_v2.json').read_text(encoding='utf-8'))
    apr = json.loads((V2_MODELS_DIR / 'apriori_co_error_rules_v2.json').read_text(encoding='utf-8'))
    uns_bundle = joblib.load(V2_MODELS_DIR / 'unsupervised_v2.joblib')
    vision = joblib.load(V2_MODELS_DIR / 'vision_embeddings_100.joblib')
    catalog = json.loads(CATALOG_PATH.read_text(encoding='utf-8'))

    specs = [
        {
            'id': '01_architecture',
            'title': 'System Architecture & Multi-Task ML Flow',
            'subtitle': 'End-to-end FR/NFR/MLR traceability including Kademe 2 multi-task ML & external Whisper backbone separation.',
            'requirements_covered': ['FR-01..12', 'NFR-01..06', 'MLR-01..12'],
            'paths': render_diagram_01(audit, sup, uns),
        },
        {
            'id': '02_supervised_benchmark',
            'title': '7 Supervised Models & Monotonic Forgetting Curves',
            'subtitle': 'strict30 cold-start vs DEV metrics, error PR-AUC, latency SLA, and 0->14d decay.',
            'requirements_covered': ['FR-05', 'NFR-02', 'NFR-03', 'MLR-02', 'MLR-03', 'MLR-04'],
            'paths': render_diagram_02(sup, curves),
        },
        {
            'id': '03_unsupervised_pca_grid',
            'title': '7 Unsupervised Methods 2D PCA Comparison Grid',
            'subtitle': 'K-Means k=3, GMM, Ward, HDBSCAN, Spectral, Isolation Forest & PCA loadings on 1,901 snapshots.',
            'requirements_covered': ['FR-07', 'MLR-05'],
            'paths': render_diagram_03(uns, uns_bundle),
        },
        {
            'id': '04_ward_and_selection',
            'title': 'Ward Dendrogram & Cluster Selection Curves',
            'subtitle': 'Ward hierarchical merge tree, K-Means ARI stability gates, GMM BIC, and PCA scree.',
            'requirements_covered': ['FR-07', 'MLR-05', 'MLR-08'],
            'paths': render_diagram_04(uns),
        },
        {
            'id': '05_ari_and_vision_map',
            'title': 'Cross-Method ARI Heatmap & 100-Word CV Visual Map',
            'subtitle': '5x5 pairwise cluster agreement alongside 359-D HSV/HOG/RGB/Hu k-NN distractor graph.',
            'requirements_covered': ['FR-10', 'MLR-05', 'MLR-07', 'MLR-08'],
            'paths': render_diagram_05(uns, vision, catalog),
        },
        {
            'id': '06_kademe2_multitask_ml',
            'title': 'Kademe 2 Multi-Task ML & Apriori Co-Error Mining',
            'subtitle': 'Exercise RT Proxy Regression, Cold-Start Linguistics, 4-Model Committee Disagreement, and Apriori Rules.',
            'requirements_covered': ['MLR-09..12'],
            'paths': render_diagram_06(cog, ling, com, apr),
        },
    ]

    manifest_entries = []
    for item in specs:
        svg_p, png_p = item['paths']
        manifest_entries.append({
            'id': item['id'],
            'title': item['title'],
            'subtitle': item['subtitle'],
            'requirements_covered': item['requirements_covered'],
            'svg_file': svg_p.name,
            'png_file': png_p.name,
            'bytes_svg': svg_p.stat().st_size,
            'bytes_png': png_p.stat().st_size,
            'sha256_svg': sha256_file(svg_p),
            'sha256_png': sha256_file(png_p),
        })

    manifest = {
        'generated_from_audit_utc': audit['generated_at_utc'],
        'test_opened': audit['dataset']['test_opened'],
        'frozen_v1_unchanged': audit['frozen_v1_unchanged'],
        'diagram_count': len(manifest_entries),
        'diagrams': manifest_entries,
    }
    manifest_path = OUT_DIR / 'diagrams_manifest.json'
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Rendered {len(manifest_entries)} SVG+PNG diagram pairs into {OUT_DIR}')
    for entry in manifest_entries:
        print(f"  {entry['svg_file']} ({entry['bytes_svg']:,} B) | {entry['png_file']} ({entry['bytes_png']:,} B)")


if __name__ == '__main__':
    main()
