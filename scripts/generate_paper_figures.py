#!/usr/bin/env python3
"""
scripts/generate_paper_figures.py

Generates publication-quality figures for the attention masking study:
1. Fig 1: Inverse Scaling & Rare-Word Masking across 18 LMs
2. Fig 2: The Attention Masking Spectrum across 18 LMs (Horizontal Bar Profile)
3. Fig 3: Perplexity vs. Psycholinguistic Fit Orthogonality
4. Fig 4: Condition x Model Architecture Scaling Heatmap

All figures are exported in both vector PDF (for LaTeX/Overleaf) and 300 DPI PNG.
"""

import os
import glob
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
from scipy import stats

# -----------------------------------------------------------------------------
# Configuration and Metadata
# -----------------------------------------------------------------------------

MODEL_METADATA = {
    'gpt2': {'name': 'GPT-2 (124M)', 'family': 'GPT-2', 'params': 124e6, 'color': '#2b5c8f', 'marker': 'o'},
    'gpt2_medium': {'name': 'GPT-2 Med (355M)', 'family': 'GPT-2', 'params': 355e6, 'color': '#3b78b8', 'marker': 's'},
    'gpt2_large': {'name': 'GPT-2 Lg (774M)', 'family': 'GPT-2', 'params': 774e6, 'color': '#5c9ce6', 'marker': '^'},
    'gpt2_xl': {'name': 'GPT-2 XL (1.5B)', 'family': 'GPT-2', 'params': 1560e6, 'color': '#1a3b5c', 'marker': 'D'},
    
    'pythia_70m': {'name': 'Pythia (70M)', 'family': 'Pythia', 'params': 70e6, 'color': '#8856a7', 'marker': 'o'},
    'pythia_160m': {'name': 'Pythia (160M)', 'family': 'Pythia', 'params': 160e6, 'color': '#9e9ac8', 'marker': 's'},
    'pythia_410m': {'name': 'Pythia (410M)', 'family': 'Pythia', 'params': 410e6, 'color': '#6a51a3', 'marker': '^'},
    'pythia_1_4b': {'name': 'Pythia (1.4B)', 'family': 'Pythia', 'params': 1400e6, 'color': '#4a1486', 'marker': 'D'},
    'pythia_2_8b': {'name': 'Pythia (2.8B)', 'family': 'Pythia', 'params': 2909e6, 'color': '#3f007d', 'marker': 'P'},
    'pythia_6_9b': {'name': 'Pythia (6.9B)', 'family': 'Pythia', 'params': 6992e6, 'color': '#25004d', 'marker': 'v'},
    
    'qwen2_5_0_5b': {'name': 'Qwen2.5 (0.5B)', 'family': 'Qwen2.5', 'params': 490e6, 'color': '#d95f02', 'marker': 'o'},
    'qwen2_5_1_5b': {'name': 'Qwen2.5 (1.5B)', 'family': 'Qwen2.5', 'params': 1540e6, 'color': '#fe9929', 'marker': 's'},
    'qwen2_5_3b': {'name': 'Qwen2.5 (3B)', 'family': 'Qwen2.5', 'params': 3090e6, 'color': '#993404', 'marker': '^'},
    'qwen2_5_7b': {'name': 'Qwen2.5 (7B)', 'family': 'Qwen2.5', 'params': 7616e6, 'color': '#662506', 'marker': 'D'},

    'qwen3_0_6b_base': {'name': 'Qwen3 (0.6B)', 'family': 'Qwen3', 'params': 596e6, 'color': '#66c2a5', 'marker': 'o'},
    'qwen3_1_7b_base': {'name': 'Qwen3 (1.7B)', 'family': 'Qwen3', 'params': 1721e6, 'color': '#2ca25f', 'marker': 's'},
    'qwen3_4b_base': {'name': 'Qwen3 (4B)', 'family': 'Qwen3', 'params': 4022e6, 'color': '#1b9e77', 'marker': '^'},
    'qwen3_8b_base': {'name': 'Qwen3 (8B)', 'family': 'Qwen3', 'params': 8191e6, 'color': '#006d2c', 'marker': 'D'},
}

FAMILY_COLORS = {
    'GPT-2': '#2b5c8f',
    'Pythia': '#7570b3',
    'Qwen2.5': '#d95f02',
    'Qwen3': '#1b9e77'
}

CONDITION_CATEGORIES = {
    'content_words': 'Broad Class',
    'function_words': 'Broad Class',

    'nouns': 'Part of Speech',
    'common_nouns': 'Part of Speech',
    'proper_nouns': 'Part of Speech',
    'verbs': 'Part of Speech',
    'lexical_verbs': 'Part of Speech',
    'aux_verbs': 'Part of Speech',
    'determiners': 'Part of Speech',
    'prepositions': 'Part of Speech',
    'pronouns': 'Part of Speech',
    'adjectives': 'Part of Speech',
    'adverbs': 'Part of Speech',
    'conjunctions': 'Part of Speech',

    'syntactic_heads': 'Dependency Role',
    'modifiers': 'Dependency Role',
    'subjects': 'Dependency Role',
    'objects': 'Dependency Role',
    'syntactic_roots': 'Dependency Role',

    'deep_tree': 'Tree Depth',
    'shallow_tree': 'Tree Depth',

    'rare_words': 'Frequency & Meaning',
    'frequent_words': 'Frequency & Meaning',
    'abstract_words': 'Frequency & Meaning',
    'concrete_words': 'Frequency & Meaning',
}

CATEGORY_COLORS = {
    'Broad Class': '#e31a1c',
    'Part of Speech': '#33a02c',
    'Dependency Role': '#ff7f00',
    'Tree Depth': '#6a3d9a',
    'Frequency & Meaning': '#1f78b4',
}


def setup_matplotlib():
    """Configure matplotlib for publication-quality output."""
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
        'mathtext.fontset': 'dejavusans',
        'font.size': 10,
        'axes.labelsize': 11,
        'axes.titlesize': 12,
        'xtick.labelsize': 9.5,
        'ytick.labelsize': 9.5,
        'legend.fontsize': 9.5,
        'figure.titlesize': 13,
        'axes.linewidth': 0.8,
        'grid.linewidth': 0.5,
        'lines.linewidth': 1.6,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    })


def load_data(output_dir: str):
    """Load synthesis data and baselines."""
    synth_path = os.path.join(output_dir, 'heldout/cross_model_heldout_synthesis_18models.csv')
    if not os.path.exists(synth_path):
        raise FileNotFoundError(f"Synthesis file not found at: {synth_path}")
    
    synth_df = pd.read_csv(synth_path)
    # Keep the 25 core linguistic conditions evaluated uniformly across all 18 models
    synth_df = synth_df[synth_df['condition'].isin(CONDITION_CATEGORIES)].copy()
    
    # Load baselines (unmasked ppl and unmasked delta_ll)
    baselines = {}
    for m in synth_df['model'].unique():
        ppl_file = os.path.join(output_dir, f'perplexity_summary_{m}.csv')
        df_ppl = pd.read_csv(ppl_file)
        unm_ppl = df_ppl[df_ppl['condition'] == 'unmasked']['perplexity'].values[0]
        
        lmm_files = glob.glob(os.path.join(output_dir, f'heldout/{m}/lmm_results/*.csv'))
        if not lmm_files:
            raise FileNotFoundError(f"LMM results not found for model: {m}")
        df_lmm = pd.read_csv(lmm_files[0])
        unm_dll = df_lmm[df_lmm['metric_tested'] == 'surprisal_unmasked']['delta_ll'].values[0]
        
        baselines[m] = {
            'model': m,
            'unmasked_ppl': unm_ppl,
            'unmasked_dll': unm_dll,
            'params': MODEL_METADATA[m]['params'],
            'family': MODEL_METADATA[m]['family'],
            'display_name': MODEL_METADATA[m]['name']
        }
    
    base_df = pd.DataFrame.from_dict(baselines, orient='index')
    
    # Add metadata to synth_df
    synth_df['params'] = synth_df['model'].map(lambda m: MODEL_METADATA[m]['params'])
    synth_df['family'] = synth_df['model'].map(lambda m: MODEL_METADATA[m]['family'])
    synth_df['display_name'] = synth_df['model'].map(lambda m: MODEL_METADATA[m]['name'])
    synth_df['category'] = synth_df['condition'].map(lambda c: CONDITION_CATEGORIES.get(c, 'Other'))
    
    return synth_df, base_df


# -----------------------------------------------------------------------------
# Figure 1: The Model Scaling Paradox & Resolution via Rare-Word Masking
# -----------------------------------------------------------------------------

def plot_figure_1(synth_df: pd.DataFrame, base_df: pd.DataFrame, fig_dir: str):
    """
    Fig 1: Single-panel inverse scaling plot comparing Unmasked baseline
    vs. Masked Rare Words across 18 language models.
    """
    fig, ax = plt.subplots(1, 1, figsize=(8.8, 5.6))

    families = ['GPT-2', 'Pythia', 'Qwen2.5', 'Qwen3']
    rare_df = synth_df[synth_df['condition'] == 'rare_words'].copy()

    for fam in families:
        color = FAMILY_COLORS[fam]

        fam_base = base_df[base_df['family'] == fam].sort_values('params')
        fam_rare = rare_df[rare_df['family'] == fam].sort_values('params')

        # Unmasked Baseline (Dashed, open circle)
        ax.plot(fam_base['params'] / 1e6, fam_base['unmasked_dll'],
                color=color, linestyle='--', marker='o', markerfacecolor='white',
                markeredgewidth=1.8, markersize=7, alpha=0.9, linewidth=1.8)

        # Rare Words Masked (Solid, filled star)
        ax.plot(fam_rare['params'] / 1e6, fam_rare['target_dll'],
                color=color, linestyle='-', marker='*', markersize=10.5,
                linewidth=2.3)

    ax.set_xscale('log')
    ax.set_xlabel('Model Parameters (Millions, log scale)', fontweight='bold')
    ax.set_ylabel(r'Psycholinguistic Fit ($\Delta LL$)', fontweight='bold')
    ax.set_title(f'Inverse Scaling & Rare-Word Masking Across {len(base_df)} Language Models',
                 fontweight='bold', loc='left', pad=10)
    ax.grid(True, which='both', linestyle='--', alpha=0.35)
    ax.xaxis.set_major_formatter(ticker.ScalarFormatter())
    ax.set_xticks([70, 150, 400, 1000, 3000, 8000])
    ax.set_xticklabels(['70M', '150M', '400M', '1B', '3B', '8B'])

    y_lo = min(14.0, float(min(base_df['unmasked_dll'].min(), rare_df['target_dll'].min())) - 6.0)
    y_hi = max(80.0, float(max(base_df['unmasked_dll'].max(), rare_df['target_dll'].max())) + 10.0)
    ax.set_ylim(y_lo, y_hi)

    # Legends placed cleanly in opposite corners
    leg_lines = [
        plt.Line2D([0], [0], color='#333333', linestyle='-', marker='*', markersize=9.5,
                   label='Masked Rare Words'),
        plt.Line2D([0], [0], color='#333333', linestyle='--', marker='o', markerfacecolor='white',
                   markeredgewidth=1.6, markersize=6.2, label='Unmasked Baseline'),
    ]
    leg_cond = ax.legend(handles=leg_lines, title='Condition', loc='lower left',
                         frameon=True, framealpha=0.94, fontsize=8.8, title_fontsize=9.2)
    ax.add_artist(leg_cond)

    leg_fam = [
        plt.Line2D([0], [0], marker='s', color='w', markerfacecolor=FAMILY_COLORS['GPT-2'], markersize=8, label='GPT-2 (124M–1.5B)'),
        plt.Line2D([0], [0], marker='s', color='w', markerfacecolor=FAMILY_COLORS['Pythia'], markersize=8, label='Pythia (70M–6.9B)'),
        plt.Line2D([0], [0], marker='s', color='w', markerfacecolor=FAMILY_COLORS['Qwen2.5'], markersize=8, label='Qwen2.5 (0.5B–7B)'),
        plt.Line2D([0], [0], marker='s', color='w', markerfacecolor=FAMILY_COLORS['Qwen3'], markersize=8, label='Qwen3 (0.6B–8B)'),
    ]
    ax.legend(handles=leg_fam, title='Model Family', loc='upper right',
              frameon=True, framealpha=0.94, fontsize=8.6, title_fontsize=9.2)

    plt.tight_layout()

    os.makedirs(fig_dir, exist_ok=True)
    fig_path_pdf = os.path.join(fig_dir, 'fig1_scaling_paradox_resolution.pdf')
    fig_path_png = os.path.join(fig_dir, 'fig1_scaling_paradox_resolution.png')
    fig.savefig(fig_path_pdf)
    fig.savefig(fig_path_png)
    plt.close(fig)
    print(f"Generated: {fig_path_pdf} and {fig_path_png}")


# -----------------------------------------------------------------------------
# Figure 2: The Attention Masking Spectrum across 18 Language Models
# -----------------------------------------------------------------------------

def plot_figure_2(synth_df: pd.DataFrame, fig_dir: str):
    """
    Fig 2: Horizontal Bar Profile showing the 18-model mean Diff vs. Unmasked ± 1 SD
    across all 25 conditions, color-coded by linguistic group.
    """
    agg = synth_df.groupby('condition').agg(
        mean_diff=('diff_vs_unmasked', 'mean'),
        std_diff=('diff_vs_unmasked', 'std'),
        count=('diff_vs_unmasked', 'count'),
        mean_pct=('pct_masked', 'mean'),
        category=('category', 'first')
    ).reset_index()

    agg = agg.sort_values('mean_diff', ascending=True).reset_index(drop=True)  # bottom to top

    fig, ax = plt.subplots(figsize=(10.5, 9.2))

    x_min = min(-25.0, float((agg['mean_diff'] - agg['std_diff']).min()) - 10.0)
    x_max = max(25.0, float((agg['mean_diff'] + agg['std_diff']).max()) + 10.0)

    # Shading regions
    ax.axvspan(0, x_max, color='#e5f5e0', alpha=0.35, label='Beneficial to Mask (Improves over Unmasked)')
    ax.axvspan(x_min, 0, color='#fee0d2', alpha=0.35, label='Harmful to Mask (Degrades below Unmasked)')
    ax.axvline(0, color='black', linewidth=1.0, linestyle='-')

    y_pos = np.arange(len(agg))
    colors = [CATEGORY_COLORS.get(cat, '#7f7f7f') for cat in agg['category']]

    bars = ax.barh(y_pos, agg['mean_diff'], xerr=agg['std_diff'],
                   align='center', color=colors, alpha=0.88, edgecolor='black',
                   linewidth=0.8, capsize=3.5, error_kw={'elinewidth': 1.2, 'ecolor': '#333333'})

    # Display names for conditions
    def format_condition_label(c):
        return c.replace('_', ' ').capitalize()

    labels = [format_condition_label(c) for c in agg['condition']]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontweight='medium')
    ax.set_xlabel(r'Mean Psycholinguistic Fit Change vs. Unmasked ($\Delta LL_{\mathrm{masked}} - \Delta LL_{\mathrm{unmasked}} \pm 1\ \mathrm{SD}$)', fontweight='bold')
    ax.set_title('Mean Masking Effect per Category Across 18 Language Models',
                 fontweight='bold', loc='left', pad=12)
    ax.grid(True, axis='x', linestyle='--', alpha=0.4)
    ax.set_xlim(x_min, x_max)

    # Print value text next to each bar
    pad_x = (x_max - x_min) * 0.012
    for idx, (val, sd) in enumerate(zip(agg['mean_diff'], agg['std_diff'])):
        if val >= 0:
            ax.text(val + sd + pad_x, idx, f'+{val:.1f}', va='center', ha='left', fontsize=8.5, fontweight='bold', color='#1a3b5c')
        else:
            ax.text(val - sd - pad_x, idx, f'{val:.1f}', va='center', ha='right', fontsize=8.5, fontweight='bold', color='#882222')
            
    # Category Legend
    cat_handles = [
        plt.Line2D([0], [0], marker='s', color='w', markerfacecolor=col, markersize=9, label=cat)
        for cat, col in CATEGORY_COLORS.items()
    ]
    leg_cat = ax.legend(handles=cat_handles, title='Linguistic Group', loc='lower right',
                        frameon=True, framealpha=0.92, fontsize=8.5, title_fontsize=9.2)
    ax.add_artist(leg_cat)

    plt.tight_layout()
    
    os.makedirs(fig_dir, exist_ok=True)
    fig_path_pdf = os.path.join(fig_dir, 'fig2_attention_masking_spectrum.pdf')
    fig_path_png = os.path.join(fig_dir, 'fig2_attention_masking_spectrum.png')
    fig.savefig(fig_path_pdf)
    fig.savefig(fig_path_png)
    plt.close(fig)
    print(f"Generated: {fig_path_pdf} and {fig_path_png}")


# -----------------------------------------------------------------------------
# Figure 3: Perplexity vs. Psycholinguistic Fit Orthogonality
# -----------------------------------------------------------------------------

def plot_figure_3(synth_df: pd.DataFrame, base_df: pd.DataFrame, fig_dir: str):
    """
    Fig 3: Single-panel scatter plot of ΔLL vs Perplexity (log scale) across all 450 masked evaluations,
    reporting Spearman rank correlation and its p-value.
    """
    fig, ax = plt.subplots(1, 1, figsize=(7.8, 5.2))

    x = synth_df['target_ppl']
    y = synth_df['target_dll']
    rho, p_spear = stats.spearmanr(x, y)

    for fam in ['GPT-2', 'Pythia', 'Qwen2.5', 'Qwen3']:
        fam_df = synth_df[synth_df['family'] == fam]
        ax.scatter(fam_df['target_ppl'], fam_df['target_dll'],
                   color=FAMILY_COLORS[fam], alpha=0.68, edgecolors='none',
                   s=36, label=fam)

    ax.set_xscale('log', base=2)
    ax.set_xticks([8, 16, 32, 64, 128, 256, 512])
    ax.set_xticklabels(['8', '16', '32', '64', '128', '256', '512'])
    ax.set_xlabel('Language Model Perplexity (log scale)', fontweight='bold')
    ax.set_ylabel(r'Psycholinguistic Fit ($\Delta LL$)', fontweight='bold')
    ax.set_title(f'Perplexity vs. Reading-Time Alignment ($N = {len(synth_df)}$)', fontweight='bold', loc='left', pad=10)
    ax.grid(True, which='both', linestyle='--', alpha=0.35)
    ax.legend(title='Model Family', loc='upper right', frameon=True, framealpha=0.92, fontsize=8.8, title_fontsize=9.2)

    p_str = '< 10^{-5}' if p_spear < 1e-5 else f'= {p_spear:.3f}'
    textstr = '\n'.join((
        r'$\mathrm{Spearman}\ \rho = ' + f'{rho:+.3f}$',
        r'$p ' + p_str + r'$'
    ))
    props = dict(boxstyle='round,pad=0.5', facecolor='#f8f9fa', edgecolor='#cccccc', alpha=0.92)
    ax.text(0.96, 0.70, textstr, transform=ax.transAxes, fontsize=9.0,
            verticalalignment='top', horizontalalignment='right', bbox=props)

    plt.tight_layout()

    os.makedirs(fig_dir, exist_ok=True)
    fig_path_pdf = os.path.join(fig_dir, 'fig3_ppl_dll_orthogonality.pdf')
    fig_path_png = os.path.join(fig_dir, 'fig3_ppl_dll_orthogonality.png')
    fig.savefig(fig_path_pdf)
    fig.savefig(fig_path_png)
    plt.close(fig)
    print(f"Generated: {fig_path_pdf} and {fig_path_png}")


# -----------------------------------------------------------------------------
# Figure 4: Condition x Model Architecture Scaling Heatmap
# -----------------------------------------------------------------------------

def plot_figure_4(synth_df: pd.DataFrame, fig_dir: str):
    """
    Fig 4: Comprehensive 2D Heatmap of diff_vs_unmasked across all 25 conditions (rows)
    and 18 models (columns, grouped by family and ordered by parameter count).
    """
    # Model order
    model_order = [
        'gpt2', 'gpt2_medium', 'gpt2_large', 'gpt2_xl',
        'pythia_70m', 'pythia_160m', 'pythia_410m', 'pythia_1_4b', 'pythia_2_8b', 'pythia_6_9b',
        'qwen2_5_0_5b', 'qwen2_5_1_5b', 'qwen2_5_3b', 'qwen2_5_7b',
        'qwen3_0_6b_base', 'qwen3_1_7b_base', 'qwen3_4b_base', 'qwen3_8b_base',
    ]
    
    # Condition order by mean diff_vs_unmasked descending
    mean_order = synth_df.groupby('condition')['diff_vs_unmasked'].mean().sort_values(ascending=False).index.tolist()
    
    # Pivot table
    pivot = synth_df.pivot(index='condition', columns='model', values='diff_vs_unmasked')
    pivot = pivot.reindex(index=mean_order, columns=model_order)
    
    # Column labels
    col_labels = [
        f"{MODEL_METADATA[m]['name']}" for m in model_order
    ]
    
    # Row labels
    row_labels = [c.replace('_', ' ').capitalize() for c in mean_order]
    
    fig, ax = plt.subplots(figsize=(15.5, 10.2))
    
    # Heatmap with diverging palette
    vmin = min(-20.0, float(np.floor(pivot.min().min() / 5.0) * 5.0))
    vmax = max(20.0, float(np.ceil(pivot.max().max() / 5.0) * 5.0))
    sns.heatmap(pivot, ax=ax, cmap='RdBu_r', center=0, vmin=vmin, vmax=vmax,
                annot=True, fmt='.1f', annot_kws={'size': 7.5, 'fontweight': 'medium'},
                cbar_kws={'label': r'Psycholinguistic Fit Change vs. Unmasked ($\Delta LL_{\mathrm{masked}} - \Delta LL_{\mathrm{unmasked}}$)', 'pad': 0.02},
                linewidths=0.5, linecolor='#e0e0e0')
    
    ax.set_xticklabels(col_labels, rotation=40, ha='right', fontweight='medium', fontsize=8.8)
    ax.set_yticklabels(row_labels, rotation=0, fontweight='medium', fontsize=8.8)
    ax.set_xlabel('Language Model Architecture & Parameter Scale', fontweight='bold', labelpad=8)
    ax.set_ylabel('Attention Masking Condition (Ordered by Mean Effect)', fontweight='bold', labelpad=8)
    ax.set_title(r'Attention Masking Effects ($\Delta LL_{\mathrm{masked}} - \Delta LL_{\mathrm{unmasked}}$) Across 18 Models',
                 fontweight='bold', loc='left', pad=32)
    
    # Add vertical divider lines between model families
    # GPT-2 (4 cols), Pythia (6 cols), Qwen2.5 (4 cols), Qwen3 (4 cols)
    ax.axvline(4, color='#111111', linewidth=1.8)
    ax.axvline(10, color='#111111', linewidth=1.8)
    ax.axvline(14, color='#111111', linewidth=1.8)
    
    # Family headers above heatmap
    ax.text(2.0, -0.35, 'GPT-2 Family', ha='center', va='bottom', fontweight='bold', fontsize=10, color='#1a3b5c')
    ax.text(7.0, -0.35, 'Pythia Family', ha='center', va='bottom', fontweight='bold', fontsize=10, color='#4a1486')
    ax.text(12.0, -0.35, 'Qwen2.5 Family', ha='center', va='bottom', fontweight='bold', fontsize=10, color='#993404')
    ax.text(16.0, -0.35, 'Qwen3 Family', ha='center', va='bottom', fontweight='bold', fontsize=10, color='#006d2c')
    
    plt.tight_layout()
    
    os.makedirs(fig_dir, exist_ok=True)
    fig_path_pdf = os.path.join(fig_dir, 'fig4_cross_model_heatmap.pdf')
    fig_path_png = os.path.join(fig_dir, 'fig4_cross_model_heatmap.png')
    fig.savefig(fig_path_pdf)
    fig.savefig(fig_path_png)
    plt.close(fig)
    print(f"Generated: {fig_path_pdf} and {fig_path_png}")


# -----------------------------------------------------------------------------
# Main Execution
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Generate publication-ready figures for attention masking study.")
    parser.add_argument('--output-dir', type=str, default='output',
                        help="Path to output directory containing heldout results (default: output)")
    parser.add_argument('--fig-dir', type=str, default='figures',
                        help="Directory to save generated figures (default: figures)")
    args = parser.parse_args()
    
    setup_matplotlib()
    
    print(f"Loading data from: {args.output_dir}")
    synth_df, base_df = load_data(args.output_dir)
    print(f"Loaded {len(synth_df)} condition evaluations across {len(base_df)} models.")
    
    print(f"Saving figures to: {args.fig_dir}")
    print("\n--- Generating Figure 1: Scaling Paradox & Resolution ---")
    plot_figure_1(synth_df, base_df, args.fig_dir)
    
    print("\n--- Generating Figure 2: Attention Masking Spectrum ---")
    plot_figure_2(synth_df, args.fig_dir)
    
    print("\n--- Generating Figure 3: Perplexity vs. Psycholinguistic Fit Orthogonality ---")
    plot_figure_3(synth_df, base_df, args.fig_dir)
    
    print("\n--- Generating Figure 4: Universal Condition x Model Architecture Scaling Heatmap ---")
    plot_figure_4(synth_df, args.fig_dir)
    
    print(f"\nAll publication figures successfully generated in {args.fig_dir}/ directory!")


if __name__ == '__main__':
    main()
