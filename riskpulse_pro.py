#!/usr/bin/env python3
"""
RiskPulse Pro — Enterprise Monte Carlo Simulation Platform
Author: Nikhil Dhand | Version: 2.0.0 | License: MIT

"Project is not governed by Time, cost and scope but risk
 associated with Time, cost and scope." -- Nikhil Dhand
"""
import streamlit as st
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import norm, weibull_min
from scipy.linalg import cholesky
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import io, json, base64, warnings, os
warnings.filterwarnings('ignore')

# ════════════════════════════════════════════════════════════════
# CONFIGURATION
# ════════════════════════════════════════════════════════════════
VERSION = "2.0.0"
DEFAULT_ITER = 10000
MAX_ITER = 100000
NAVY = '#1E3A8A'
NAVY_DARK = '#172554'
GOLD = '#F59E0B'
GOLD_LIGHT = '#FEF3C7'
GRAY_BG = '#F8FAFC'
GRAY_BORDER = '#E2E8F0'
SLATE = '#64748B'
RED = '#DC2626'
GREEN = '#16A34A'
TEAL = '#0D9488'
WHITE = '#FFFFFF'

COLORS_CHART = ['#1E3A8A','#F59E0B','#DC2626','#16A34A','#0D9488',
                '#7C3AED','#EA580C','#0284C7','#BE185D','#4F46E5']

# ════════════════════════════════════════════════════════════════
# DISTRIBUTION ENGINE — 7 DISTRIBUTION TYPES
# ════════════════════════════════════════════════════════════════
class DistributionEngine:
    """Supports: PERT, Triangular, Normal, Lognormal, Beta, Weibull, Markov."""

    @staticmethod
    def pert(rng, mn, ml, mx, lam=4, size=1):
        if mx <= mn: return np.full(size, ml)
        mu = (mn + lam * ml + mx) / (lam + 2)
        r = mx - mn
        a1 = ((mu - mn) * (2*ml - mn - mx)) / ((ml - mu) * r) if ml != mu else lam/2 + 1
        if a1 <= 0: a1 = 1.0
        b1 = a1 * (mx - mu) / (mu - mn) if (mu - mn) != 0 else 1.0
        if b1 <= 0: b1 = 1.0
        return mn + rng.beta(a1, b1, size) * r

    @staticmethod
    def triangular(rng, mn, ml, mx, size=1):
        if mx <= mn: return np.full(size, ml)
        return rng.triangular(mn, ml, mx, size)

    @staticmethod
    def normal(rng, mean, std, size=1):
        return rng.normal(mean, std, size)

    @staticmethod
    def lognormal(rng, mean, std, size=1):
        if std <= 0 or mean <= 0: return np.full(size, mean)
        sigma = np.sqrt(np.log(1 + (std/mean)**2))
        mu = np.log(mean) - 0.5 * sigma**2
        return rng.lognormal(mu, sigma, size)

    @staticmethod
    def beta_dist(rng, a, b, mn=0, mx=1, size=1):
        if a <= 0: a = 0.01
        if b <= 0: b = 0.01
        return mn + rng.beta(a, b, size) * (mx - mn)

    @staticmethod
    def weibull(rng, shape, scale, size=1):
        return scale * rng.weibull(shape, size)

    @staticmethod
    def markov_chain(rng, states, trans_matrix, steps, size=1):
        """Simple Markov chain impact model. Returns cumulative impact."""
        n_states = len(states)
        results = np.zeros(size)
        for s in range(size):
            current = 0
            total = 0.0
            for _ in range(steps):
                current = rng.choice(n_states, p=trans_matrix[current])
                total += states[current]
            results[s] = total
        return results

    @staticmethod
    def sample(rng, params, size=1):
        t = params.get('type', 'pert').lower()
        if t == 'pert':
            return DistributionEngine.pert(rng, params['min'], params['likely'], params['max'], size=size)
        elif t == 'triangular':
            return DistributionEngine.triangular(rng, params['min'], params['likely'], params['max'], size=size)
        elif t == 'normal':
            m = params.get('mean', params.get('likely', 0))
            s = params.get('std', (params.get('max',m) - params.get('min',m))/6 if 'max' in params else m*0.15)
            return DistributionEngine.normal(rng, m, s, size=size)
        elif t == 'lognormal':
            m = params.get('mean', params.get('likely', 0))
            s = params.get('std', m*0.3)
            return DistributionEngine.lognormal(rng, m, s, size=size)
        elif t == 'beta':
            return DistributionEngine.beta_dist(rng, params.get('alpha',2), params.get('beta_p',5),
                                                 params.get('min',0), params.get('max',1), size=size)
        elif t == 'weibull':
            sh = params.get('shape', 2.0)
            sc = params.get('scale', params.get('likely', 1.0))
            return DistributionEngine.weibull(rng, sh, sc, size=size)
        elif t == 'markov':
            states = params.get('states', [0, 0.05, 0.15, 0.30])
            tm = params.get('trans_matrix', [[0.7,0.2,0.08,0.02],[0.3,0.4,0.2,0.1],
                                              [0.1,0.3,0.4,0.2],[0.05,0.15,0.3,0.5]])
            steps = params.get('steps', 12)
            base = params.get('likely', params.get('mean', 100))
            impacts = DistributionEngine.markov_chain(rng, states, tm, steps, size=size)
            return base * (1 + impacts)
        else:
            return DistributionEngine.pert(rng, params.get('min',0), params.get('likely',0), params.get('max',0), size=size)


# ════════════════════════════════════════════════════════════════
# CORRELATION ENGINE — IMAN-CONOVER
# ════════════════════════════════════════════════════════════════
class CorrelationEngine:
    @staticmethod
    def apply(samples_matrix, corr_vector):
        n, p = samples_matrix.shape
        if corr_vector is None or len(corr_vector) != p:
            return samples_matrix
        target = np.eye(p)
        for i in range(p):
            for j in range(i+1, p):
                c = min(corr_vector[i], corr_vector[j])
                target[i,j] = c
                target[j,i] = c
        eigvals = np.linalg.eigvalsh(target)
        if np.any(eigvals < -1e-10):
            ev, evec = np.linalg.eigh(target)
            ev = np.maximum(ev, 1e-8)
            target = evec @ np.diag(ev) @ evec.T
        try:
            L = cholesky(target, lower=True)
        except Exception:
            return samples_matrix
        ranks = np.zeros_like(samples_matrix)
        for j in range(p):
            ranks[:, j] = stats.rankdata(samples_matrix[:, j])
        scores = norm.ppf(ranks / (n + 1))
        correlated = scores @ L.T
        result = np.zeros_like(samples_matrix)
        for j in range(p):
            sorted_orig = np.sort(samples_matrix[:, j])
            new_ranks = stats.rankdata(correlated[:, j]).astype(int) - 1
            result[:, j] = sorted_orig[new_ranks]
        return result


# ════════════════════════════════════════════════════════════════
# MONTE CARLO ENGINE
# ════════════════════════════════════════════════════════════════
class MonteCarloEngine:
    def __init__(self, iterations=DEFAULT_ITER, seed=None):
        self.iterations = iterations
        self.seed = seed
        self.rng = np.random.RandomState(seed)

    def run(self, activities, mode='cost'):
        n = self.iterations
        nA = len(activities)
        samples = np.zeros((n, nA))
        corr_vals = []

        for i, act in enumerate(activities):
            params = {
                'type': act.get('dist', 'pert'),
                'min': act.get('min', 0),
                'likely': act.get('likely', 0),
                'max': act.get('max', 0),
                'mean': act.get('likely', 0),
                'std': act.get('std', 0),
                'shape': act.get('shape', 2.0),
                'scale': act.get('scale', act.get('likely', 1)),
            }
            seed_i = self.seed + i if self.seed else None
            rng_i = np.random.RandomState(seed_i)
            samples[:, i] = DistributionEngine.sample(rng_i, params, size=n)
            corr_vals.append(act.get('corr', 0.0))

        if any(c > 0 for c in corr_vals):
            samples = CorrelationEngine.apply(samples, corr_vals)

        totals = np.sum(samples, axis=1)

        # Statistics
        def compute_stats(arr):
            return {
                'mean': np.mean(arr), 'median': np.median(arr), 'std': np.std(arr),
                'min': np.min(arr), 'max': np.max(arr),
                'skew': float(stats.skew(arr)), 'kurt': float(stats.kurtosis(arr)),
                'cv': np.std(arr)/np.mean(arr) if np.mean(arr) != 0 else 0,
                'p5': np.percentile(arr,5), 'p10': np.percentile(arr,10),
                'p25': np.percentile(arr,25), 'p50': np.percentile(arr,50),
                'p75': np.percentile(arr,75), 'p80': np.percentile(arr,80),
                'p90': np.percentile(arr,90), 'p95': np.percentile(arr,95),
            }

        total_stats = compute_stats(totals)

        # Per-activity stats
        act_stats = []
        for i, act in enumerate(activities):
            a = samples[:, i]
            act_stats.append({
                'name': act['name'],
                'mean': np.mean(a), 'p10': np.percentile(a,10),
                'p50': np.percentile(a,50), 'p90': np.percentile(a,90),
                'std': np.std(a),
            })

        # Deterministic baseline
        det = sum(a.get('likely', a.get('mean', (a.get('min',0)+a.get('max',0))/2)) for a in activities)

        # Tornado
        tornado = []
        for i, act in enumerate(activities):
            p10 = np.percentile(samples[:,i], 10)
            p90 = np.percentile(samples[:,i], 90)
            corr = corrcoef_fast(samples[:,i], totals)
            tornado.append({'name': act['name'], 'swing': abs(p90-p10), 'low': p10, 'high': p90, 'corr': corr})
        tornado.sort(key=lambda x: x['swing'], reverse=True)

        # Convergence
        conv = {'iters': [], 'means': [], 'stds': []}
        for c in np.linspace(100, n, 50, dtype=int):
            sl = totals[:c]
            conv['iters'].append(int(c))
            conv['means'].append(float(np.mean(sl)))
            conv['stds'].append(float(np.std(sl)))

        # Correlation matrix (top 10)
        top_idx = [activities.index(next(a for a in activities if a['name']==t['name'])) for t in tornado[:10]]
        corr_matrix = np.corrcoef(samples[:, top_idx].T) if len(top_idx) > 1 else np.array([[1.0]])
        corr_names = [tornado[i]['name'] for i in range(min(10, len(tornado)))]

        return {
            'samples': samples, 'totals': totals, 'stats': total_stats,
            'act_stats': act_stats, 'det': det, 'tornado': tornado,
            'convergence': conv, 'iterations': n, 'mode': mode,
            'corr_matrix': corr_matrix, 'corr_names': corr_names,
        }


def corrcoef_fast(a, b):
    ma, mb = np.mean(a), np.mean(b)
    num = np.sum((a-ma)*(b-mb))
    denom = np.sqrt(np.sum((a-ma)**2) * np.sum((b-mb)**2))
    return num/denom if denom != 0 else 0


# ════════════════════════════════════════════════════════════════
# FORMATTING HELPERS (UK/ISO)
# ════════════════════════════════════════════════════════════════
def fmt_num(v, dp=0):
    """Format number UK style: 1,234,567.89"""
    if dp == 0:
        return f"{v:,.0f}"
    return f"{v:,.{dp}f}"

def fmt_val(v, currency='', dp=0):
    """Format value with optional currency prefix."""
    return f"{currency}{fmt_num(v, dp)}"


# ════════════════════════════════════════════════════════════════
# CHART ENGINE — 8 CHART TYPES
# ════════════════════════════════════════════════════════════════
def chart_style():
    plt.rcParams.update({
        'figure.facecolor': WHITE, 'axes.facecolor': '#FAFBFC',
        'axes.edgecolor': '#D1D5DB', 'axes.grid': True,
        'grid.alpha': 0.25, 'grid.color': '#E5E7EB',
        'font.family': 'sans-serif', 'font.size': 9,
        'axes.titlesize': 11, 'axes.titleweight': 'bold',
        'axes.labelsize': 9, 'axes.titlecolor': NAVY,
    })

def draw_histogram(data, title, xlabel, det_val=None, currency='', figsize=(9,4)):
    chart_style()
    fig, ax = plt.subplots(figsize=figsize)
    n_bins = min(70, max(30, int(np.sqrt(len(data)))))
    counts, bins, patches = ax.hist(data, bins=n_bins, density=True, color=NAVY, alpha=0.55, edgecolor='white', linewidth=0.3)
    try:
        kde_x = np.linspace(np.min(data), np.max(data), 300)
        kde = stats.gaussian_kde(data)
        ax.plot(kde_x, kde(kde_x), color=NAVY, linewidth=1.8)
    except: pass
    p10, p50, p90 = np.percentile(data,10), np.percentile(data,50), np.percentile(data,90)
    for val, c, ls, lb in [(p10,GREEN,'--','P10'),(p50,GOLD,'-','P50'),(p90,RED,'--','P90')]:
        ax.axvline(val, color=c, linestyle=ls, linewidth=1.5, label=f'{lb}: {currency}{fmt_num(val)}')
    if det_val:
        ax.axvline(det_val, color='#7C3AED', linestyle='-', linewidth=2, label=f'Deterministic: {currency}{fmt_num(det_val)}')
    ax.set_title(title, pad=10)
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Probability Density')
    ax.legend(fontsize=7, loc='upper right', framealpha=0.9)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x,p: f'{currency}{fmt_num(x)}'))
    plt.tight_layout()
    return fig

def draw_scurve(data, title, xlabel, det_val=None, currency='', figsize=(9,4)):
    chart_style()
    fig, ax = plt.subplots(figsize=figsize)
    sorted_d = np.sort(data)
    cum = np.arange(1, len(sorted_d)+1) / len(sorted_d) * 100
    ax.plot(sorted_d, cum, color=NAVY, linewidth=2)
    p10,p50,p90 = np.percentile(data,10), np.percentile(data,50), np.percentile(data,90)
    for pct, val, c in [(10,p10,GREEN),(50,p50,GOLD),(90,p90,RED)]:
        ax.axhline(pct, color='#E5E7EB', linewidth=0.6)
        ax.axvline(val, color=c, linestyle='--', linewidth=1.2)
        ax.annotate(f'P{pct}: {currency}{fmt_num(val)}', xy=(val, pct), fontsize=7, fontweight='bold', color=c, xytext=(5,5), textcoords='offset points')
    if det_val:
        ax.axvline(det_val, color='#7C3AED', linewidth=1.5, linestyle='-')
        pct_at = np.mean(data <= det_val)*100
        ax.annotate(f'Det: {pct_at:.0f}%', xy=(det_val, pct_at), fontsize=7, color='#7C3AED', fontweight='bold')
    ax.fill_between(sorted_d, 0, cum, where=(sorted_d>=p10)&(sorted_d<=p90), alpha=0.06, color=NAVY)
    ax.set_title(title, pad=10); ax.set_xlabel(xlabel); ax.set_ylabel('Cumulative Probability (%)')
    ax.set_ylim(0,100)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x,p: f'{currency}{fmt_num(x)}'))
    plt.tight_layout()
    return fig

def draw_tornado(tornado, title='Sensitivity Analysis — Tornado', top_n=10, currency='', figsize=(9,5)):
    chart_style()
    fig, ax = plt.subplots(figsize=figsize)
    data = tornado[:top_n]
    if not data: return fig
    names = [d['name'][:28] for d in data][::-1]
    swings = [d['swing'] for d in data][::-1]
    mx = max(swings) if swings else 1
    colors = [RED if s > mx*0.7 else GOLD if s > mx*0.3 else NAVY for s in swings]
    bars = ax.barh(range(len(names)), swings, color=colors, edgecolor='white', linewidth=0.3, height=0.65)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel(f'Swing (P10 to P90) [{currency}]')
    ax.set_title(title, pad=10)
    for bar, val in zip(bars, swings):
        ax.text(bar.get_width() + mx*0.01, bar.get_y()+bar.get_height()/2, f'{currency}{fmt_num(val)}', va='center', fontsize=7, color=SLATE)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x,p: fmt_num(x)))
    plt.tight_layout()
    return fig

def draw_scatter(samples, totals, act_idx, act_name, xlabel, ylabel, currency='', figsize=(7,4)):
    chart_style()
    fig, ax = plt.subplots(figsize=figsize)
    n_pts = min(2000, len(totals))
    idx = np.random.choice(len(totals), n_pts, replace=False)
    ax.scatter(samples[idx, act_idx], totals[idx], alpha=0.15, s=6, color=NAVY, edgecolors='none')
    z = np.polyfit(samples[:,act_idx], totals, 1)
    p = np.poly1d(z)
    x_line = np.linspace(samples[:,act_idx].min(), samples[:,act_idx].max(), 100)
    ax.plot(x_line, p(x_line), color=RED, linewidth=1.5, linestyle='--', label=f'Trend (r={corrcoef_fast(samples[:,act_idx], totals):.2f})')
    ax.set_title(f'Scatter: {act_name} vs Total', pad=10)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.legend(fontsize=7)
    plt.tight_layout()
    return fig

def draw_boxplot(act_stats_data, samples, title, currency='', figsize=(10,4)):
    chart_style()
    fig, ax = plt.subplots(figsize=figsize)
    data_list = [samples[:,i] for i in range(min(12, samples.shape[1]))]
    names = [a['name'][:18] for a in act_stats_data[:12]]
    bp = ax.boxplot(data_list, labels=names, patch_artist=True, widths=0.6,
                    medianprops=dict(color=RED, linewidth=1.5),
                    flierprops=dict(marker='.', markersize=2, alpha=0.3))
    for patch, c in zip(bp['boxes'], COLORS_CHART * 2):
        patch.set_facecolor(c + '33')
        patch.set_edgecolor(c)
    ax.set_title(title, pad=10)
    ax.set_ylabel(f'Value [{currency}]')
    plt.xticks(rotation=45, ha='right', fontsize=7)
    plt.tight_layout()
    return fig

def draw_convergence(conv, currency='', figsize=(9,3.5)):
    chart_style()
    fig, ax = plt.subplots(figsize=figsize)
    m = np.array(conv['means']); s = np.array(conv['stds'])
    ax.plot(conv['iters'], m, color=NAVY, linewidth=1.8, label='Running Mean')
    ax.fill_between(conv['iters'], m-s, m+s, alpha=0.1, color=NAVY, label='+/- 1 Std Dev')
    ax.set_title('Convergence Analysis', pad=10)
    ax.set_xlabel('Iterations'); ax.set_ylabel('Mean Estimate')
    ax.legend(fontsize=7)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,p: f'{currency}{fmt_num(x)}'))
    plt.tight_layout()
    return fig

def draw_corr_heatmap(corr_matrix, names, figsize=(7,6)):
    chart_style()
    fig, ax = plt.subplots(figsize=figsize)
    n = len(names)
    im = ax.imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    short = [nm[:16] for nm in names]
    ax.set_xticklabels(short, rotation=45, ha='right', fontsize=7)
    ax.set_yticklabels(short, fontsize=7)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f'{corr_matrix[i,j]:.2f}', ha='center', va='center', fontsize=6,
                    color='white' if abs(corr_matrix[i,j]) > 0.5 else NAVY)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title('Correlation Heatmap (Top 10 Variables)', pad=10)
    plt.tight_layout()
    return fig

def draw_overlay(results_list, labels, currency='', figsize=(9,4)):
    """Multi-scenario overlay histogram."""
    chart_style()
    fig, ax = plt.subplots(figsize=figsize)
    for i, (res, lbl) in enumerate(zip(results_list, labels)):
        c = COLORS_CHART[i % len(COLORS_CHART)]
        ax.hist(res['totals'], bins=50, density=True, alpha=0.35, color=c, edgecolor=c, linewidth=0.5, label=lbl)
    ax.set_title('Multi-Scenario Overlay', pad=10)
    ax.set_xlabel(f'Total [{currency}]'); ax.set_ylabel('Density')
    ax.legend(fontsize=7)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x,p: f'{currency}{fmt_num(x)}'))
    plt.tight_layout()
    return fig

def draw_summary_dashboard(results, currency='', mode='Cost', figsize=(14,8)):
    """Multi-panel summary: histogram, S-curve, tornado, box plot."""
    chart_style()
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    r = results; t = r['totals']; s = r['stats']

    # Histogram
    ax = axes[0,0]
    ax.hist(t, bins=50, density=True, color=NAVY, alpha=0.5, edgecolor='white', linewidth=0.3)
    for pct, c in [(10,GREEN),(50,GOLD),(90,RED)]:
        v = np.percentile(t,pct)
        ax.axvline(v, color=c, linestyle='--', linewidth=1.2)
        ax.text(v, ax.get_ylim()[1]*0.9, f'P{pct}', fontsize=7, color=c, fontweight='bold')
    ax.set_title(f'{mode} Distribution', fontsize=10); ax.set_xlabel(f'{mode} [{currency}]', fontsize=8)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x,p: fmt_num(x)))

    # S-Curve
    ax = axes[0,1]
    sd = np.sort(t); cum = np.arange(1,len(sd)+1)/len(sd)*100
    step = max(1, len(sd)//300)
    ax.plot(sd[::step], cum[::step], color=NAVY, linewidth=1.5)
    ax.set_title('S-Curve (CDF)', fontsize=10); ax.set_xlabel(f'{mode} [{currency}]', fontsize=8); ax.set_ylabel('%', fontsize=8)
    ax.set_ylim(0,100)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x,p: fmt_num(x)))

    # Tornado (top 8)
    ax = axes[1,0]
    td = r['tornado'][:8]
    names = [d['name'][:22] for d in td][::-1]
    swings = [d['swing'] for d in td][::-1]
    mx = max(swings) if swings else 1
    colors = [RED if s > mx*0.7 else GOLD if s > mx*0.3 else NAVY for s in swings]
    ax.barh(range(len(names)), swings, color=colors, height=0.6)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=7)
    ax.set_title('Top Sensitivities', fontsize=10)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x,p: fmt_num(x)))

    # Stats box
    ax = axes[1,1]
    ax.axis('off')
    text = f"""
    SUMMARY STATISTICS
    {'='*30}
    Mean:        {currency}{fmt_num(s['mean'])}
    Median:      {currency}{fmt_num(s['median'])}
    Std Dev:     {currency}{fmt_num(s['std'])}
    P10:         {currency}{fmt_num(s['p10'])}
    P50:         {currency}{fmt_num(s['p50'])}
    P80:         {currency}{fmt_num(s['p80'])}
    P90:         {currency}{fmt_num(s['p90'])}
    P95:         {currency}{fmt_num(s['p95'])}
    Skewness:    {s['skew']:.3f}
    Kurtosis:    {s['kurt']:.3f}
    CV:          {s['cv']:.3f}
    Deterministic: {currency}{fmt_num(r['det'])}
    Iterations:  {fmt_num(r['iterations'])}
    """
    ax.text(0.05, 0.95, text, transform=ax.transAxes, fontsize=8,
            fontfamily='monospace', verticalalignment='top', color=NAVY,
            bbox=dict(boxstyle='round', facecolor=GRAY_BG, edgecolor=GRAY_BORDER))

    fig.suptitle(f'RiskPulse Pro — {mode} Analysis Summary', fontsize=13, fontweight='bold', color=NAVY, y=1.01)
    plt.tight_layout()
    return fig


# ════════════════════════════════════════════════════════════════
# EXCEL PARSER
# ════════════════════════════════════════════════════════════════
def parse_uploaded_xlsx(uploaded_file):
    """Parse schedule or cost risk register from uploaded xlsx."""
    df = pd.read_excel(uploaded_file, header=None)
    # Find header row (look for 'Activity' or 'Min')
    header_row = None
    for i in range(min(10, len(df))):
        row_vals = [str(v).lower().strip() for v in df.iloc[i].values]
        if any('activity' in v for v in row_vals) and any('min' in v or 'likely' in v for v in row_vals):
            header_row = i
            break
    if header_row is None:
        header_row = 0

    df.columns = df.iloc[header_row]
    df = df.iloc[header_row+1:].reset_index(drop=True)
    df.columns = [str(c).strip().lower() for c in df.columns]

    activities = []
    for _, row in df.iterrows():
        name = str(row.get('activity', row.iloc[0] if len(row) > 0 else 'Unknown'))
        if pd.isna(name) or name.strip() == '' or name == 'nan':
            continue

        # Find numeric columns
        min_val = 0; likely_val = 0; max_val = 0; dist = 'pert'; corr = 0.0
        for col in df.columns:
            val = row[col]
            cl = str(col).lower()
            if 'min' in cl and 'likely' not in cl:
                try: min_val = float(val)
                except: pass
            elif 'likely' in cl or 'most' in cl:
                try: likely_val = float(val)
                except: pass
            elif 'max' in cl:
                try: max_val = float(val)
                except: pass
            elif 'dist' in cl:
                dist = str(val).strip().lower() if pd.notna(val) else 'pert'
            elif 'corr' in cl:
                try: corr = float(val)
                except: corr = 0.0

        if likely_val > 0 or max_val > 0:
            activities.append({
                'name': name.strip(),
                'min': min_val, 'likely': likely_val, 'max': max_val,
                'dist': dist if dist in ['pert','triangular','normal','lognormal','beta','weibull','markov'] else 'pert',
                'corr': corr,
            })
    return activities


# ════════════════════════════════════════════════════════════════
# SAMPLE DATA GENERATOR
# ════════════════════════════════════════════════════════════════
def get_schedule_sample():
    return [
        {'name':'Site Preparation & Mobilisation','min':15,'likely':30,'max':45,'dist':'pert','corr':0.2},
        {'name':'Piling & Foundation Works','min':30,'likely':45,'max':60,'dist':'pert','corr':0.3},
        {'name':'Earthworks & Grading','min':40,'likely':60,'max':120,'dist':'pert','corr':0.35},
        {'name':'Drainage & Culvert Installation','min':20,'likely':35,'max':55,'dist':'triangular','corr':0.25},
        {'name':'Sub-base Layer Construction','min':25,'likely':40,'max':65,'dist':'pert','corr':0.3},
        {'name':'Base Course (WBM/WMM)','min':20,'likely':35,'max':50,'dist':'pert','corr':0.2},
        {'name':'Bituminous Binder Course','min':15,'likely':25,'max':40,'dist':'pert','corr':0.25},
        {'name':'Surface Course / Wearing Layer','min':12,'likely':20,'max':35,'dist':'pert','corr':0.2},
        {'name':'Bridge Substructure','min':60,'likely':90,'max':180,'dist':'pert','corr':0.4},
        {'name':'Bridge Superstructure','min':45,'likely':75,'max':150,'dist':'pert','corr':0.35},
        {'name':'Retaining Wall Construction','min':20,'likely':35,'max':60,'dist':'triangular','corr':0.2},
        {'name':'Utility Relocation (Electrical)','min':15,'likely':30,'max':90,'dist':'pert','corr':0.15},
        {'name':'Utility Relocation (Water)','min':20,'likely':40,'max':80,'dist':'pert','corr':0.15},
        {'name':'Traffic Signal Installation','min':10,'likely':20,'max':35,'dist':'triangular','corr':0.1},
        {'name':'Road Marking & Signage','min':8,'likely':15,'max':25,'dist':'pert','corr':0.1},
        {'name':'Safety Barrier Installation','min':10,'likely':18,'max':30,'dist':'pert','corr':0.15},
        {'name':'Landscaping & Environmental','min':15,'likely':25,'max':40,'dist':'triangular','corr':0.1},
        {'name':'Quality Testing & Assurance','min':10,'likely':20,'max':35,'dist':'pert','corr':0.2},
        {'name':'Snagging & Defects','min':10,'likely':18,'max':40,'dist':'pert','corr':0.15},
        {'name':'Handover & Documentation','min':5,'likely':12,'max':25,'dist':'pert','corr':0.1},
    ]

def get_cost_sample():
    return [
        {'name':'Materials — Steel','min':50000000,'likely':80000000,'max':130000000,'dist':'pert','corr':0.4},
        {'name':'Materials — Cement','min':30000000,'likely':45000000,'max':70000000,'dist':'pert','corr':0.35},
        {'name':'Materials — Bitumen','min':40000000,'likely':65000000,'max':100000000,'dist':'lognormal','corr':0.3},
        {'name':'Labour — Skilled','min':20000000,'likely':35000000,'max':55000000,'dist':'pert','corr':0.25},
        {'name':'Labour — Unskilled','min':15000000,'likely':25000000,'max':40000000,'dist':'triangular','corr':0.2},
        {'name':'Equipment — Heavy Plant','min':25000000,'likely':40000000,'max':65000000,'dist':'pert','corr':0.3},
        {'name':'Equipment — Specialist','min':10000000,'likely':18000000,'max':30000000,'dist':'pert','corr':0.2},
        {'name':'Subcontractor — Piling','min':35000000,'likely':55000000,'max':90000000,'dist':'pert','corr':0.35},
        {'name':'Subcontractor — Bridge','min':80000000,'likely':140000000,'max':250000000,'dist':'pert','corr':0.4},
        {'name':'Subcontractor — Electrical','min':12000000,'likely':20000000,'max':35000000,'dist':'triangular','corr':0.15},
        {'name':'Land Acquisition','min':60000000,'likely':100000000,'max':200000000,'dist':'pert','corr':0.5},
        {'name':'Environmental Compliance','min':5000000,'likely':10000000,'max':25000000,'dist':'pert','corr':0.2},
        {'name':'Permits & Approvals','min':3000000,'likely':6000000,'max':15000000,'dist':'triangular','corr':0.15},
        {'name':'Insurance & Bonds','min':8000000,'likely':12000000,'max':18000000,'dist':'pert','corr':0.1},
        {'name':'Site Overheads','min':20000000,'likely':30000000,'max':45000000,'dist':'pert','corr':0.2},
        {'name':'Design & Engineering','min':10000000,'likely':15000000,'max':22000000,'dist':'pert','corr':0.15},
        {'name':'Project Management','min':8000000,'likely':12000000,'max':18000000,'dist':'pert','corr':0.1},
        {'name':'Quality Assurance','min':4000000,'likely':7000000,'max':12000000,'dist':'triangular','corr':0.15},
        {'name':'Contingency — Known','min':15000000,'likely':25000000,'max':50000000,'dist':'pert','corr':0.3},
        {'name':'Contingency — Unknown','min':10000000,'likely':20000000,'max':60000000,'dist':'lognormal','corr':0.4},
    ]


# ════════════════════════════════════════════════════════════════
# STREAMLIT APPLICATION
# ════════════════════════════════════════════════════════════════
def main():
    st.set_page_config(page_title="RiskPulse Pro", page_icon="", layout="wide", initial_sidebar_state="expanded")

    # ── CSS ──
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=IBM+Plex+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
    :root { --navy:#1E3A8A; --gold:#F59E0B; --gray-bg:#F8FAFC; --slate:#64748B; }
    .stApp { font-family: 'IBM Plex Sans', sans-serif; }
    .pro-header {
        background: linear-gradient(135deg, #172554 0%, #1E3A8A 50%, #1E40AF 100%);
        padding: 1.8rem 2.2rem; border-radius: 10px; margin-bottom: 1.2rem;
        color: white; border-bottom: 3px solid #F59E0B;
    }
    .pro-header h1 { font-family: 'DM Serif Display', serif; font-size: 1.9rem; margin:0 0 0.4rem 0; }
    .pro-header p { font-size: 0.88rem; opacity: 0.8; margin:0; }
    .pro-quote {
        background: rgba(245,158,11,0.1); border-left: 3px solid #F59E0B;
        padding: 0.7rem 1.1rem; margin-top: 0.8rem; border-radius: 0 6px 6px 0;
        font-style: italic; font-size: 0.85rem; color: rgba(255,255,255,0.85);
    }
    .pro-quote b { color: #F59E0B; font-style: normal; display:block; text-align:right; margin-top:0.2rem; }
    .stat-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:0.6rem; margin:1rem 0; }
    .stat-box {
        background: white; border:1px solid #E2E8F0; border-radius:8px;
        padding: 0.8rem; text-align:center; box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    .stat-box .val { font-family:'JetBrains Mono',monospace; font-size:1.2rem; font-weight:700; color:#1E3A8A; }
    .stat-box .val.warn { color:#DC2626; }
    .stat-box .lbl { font-size:0.6rem; text-transform:uppercase; letter-spacing:0.8px; color:#64748B; margin-top:0.15rem; font-weight:600; }
    .analyst-box {
        background: #172554; color: #E2E8F0; border-radius: 8px;
        padding: 1.3rem 1.6rem; margin: 1rem 0; font-size: 0.82rem; line-height: 1.7;
    }
    .analyst-box h4 { color: #F59E0B; margin: 0 0 0.5rem 0; font-size: 0.9rem; text-transform: uppercase; letter-spacing: 1px; }
    .analyst-box strong { color: #FEF3C7; }
    .analyst-box .section-label { color: #F59E0B; font-weight: 700; margin-top: 0.6rem; display:block; }
    .insight-bar {
        background: linear-gradient(135deg, #FEF3C7 0%, #FDE68A 100%);
        border-left: 4px solid #F59E0B; padding: 0.8rem 1.2rem;
        border-radius: 0 8px 8px 0; margin: 0.8rem 0; font-size: 0.82rem;
    }
    .insight-bar strong { color: #92400E; }
    .stTabs [data-baseweb="tab-list"] { gap:2px; }
    .stTabs [data-baseweb="tab"] { background:#F8FAFC; border-radius:6px 6px 0 0; padding:6px 16px; font-weight:600; font-size:0.8rem; }
    </style>
    """, unsafe_allow_html=True)

    # ── HEADER ──
    st.markdown("""
    <div class="pro-header">
        <h1>RiskPulse Pro</h1>
        <p>Enterprise Monte Carlo Simulation Platform &mdash; v2.0.0 by Nikhil Dhand</p>
        <div class="pro-quote">
            "Project is not governed by Time, cost and scope but risk associated with Time, cost and scope."
            <b>-- Nikhil Dhand</b>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── SIDEBAR ──
    with st.sidebar:
        st.markdown("### Simulation Settings")
        iterations = st.slider("Iterations", 1000, MAX_ITER, DEFAULT_ITER, 1000, help="Standard: 10,000. Publication: 50,000+")
        seed_val = st.number_input("Random Seed (0=random)", 0, 99999, 42)
        seed = seed_val if seed_val > 0 else None

        st.markdown("---")
        st.markdown("### Currency")
        currency = st.text_input("Currency Symbol", value="", placeholder="e.g. $, GBP, EUR", help="Prefix for all values")

        st.markdown("---")
        st.markdown("### Data Source")
        data_mode = st.radio("Input Mode", ["Sample Data (Demo)", "Upload Excel Files"], index=0)

        if data_mode == "Upload Excel Files":
            st.markdown("**Schedule Register**")
            sched_file = st.file_uploader("Upload schedule .xlsx", type=['xlsx'], key='sched')
            st.markdown("**Cost Register**")
            cost_file = st.file_uploader("Upload cost .xlsx", type=['xlsx'], key='cost')

        st.markdown("---")
        st.markdown("### Download Templates")
        sched_path = os.path.join(os.path.dirname(__file__), 'schedule_sample.xlsx')
        cost_path = os.path.join(os.path.dirname(__file__), 'cost_sample.xlsx')
        for fpath, label in [(sched_path, 'Schedule Template'), (cost_path, 'Cost Template')]:
            if os.path.exists(fpath):
                with open(fpath, 'rb') as f:
                    st.download_button(f"Download {label}", f.read(), file_name=os.path.basename(fpath),
                                       mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')

    # ── MAIN TABS ──
    tab_sched, tab_cost, tab_dist, tab_research, tab_manual = st.tabs([
        "Schedule Analysis", "Cost Analysis", "Distribution Explorer",
        "Research Basis (45 Studies)", "User Manual"
    ])

    # ════════════════════════════════════════════════════════════
    # TAB: SCHEDULE ANALYSIS
    # ════════════════════════════════════════════════════════════
    with tab_sched:
        if data_mode == "Upload Excel Files" and 'sched' in st.session_state and st.session_state.sched:
            sched_acts = parse_uploaded_xlsx(st.session_state.sched)
            st.success(f"Parsed {len(sched_acts)} activities from uploaded schedule register.")
        else:
            sched_acts = get_schedule_sample()
            st.info("Demo Mode: 20-activity UK highway schedule. Upload your own .xlsx to replace.")

        with st.expander("View Schedule Risk Register"):
            sdf = pd.DataFrame(sched_acts)
            st.dataframe(sdf, use_container_width=True, hide_index=True)

        if st.button("ANALYSE SCHEDULE", type="primary", use_container_width=True, key='run_sched'):
            with st.spinner(f"Running {iterations:,} Monte Carlo iterations on schedule..."):
                engine = MonteCarloEngine(iterations=iterations, seed=seed)
                res = engine.run(sched_acts, mode='schedule')
                st.session_state['sched_results'] = res

        if 'sched_results' in st.session_state:
            render_analysis(st.session_state['sched_results'], currency, 'Schedule', 'Days')

    # ════════════════════════════════════════════════════════════
    # TAB: COST ANALYSIS
    # ════════════════════════════════════════════════════════════
    with tab_cost:
        if data_mode == "Upload Excel Files" and 'cost' in st.session_state and st.session_state.cost:
            cost_acts = parse_uploaded_xlsx(st.session_state.cost)
            st.success(f"Parsed {len(cost_acts)} activities from uploaded cost register.")
        else:
            cost_acts = get_cost_sample()
            st.info("Demo Mode: 20-item UK highway cost register. Upload your own .xlsx to replace.")

        with st.expander("View Cost Risk Register"):
            cdf = pd.DataFrame(cost_acts)
            for col in ['min','likely','max']:
                if col in cdf.columns:
                    cdf[col] = cdf[col].apply(lambda x: fmt_num(x))
            st.dataframe(cdf, use_container_width=True, hide_index=True)

        if st.button("ANALYSE COST", type="primary", use_container_width=True, key='run_cost'):
            with st.spinner(f"Running {iterations:,} Monte Carlo iterations on cost..."):
                engine = MonteCarloEngine(iterations=iterations, seed=seed)
                res = engine.run(cost_acts, mode='cost')
                st.session_state['cost_results'] = res

        if 'cost_results' in st.session_state:
            render_analysis(st.session_state['cost_results'], currency, 'Cost', currency)

    # ════════════════════════════════════════════════════════════
    # TAB: DISTRIBUTION EXPLORER
    # ════════════════════════════════════════════════════════════
    with tab_dist:
        render_dist_explorer(currency)

    # ════════════════════════════════════════════════════════════
    # TAB: RESEARCH
    # ════════════════════════════════════════════════════════════
    with tab_research:
        render_research()

    # ════════════════════════════════════════════════════════════
    # TAB: MANUAL
    # ════════════════════════════════════════════════════════════
    with tab_manual:
        render_manual()


# ════════════════════════════════════════════════════════════════
# RENDER ANALYSIS (SHARED FOR SCHEDULE & COST)
# ════════════════════════════════════════════════════════════════
def render_analysis(results, currency, mode_label, unit_label):
    r = results
    s = r['stats']
    overrun_pct = np.mean(r['totals'] > r['det']) * 100
    p80_contingency = s['p80'] - r['det']
    p90_contingency = s['p90'] - r['det']

    # ── STAT CARDS ──
    cards = [
        ('Mean', fmt_val(s['mean'], currency), ''),
        ('P50 (Median)', fmt_val(s['p50'], currency), '50% confidence'),
        ('P80', fmt_val(s['p80'], currency), 'Recommended'),
        ('P90', fmt_val(s['p90'], currency), '90% confidence'),
        ('Overrun Risk', f'{overrun_pct:.1f}%', 'vs deterministic', 'warn'),
        ('Std Dev', fmt_val(s['std'], currency), 'Volatility'),
    ]
    html = '<div class="stat-grid">'
    for c in cards:
        cls = f' {c[3]}' if len(c) > 3 else ''
        html += f'<div class="stat-box"><div class="val{cls}">{c[1]}</div><div class="lbl">{c[0]}</div></div>'
    html += '</div>'
    st.markdown(html, unsafe_allow_html=True)

    # ── ANALYST BOX ──
    top3 = r['tornado'][:3]
    high_corr = [t for t in r['tornado'] if abs(t['corr']) > 0.3]
    longest_tail = max(r['tornado'], key=lambda t: t['high']-t['low']) if r['tornado'] else None

    analyst_html = f"""
    <div class="analyst-box">
        <h4>Analyst Assessment</h4>
        <span class="section-label">Key Insights</span>
        <strong>P80 Contingency:</strong> {currency}{fmt_num(p80_contingency)} above deterministic estimate of {currency}{fmt_num(r['det'])}.<br>
        <strong>P90 Contingency:</strong> {currency}{fmt_num(p90_contingency)} — recommended for budget approval submissions.<br>
        <strong>Top Driver:</strong> {top3[0]['name']} accounts for the largest swing ({currency}{fmt_num(top3[0]['swing'])}).<br>
    """
    if high_corr:
        analyst_html += f"<strong>Correlation Warning:</strong> {len(high_corr)} variable(s) with r &gt; 0.3 — expect up to 3X variance amplification.<br>"
    if longest_tail:
        analyst_html += f"<strong>Longest Tail:</strong> {longest_tail['name']} — this is the budget killer. Range: {currency}{fmt_num(longest_tail['low'])} to {currency}{fmt_num(longest_tail['high'])}.<br>"
    analyst_html += f"""
        <span class="section-label">Assumptions</span>
        Independence assumed unless correlation specified. Expert "likely" estimates treated as mode.
        No Black Swan events modelled. Stationary environment assumed throughout project duration.
        Markov chain states (if used) represent cascade/compounding risk behaviour.
    </div>
    """
    st.markdown(analyst_html, unsafe_allow_html=True)

    # ── INSIGHT BAR ──
    st.markdown(f"""
    <div class="insight-bar">
        <strong>RiskPulse Insight:</strong> Deterministic estimate {currency}{fmt_num(r['det'])} has only
        {100-overrun_pct:.0f}% confidence. P90 adds {currency}{fmt_num(p90_contingency)}
        ({p90_contingency/r['det']*100:.0f}% buffer). Focus mitigation on: {', '.join(t['name'] for t in top3)}.
    </div>
    """, unsafe_allow_html=True)

    # ── CHARTS ──
    viz = st.tabs(["Histogram/PDF", "S-Curve", "Tornado", "Scatter", "Box Plot",
                    "Convergence", "Correlation Heatmap", "Summary Dashboard"])

    with viz[0]:
        fig = draw_histogram(r['totals'], f'{mode_label} Distribution (PDF)', f'{mode_label} [{unit_label}]', r['det'], currency)
        st.pyplot(fig); plt.close(fig)

    with viz[1]:
        fig = draw_scurve(r['totals'], f'{mode_label} S-Curve (CDF)', f'{mode_label} [{unit_label}]', r['det'], currency)
        st.pyplot(fig); plt.close(fig)

    with viz[2]:
        fig = draw_tornado(r['tornado'], f'{mode_label} Sensitivity — Top 10', 10, currency)
        st.pyplot(fig); plt.close(fig)

    with viz[3]:
        top_act = r['tornado'][0] if r['tornado'] else None
        if top_act:
            idx = next((i for i, a in enumerate(r['act_stats']) if a['name']==top_act['name']), 0)
            fig = draw_scatter(r['samples'], r['totals'], idx, top_act['name'],
                              f'{top_act["name"]} [{unit_label}]', f'Total {mode_label} [{unit_label}]', currency)
            st.pyplot(fig); plt.close(fig)

    with viz[4]:
        fig = draw_boxplot(r['act_stats'], r['samples'], f'{mode_label} — Activity Box Plots', currency)
        st.pyplot(fig); plt.close(fig)

    with viz[5]:
        fig = draw_convergence(r['convergence'], currency)
        st.pyplot(fig); plt.close(fig)

    with viz[6]:
        if len(r['corr_names']) > 1:
            fig = draw_corr_heatmap(r['corr_matrix'], r['corr_names'])
            st.pyplot(fig); plt.close(fig)
        else:
            st.info("Correlation heatmap requires 2+ variables.")

    with viz[7]:
        fig = draw_summary_dashboard(r, currency, mode_label)
        st.pyplot(fig); plt.close(fig)

    # ── DETAILED STATS TABLE ──
    with st.expander("Detailed Statistics"):
        metrics = ['mean','median','std','min','max','p5','p10','p25','p50','p75','p80','p90','p95','skew','kurt','cv']
        labels = ['Mean','Median','Std Dev','Minimum','Maximum','P5','P10','P25','P50','P75','P80','P90','P95','Skewness','Kurtosis','CV']
        vals = [fmt_val(s[m], currency) if m not in ('skew','kurt','cv') else f"{s[m]:.4f}" for m in metrics]
        st.dataframe(pd.DataFrame({'Metric': labels, 'Value': vals}), use_container_width=True, hide_index=True)

    with st.expander("Activity-Level Results"):
        rows = [{'Activity': a['name'], 'Mean': fmt_val(a['mean'],currency), 'P10': fmt_val(a['p10'],currency),
                 'P50': fmt_val(a['p50'],currency), 'P90': fmt_val(a['p90'],currency),
                 'Std Dev': fmt_val(a['std'],currency)} for a in r['act_stats']]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════════════════
# DISTRIBUTION EXPLORER TAB
# ════════════════════════════════════════════════════════════════
def render_dist_explorer(currency):
    st.markdown("### Distribution Explorer")
    st.markdown("Compare distribution shapes side-by-side. Toggle between Schedule and Cost context.")

    col1, col2 = st.columns(2)
    with col1:
        dist_type = st.selectbox("Distribution", ['PERT', 'Triangular', 'Normal', 'Lognormal', 'Beta', 'Weibull', 'Markov Chain'])
    with col2:
        context = st.radio("Context", ["Schedule (Days)", "Cost"], horizontal=True)

    rng = np.random.RandomState(42)
    n = 10000

    if dist_type in ('PERT', 'Triangular'):
        c1,c2,c3 = st.columns(3)
        mn = c1.number_input("Min", value=20.0 if 'Schedule' in context else 50000000.0)
        ml = c2.number_input("Likely", value=35.0 if 'Schedule' in context else 80000000.0)
        mx = c3.number_input("Max", value=60.0 if 'Schedule' in context else 130000000.0)
        if dist_type == 'PERT':
            samples = DistributionEngine.pert(rng, mn, ml, mx, size=n)
        else:
            samples = DistributionEngine.triangular(rng, mn, ml, mx, size=n)
    elif dist_type == 'Normal':
        c1,c2 = st.columns(2)
        m = c1.number_input("Mean", value=35.0 if 'Schedule' in context else 80000000.0)
        s = c2.number_input("Std Dev", value=8.0 if 'Schedule' in context else 20000000.0)
        samples = DistributionEngine.normal(rng, m, s, size=n)
    elif dist_type == 'Lognormal':
        c1,c2 = st.columns(2)
        m = c1.number_input("Mean", value=45.0 if 'Schedule' in context else 65000000.0)
        s = c2.number_input("Std Dev", value=15.0 if 'Schedule' in context else 20000000.0)
        samples = DistributionEngine.lognormal(rng, m, s, size=n)
    elif dist_type == 'Beta':
        c1,c2,c3,c4 = st.columns(4)
        a = c1.number_input("Alpha", value=2.0, min_value=0.1)
        b = c2.number_input("Beta", value=5.0, min_value=0.1)
        mn = c3.number_input("Min", value=10.0 if 'Schedule' in context else 30000000.0)
        mx = c4.number_input("Max", value=60.0 if 'Schedule' in context else 130000000.0)
        samples = DistributionEngine.beta_dist(rng, a, b, mn, mx, size=n)
    elif dist_type == 'Weibull':
        c1,c2 = st.columns(2)
        sh = c1.number_input("Shape (k)", value=2.0, min_value=0.1)
        sc = c2.number_input("Scale (lambda)", value=40.0 if 'Schedule' in context else 80000000.0)
        samples = DistributionEngine.weibull(rng, sh, sc, size=n)
    else:  # Markov
        st.markdown("Markov Chain models cascade/compounding risk over time steps.")
        steps = st.slider("Time Steps", 4, 24, 12)
        base = st.number_input("Base Value", value=100.0 if 'Schedule' in context else 50000000.0)
        states = [0, 0.05, 0.15, 0.30]
        tm = [[0.7,0.2,0.08,0.02],[0.3,0.4,0.2,0.1],[0.1,0.3,0.4,0.2],[0.05,0.15,0.3,0.5]]
        samples = DistributionEngine.markov_chain(rng, states, tm, steps, size=n)
        samples = base * (1 + samples)

    fig = draw_histogram(samples, f'{dist_type} Distribution', f'Value [{currency}]', currency=currency)
    st.pyplot(fig); plt.close(fig)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(f"**Mean:** {currency}{fmt_num(np.mean(samples))}")
        st.markdown(f"**Std Dev:** {currency}{fmt_num(np.std(samples))}")
        st.markdown(f"**Skewness:** {stats.skew(samples):.3f}")
    with col_b:
        st.markdown(f"**P10:** {currency}{fmt_num(np.percentile(samples,10))}")
        st.markdown(f"**P50:** {currency}{fmt_num(np.percentile(samples,50))}")
        st.markdown(f"**P90:** {currency}{fmt_num(np.percentile(samples,90))}")


# ════════════════════════════════════════════════════════════════
# RESEARCH & MANUAL
# ════════════════════════════════════════════════════════════════
def render_research():
    st.markdown("### Research Foundation — 45 Studies")
    studies = [
        ("Ringelberg et al.", "Modeling with @RISK: A Tutorial Guide", "Purdue University"),
        ("Karim, Cheema & Mushtaq", "Inadequate Risk Management Impact on Construction", "J. Dev. & Social Sciences, 2023"),
        ("Wan, Yan, He, Li & Chen", "Risk Index Model Based on Multi-Source Data", "MSCE 2025, ACM"),
        ("Senic et al.", "Multi-Criteria Risk Mitigation in Road Infrastructure", "Mathematics 2025"),
        ("Palisade Corp.", "@Risk Distribution Property Functions", "Palisade Decision Tools"),
        ("Flyvbjerg, Bruzelius & Rothengatter", "Megaprojects and Risk: Anatomy of Ambition", "Cambridge Univ. Press, 2003"),
        ("Flyvbjerg", "Survival of the Unfittest", "Oxford Review Econ. Policy, 2009"),
        ("PMI", "PMBOK Guide 7th Edition", "PMI, 2021"),
        ("Vose", "Risk Analysis: A Quantitative Guide", "Wiley, 2008"),
        ("Hertz", "Risk Analysis in Capital Investment", "Harvard Business Review, 1964"),
        ("Rubinstein & Kroese", "Simulation and the Monte Carlo Method", "Wiley, 2016"),
        ("Iman & Conover", "Distribution-Free Rank Correlation", "Communications in Statistics, 1982"),
        ("Saaty", "Scaling Method for Hierarchical Structures", "J. Math. Psychology, 1977"),
        ("Taylan et al.", "Fuzzy AHP and Fuzzy TOPSIS for Construction", "Applied Soft Computing, 2014"),
        ("Zavadskas, Turskis & Tamosaitiene", "Risk Assessment of Construction Projects", "J. Civil Eng. & Mgmt., 2010"),
        ("Wang, Dulaimi & Aguria", "Risk Management in Developing Countries", "Construction Mgmt. & Economics, 2004"),
        ("Akintoye & MacLeod", "Risk Analysis and Management in Construction", "Int. J. Project Mgmt., 1997"),
        ("Mills", "Systematic Approach to Risk Management", "Structural Survey, 2001"),
        ("Chapman & Ward", "Project Risk Management", "Wiley, 2003"),
        ("Smith", "Managing Risk in Construction Projects", "Wiley-Blackwell, 2014"),
        ("Kaplan", "The Words of Risk Analysis", "Risk Analysis, 1997"),
        ("Turnbaugh", "Risk Management on Large Capital Projects", "J. Prof. Issues in Eng., 2005"),
        ("Heinrich", "Industrial Accident Prevention", "McGraw-Hill, 1980"),
        ("Fang, Wu & Wu", "Supervisor Impact on Worker Safety", "J. Mgmt. in Eng., 2015"),
        ("Flanagan & Norman", "Risk Management and Construction", "Blackwell Science, 1993"),
        ("Perry & Hayes", "Risk and Its Management in Construction", "Proc. ICE, 1985"),
        ("Abrahamson", "Contractual Risks in Tunnelling", "Tunnels & Tunnelling, 1973"),
        ("Hamadeh", "Risk Management of Construction Stage", "2012"),
        ("Alvand et al.", "FMEA-SWARA-WASPAS for Construction", "Int. J. Construction Mgmt., 2023"),
        ("Dikmen, Birgonul & Han", "Fuzzy Risk Assessment for International Construction", "Int. J. Project Mgmt., 2007"),
        ("Kuo & Lu", "Fuzzy MCDM for Metropolitan Construction", "Int. J. Project Mgmt., 2013"),
        ("Li et al.", "Fuzzy AHP for Modular Construction", "Canadian J. Civil Eng., 2013"),
        ("Pawar & Pagey", "Survey of Risk Management in Building Construction", "IRJET, 2017"),
        ("Jensen", "Probabilistic Risk Analysis Foundations", "JASA, 2002"),
        ("Senic et al.", "Sugeno Fuzzy Logic for Time Extensions", "Mathematics, 2024"),
        ("Senic et al.", "Risk Quantification in Road Infrastructure", "Sustainability, 2024"),
        ("Wu & Hu", "Multi-Source Data Fusion for Safety", "IEEE Access, 2023"),
        ("Ma", "AI in Safety Monitoring", "Procedia Computer Science, 2023"),
        ("Zhang & Mohandes", "Z-Numbers for Green Building OHS", "J. Cleaner Production, 2020"),
        ("Chatterjee et al.", "Hybrid MCDM for Construction Risk", "Symmetry, 2018"),
        ("Thomas, Kalidindi & Ganesh", "Critical Risks in BOT Road Projects", "Construction Mgmt. & Economics, 2006"),
        ("Nguyen & Fayek", "Fuzzy Hybrid Techniques in Construction", "Automation in Construction, 2022"),
        ("NHAI", "Standard Bidding Document for EPC Contracts", "NHAI, 2023"),
        ("IRC", "Guidelines for Risk Management IRC:SP:120-2019", "IRC, 2019"),
        ("FIDIC", "Conditions of Contract Red Book 2nd Ed.", "FIDIC, 2017"),
    ]
    for i, (auth, title, src) in enumerate(studies, 1):
        with st.expander(f"[{i}] {title}"):
            st.markdown(f"**Authors:** {auth}  \n**Source:** {src}")


def render_manual():
    st.markdown("""
    ### User Manual

    ---

    #### 1. Philosophy

    RiskPulse Pro is built on a fundamental principle: projects are governed by the RISKS
    associated with time, cost, and scope, not by the values themselves. Traditional
    deterministic estimates create false certainty. This platform reveals probabilistic reality.

    #### 2. Workflow

    **Step 1:** Set currency symbol, iterations, and seed in the sidebar.
    **Step 2:** Download the schedule/cost template .xlsx files.
    **Step 3:** Fill in your risk register (or use demo data).
    **Step 4:** Upload and click ANALYSE to run Monte Carlo simulation.
    **Step 5:** Review charts, analyst box, and export results.

    #### 3. Supported Distributions

    | Distribution | Parameters | Use Case |
    |---|---|---|
    | PERT | min, likely, max | Construction standard — weighted toward likely |
    | Triangular | min, likely, max | Simple 3-point estimate |
    | Normal | mean, std | Symmetric uncertainty |
    | Lognormal | mean, std | Right-skewed costs and durations |
    | Beta | alpha, beta, min, max | Bounded flexible shape |
    | Weibull | shape, scale | Reliability / failure analysis |
    | Markov Chain | states, transition matrix, steps | Cascade / compounding risk |

    #### 4. UK/ISO Format Standards

    All dates: DD/MM/YYYY. Numbers: 1,234,567.89 (comma thousands, decimal point).
    Tables use clean numeric formatting without embedded currency symbols.

    #### 5. Interpreting Results

    **P80:** Recommended for management reporting and budget submissions.
    **P90:** Use for formal contingency allocation and risk registers.
    **Tornado Chart:** Focus mitigation effort on the top 3 variables.
    **Correlation > 0.3:** Indicates up to 3X variance amplification between variables.
    **Convergence:** If the running mean has not stabilised, increase iterations.

    #### 6. Deployment

    ```
    pip install -r requirements.txt
    streamlit run riskpulse_pro.py
    ```

    Production: `streamlit run riskpulse_pro.py --server.port 8501 --server.address 0.0.0.0`

    ---

    **Developed by Nikhil Dhand** | Version 2.0.0
    """)


# ════════════════════════════════════════════════════════════════
# ENTRY POINT
# ════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    main()
