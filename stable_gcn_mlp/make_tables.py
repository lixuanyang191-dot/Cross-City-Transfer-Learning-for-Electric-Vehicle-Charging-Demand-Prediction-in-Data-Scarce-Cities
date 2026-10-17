#!/usr/bin/env python3
"""Assemble the paper's Table I / Table II / Fig.3 table from run outputs."""
import json, glob, os, sys, collections
import numpy as np


def main() -> int:

    B = sys.argv[1] if len(sys.argv) > 1 else '/root/autodl-tmp/srtp/paper'

    # Accept either a parent directory that contains table1/ sweep/ ablation/ or the
    # table1 directory itself; auto-detect so the same command works for both layouts.
    T1 = f'{B}/table1' if glob.glob(f'{B}/table1/main_s*/metrics.json') else B
    SW = f'{B}/sweep' if glob.glob(f'{B}/sweep/*/ratio_sweep.json') else B
    AB = f'{B}/ablation' if glob.glob(f'{B}/ablation/*/ablation_results.json') else B

    def load(p):
        try: return json.load(open(p, encoding='utf-8'))
        except Exception: return None

    def m_of(d):
        """Return the flat metric dict.

        ``run_single`` writes flat metrics while ``run_transfer`` writes
        ``{"finetune": {...}, "pretrain_only": {...}, "target_only": {...}}``; normalise both
        so one generator serves every runner.
        """
        d = d or {}
        m = d.get('metrics', d) or {}
        # run_transfer writes the four metric blocks at the TOP level as well
        if isinstance(m, dict) and 'finetune' in m and 'r2_all' not in m:
            pass
        elif 'finetune' in d and 'r2_all' not in m:
            m = d
        if isinstance(m, dict) and 'finetune' in m and 'r2_all' not in m:
            ft = m['finetune']
            return {
                'mae': ft.get('mae_all'), 'rmse': ft.get('rmse_all'), 'r2': ft.get('r2_all'),
                'pretrain_only_mae': (m.get('pretrain_only_recalibrated') or m.get('pretrain_only') or {}).get('mae_all'),
                'pretrain_only_rmse': (m.get('pretrain_only_recalibrated') or m.get('pretrain_only') or {}).get('rmse_all'),
                'pretrain_only_r2': (m.get('pretrain_only_recalibrated') or m.get('pretrain_only') or {}).get('r2_all'),
                'target_only_mae': (m.get('target_only') or {}).get('mae_all'),
                'target_only_rmse': (m.get('target_only') or {}).get('rmse_all'),
                'target_only_r2': (m.get('target_only') or {}).get('r2_all'),
                'mape': ft.get('mape_all'),
            }
        return m

    print("="*88)
    print("Table I  —  Formula / Scratch / Pretrain / Fine-tune  on SZH")
    print("="*88)
    rows = {}
    for f in glob.glob(f'{T1}/main_s*/metrics.json'):
        d = load(f); m = m_of(d)
        if 'r2' not in m: continue
        s = d['context']['seed']
        rows[s] = {'finetune': (m['mae'], m['rmse'], m['r2']),
                   'pretrain': (m.get('pretrain_only_mae'), m.get('pretrain_only_rmse'), m.get('pretrain_only_r2')),
                   'scratch':  (m.get('target_only_mae'), m.get('target_only_rmse'), m.get('target_only_r2')),
                   'mapes': (m.get('mape'), m.get('pretrain_only_mape'), m.get('target_only_mape'))}
    for f in glob.glob(f'{T1}/formula*/metrics.json'):
        d = load(f); m = m_of(d)
        if 'r2' in m: rows.setdefault('formula', {})['formula'] = (m['mae'], m['rmse'], m['r2'])
    seeds = sorted([s for s in rows if s != 'formula'])
    print(f"{'method':<22}{'MAE':>12}{'RMSE':>12}{'R2':>10}{'n':>4}")
    for meth in ('formula', 'scratch', 'pretrain', 'finetune'):
        if meth == 'formula':
            v = rows.get('formula', {}).get('formula')
            if v: print(f"{'Formula':<22}{v[0]:>12.2f}{v[1]:>12.2f}{v[2]:>10.4f}{1:>4}")
            continue
        vs = [rows[s][meth] for s in seeds if rows[s].get(meth) and rows[s][meth][0] is not None]
        if not vs: continue
        mae = np.mean([v[0] for v in vs]); rmse = np.mean([v[1] for v in vs if v[1]])
        r2 = np.mean([v[2] for v in vs]); 
        name = {'scratch':'Scratch','pretrain':'Pretrain-only','finetune':'Fine-tune'}[meth]
        print(f"{name:<22}{mae:>12.2f}{rmse:>12.2f}{r2:>10.4f}{len(vs):>4}")
    if seeds:
        ft = np.mean([rows[s]['finetune'][0] for s in seeds])
        for meth, lab in (('scratch','Scratch'), ('pretrain','Pretrain-only')):
            b = np.mean([rows[s][meth][0] for s in seeds])
            print(f"   Fine-tune vs {lab:<14} MAE reduction: {(b-ft)/b*100:5.1f}%")
        ftr = np.mean([rows[s]['finetune'][2] for s in seeds])
        for meth, lab in (('scratch','Scratch'), ('pretrain','Pretrain-only')):
            br = np.mean([rows[s][meth][2] for s in seeds])
            print(f"   Fine-tune vs {lab:<14} R2: {br:.4f} -> {ftr:.4f}")

    print()
    print("="*88)
    print("Table II  —  leave-one-source-city-out")
    print("="*88)
    for f in sorted(glob.glob(f'{AB}/abl_s*/ablation_results.json')):
        d = load(f) or {}
        res = d.get('results', {})
        if not res: continue
        print(f"--- {os.path.basename(os.path.dirname(f))}  (finetune_ratio={d.get('finetune_ratio')}, "
              f"val_hours={list(res.values())[0].get('val_hours')}) ---")
        base = res.get('baseline', {}).get('finetuned', {})
        print(f"{'setting':<22}{'MAE':>10}{'RMSE':>10}{'R2':>9}{'dR2 vs base':>13}  contribution")
        order = []
        for k, v in res.items():
            ft = v.get('finetuned', {})
            if 'r2_all' not in ft: continue
            dr = ft['r2_all'] - base.get('r2_all', float('nan'))
            order.append((k, ft, dr))
        for k, ft, dr in sorted(order, key=lambda t: t[2]):
            others = [o[2] for o in order if o[0] != 'baseline']
            tag = ('baseline' if k == 'baseline'
                   else ('MOST important' if others and abs(dr - min(others)) < 1e-12
                         else ('negative transfer' if dr > 0 else 'low')))
            print(f"{k:<22}{ft['mae_all']:>10.2f}{ft['rmse_all']:>10.2f}{ft['r2_all']:>9.4f}{dr:>+13.4f}  {tag}")

    print()
    print("="*88)
    print("Fig.3  —  fine-tuning proportion sweep")
    print("="*88)
    for f in sorted(glob.glob(f'{SW}/sweep_s*/ratio_sweep.json')):
        d = load(f) or {}
        rr = d.get('rows', [])
        if not rr: continue
        print(f"--- {os.path.basename(os.path.dirname(f))} ---")
        print(f"{'ratio':>8}{'hours':>7}{'MAE':>10}{'RMSE':>10}{'R2':>9}")
        for r in sorted(rr, key=lambda x: -x['ratio']):
            print(f"{r['ratio']:>8g}{r['hours']:>7}{r['mae_all']:>10.2f}{r['rmse_all']:>10.2f}{r['r2_all']:>9.4f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
