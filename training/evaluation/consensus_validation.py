"""
Validation against a consensus reference: the epochs on which three automatic scorers of the same headband EEG, Dreem,
POPS (Luna) and YASA, give the same five-class stage.

Scorers: POPS and YASA from SSP_analysis/dreem_processing/auto_staging.py (dreem/hypno_auto/<SPID>/auto_<name>.csv):
  whole recording of the unclipped H5-derived EDF, drift nights resampled to their true rate, epochs on the Dreem
  grid with UTC times. Epochs are joined to the wrist epochs on recording name and local time (+-15 s); the Dreem
  stage written by auto_staging must equal the wrist pipeline's Dreem stage, otherwise the night is dropped.
  After the join, Dreem-POPS and Dreem-YASA agreement is computed at lags of -10..10 epochs per quarter of the night;
  the peak must be at lag 0 (the first quarter is broad because the scorers differ in where sleep starts).
Epochs: the common reliable-stretch set of the paper (sensor_paper.common) on the retained nights; consensus = those
        on which Dreem = POPS = YASA.
YASA stage = argmax of the mean probabilities of F7-O1 and F8-O2 (the montage POPS uses).

Output (wrist/paper/consensus/): consensus_nights.csv (per night: retained, reason), alignment_lags.csv,
        scorer_agreement.csv (Dreem / POPS / YASA pairwise on the retained epochs), consensus_metrics.csv (each network
        and LightGBM vs consensus and vs Dreem on the same retained epochs), consensus_stage_f1.csv (five- and four-stage F1 per class, against
        the consensus and against Dreem on the same epochs), consensus_stages.csv,
        consensus_child_tests.csv (per-child four-stage kappa against the consensus, paired Wilcoxon tests)
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import cohen_kappa_score as kappa, f1_score

import sensor_paper as S
from baseline_lgbm import P

W = f'{P}/wrist'
OUT = f'{W}/paper/consensus'
D5 = {0: 0, 2: 1, 3: 2, 4: 3, 1: 4}          # Dreem code -> Wake, N1, N2, N3, REM (y5 coding)
M4 = {0: 0, 1: 1, 2: 1, 3: 2, 4: 3}          # five -> four classes (N1 + N2 = Light)
N5 = ['Wake', 'N1', 'N2', 'N3', 'REM']
N4 = ['Wake', 'Light', 'N3', 'REM']
MODELS = {'Pulse + motion': 'raw_5', 'Pulse only': 'ppg_5', 'Motion only': 'acc_5', 'LightGBM': 'lgbm_5'}
LAG = 10


def match(A):
    """Per night: POPS / YASA / auto-staging Dreem joined to the wrist epochs on time, and the retain decision."""
    T = pd.read_parquet(f'{W}/epochs.parquet', columns=['name', 'epoch', 't'])
    tz = pd.read_csv(f'{P}/qc/dreem_recordings.csv', usecols=['name', 'tz_str']).set_index('name').tz_str
    parts, info = [], []
    for name, d in A.groupby('name', sort=False):
        d = d.sort_values('epoch')
        r = dict(name=name, SPID=d.SPID.iloc[0], date=str(d.date.iloc[0]), retained=False, reason='')
        f = f'{P}/dreem/hypno_auto/{r["SPID"]}/auto_{name.removesuffix(".edf")}.csv'
        if not os.path.exists(f):
            info.append({**r, 'reason': 'no auto-staging file'})
            continue
        h = pd.read_csv(f, usecols=['time_utc', 'stage_dreem', 'yasa', 'pops'])
        h['t'] = pd.to_datetime(h.time_utc, utc=True).dt.tz_convert(tz[name]).dt.tz_localize(None)
        t = T[T.name == name][['epoch', 't']].sort_values('t')
        m = pd.merge_asof(t, h.drop(columns='time_utc').sort_values('t'), on='t', direction='nearest',
                          tolerance=pd.Timedelta('15s'))
        d = d.merge(m, on='epoch', how='left')
        x, y = d.stage.to_numpy(float), d.stage_dreem.to_numpy(float)
        r.update(n_epochs=len(d), n_auto=len(h), joined=int(d.yasa.notna().sum()))
        lab = ~np.isnan(x)
        if not lab.any():
            info.append({**r, 'reason': 'no Dreem-scored epochs'})
            continue
        if np.isnan(y[lab]).any() or (x[lab] != y[lab]).any():
            info.append({**r, 'reason': 'Dreem labels differ from auto-staging Dreem'})
            continue
        if d.pops.isna().all() or d.yasa.isna().all():
            info.append({**r, 'reason': 'POPS or YASA missing'})
            continue
        r.update(retained=True)
        info.append(r)
        parts.append(d[['name', 'epoch', 'pops', 'yasa']])
    return pd.concat(parts, ignore_index=True), pd.DataFrame(info)


def lag_table(A):
    acc = {}
    for _, d in A.groupby('name'):
        x = d.dreem.to_numpy(float)
        n = len(x)
        for k in ('pops', 'yasa'):
            y = d[k].to_numpy(float)
            for q in range(4):
                a0, b0 = x[q * n // 4:(q + 1) * n // 4], y[q * n // 4:(q + 1) * n // 4]
                for lag in range(-LAG, LAG + 1):
                    a, b = (a0[:len(a0) - lag], b0[lag:]) if lag >= 0 else (a0[-lag:], b0[:len(b0) + lag])
                    ok = ~np.isnan(a) & ~np.isnan(b)
                    s = acc.setdefault((k, q + 1, lag), [0, 0])
                    s[0] += (a[ok] == b[ok]).sum()
                    s[1] += ok.sum()
    T = pd.Series({k: v[0] / v[1] for k, v in acc.items() if v[1]}).unstack(-1)
    T.index.names = ['scorer', 'quarter']
    return T


def scores(y, p):
    y4, p4 = y.map(M4), p.map(M4)
    return dict(kappa5=kappa(y, p), kappa4=kappa(y4, p4), ws_kappa=kappa(y > 0, p > 0),
                macroF1_4=f1_score(y4, p4, average='macro'), macroF1_5=f1_score(y, p, labels=range(5), average='macro'),
                epochs=len(y))


def main():
    os.makedirs(OUT, exist_ok=True)
    A = pd.read_parquet(f'{W}/eval_sensor_pred.parquet')
    A['date'] = A.date.astype(str)
    X, info = match(A)
    info.to_csv(f'{OUT}/consensus_nights.csv', index=False)
    print(f'{len(info)} nights; retained {info.retained.sum()}; dropped:')
    print(info[~info.retained].reason.value_counts().to_string())

    A = A.merge(X, on=['name', 'epoch'], how='inner')
    A['dreem'] = A.stage.map(D5)
    for k in ('pops', 'yasa'):
        A[k] = A[k].map(D5)
    T = lag_table(A)
    T.to_csv(f'{OUT}/alignment_lags.csv')
    print('\nagreement (%) by lag after matching:')
    print((T[[-3, -2, -1, 0, 1, 2, 3]] * 100).round(1).assign(peak=T.idxmax(axis=1)).to_string())

    C = S.common(A)
    C = C[C.pops.notna() & C.yasa.notna()].copy()
    rows = []
    for a, b in [('dreem', 'pops'), ('dreem', 'yasa'), ('pops', 'yasa')]:
        rows.append(dict(pair=f'{a} vs {b}', **scores(C[a].astype(int), C[b].astype(int))))
    pd.DataFrame(rows).to_csv(f'{OUT}/scorer_agreement.csv', index=False)
    print(f'\n{len(C):,} reliable epochs on {C.name.nunique():,} nights ({C.SPID.nunique()} children) scored by all three')
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    C['consensus'] = C.dreem.where((C.dreem == C.pops) & (C.dreem == C.yasa))
    K = C[C.consensus.notna()]
    st = pd.DataFrame({'all_reliable': C.dreem.map(dict(enumerate(N5))).value_counts(normalize=True),
                       'consensus': K.consensus.map(dict(enumerate(N5))).value_counts(normalize=True),
                       'kept_share': K.consensus.map(dict(enumerate(N5))).value_counts()
                       / C.dreem.map(dict(enumerate(N5))).value_counts()}).loc[N5]
    st.to_csv(f'{OUT}/consensus_stages.csv')
    print(f'\nconsensus: {len(K):,} epochs ({len(K) / len(C):.0%} of the reliable epochs), {K.name.nunique():,} nights, '
          f'{K.SPID.nunique()} children')
    print(st.round(3).to_string())

    rows, f1rows = [], []
    for lab, c in MODELS.items():
        rows.append(dict(model=lab, reference='Consensus', **scores(K.consensus.astype(int), K[c].astype(int))))
        rows.append(dict(model=lab, reference='Dreem (same nights)', **scores(C.dreem.astype(int), C[c].astype(int))))
        for ref, y, d in [('Consensus', 'consensus', K), ('Dreem (same nights)', 'dreem', C)]:
            f5 = f1_score(d[y].astype(int), d[c].astype(int), labels=range(5), average=None, zero_division=0)
            f4 = f1_score(d[y].astype(int).map(M4), d[c].astype(int).map(M4), labels=range(4), average=None, zero_division=0)
            f1rows.append(dict(model=lab, reference=ref, **dict(zip(N5, f5)), **dict(zip([f'{k}_4' for k in N4], f4))))
    e = K[K.empatica.notna()]
    rows.append(dict(model='Empatica', reference='Consensus', ws_kappa=kappa(e.consensus > 0, e.empatica > 0),
                     epochs=len(e)))
    R = pd.DataFrame(rows)
    R.to_csv(f'{OUT}/consensus_metrics.csv', index=False)
    F = pd.DataFrame(f1rows)
    F.to_csv(f'{OUT}/consensus_stage_f1.csv', index=False)
    print('\n' + R.round(3).to_string(index=False))
    print('\nper-stage F1 against the consensus\n' + F.round(2).to_string(index=False))

    # per child (>= 200 consensus epochs): four-stage kappa of each network against the consensus, paired comparisons
    kc = {}
    for spid, d in K.groupby('SPID'):
        if len(d) >= 200:
            y = d.consensus.astype(int).map(M4)
            kc[spid] = {lab: kappa(y, d[c].astype(int).map(M4)) for lab, c in MODELS.items()}
    kc = pd.DataFrame(kc).T
    rows = []
    for a_, b_ in [('Pulse only', 'Motion only'), ('Pulse + motion', 'Motion only'), ('Pulse only', 'Pulse + motion')]:
        dd = (kc[a_] - kc[b_]).dropna()
        rows.append(dict(a=a_, b=b_, children=len(dd), mean_a=kc[a_].mean(), mean_b=kc[b_].mean(),
                         share_a_higher=(dd > 0).mean(), p=wilcoxon(dd).pvalue))
    P2 = pd.DataFrame(rows)
    P2.to_csv(f'{OUT}/consensus_child_tests.csv', index=False)
    print('\nper-child four-stage kappa against the consensus\n' + P2.to_string(index=False))


def wrong_nights():
    """Nights whose Dreem labels (eval_pred.parquet, before any exclusion) differ from the Dreem hypnogram joined by
    time, i.e. the hypnogram filed under the morning date belongs to another recording -> ../qc/wrong_dreem_hypnogram_nights.csv
    (read by sensor_paper.build)."""
    A = pd.read_parquet(f'{W}/eval_pred.parquet', columns=['name', 'SPID', 'date', 'epoch', 'stage', 'mask_quality', 'y'])
    A['date'] = A.date.astype(str)
    _, info = match(A)
    bad = info[info.reason == 'Dreem labels differ from auto-staging Dreem'][['name']].copy()
    lab = A[A.mask_quality.fillna(False).astype(bool) & A.y.notna()]
    bad['common'] = bad.name.map(lab.groupby('name').size()).fillna(0).astype(int)
    bad.to_csv(f'{P}/qc/wrong_dreem_hypnogram_nights.csv', index=False)
    print(f'{len(bad)} nights with another recording\'s Dreem hypnogram ({bad.common.sum()} reliable-stretch epochs)')


if __name__ == '__main__':
    import sys
    wrong_nights() if sys.argv[1:] == ['--wrong-nights'] else main()
