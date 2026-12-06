"""
Wrist-only sleep model, paper version 5: the three deep networks that differ only in the wrist sensor they read
(pulse + motion = released `raw`, pulse only = `ppg`, motion only = `acc`; all + time of night, 5 stages, same labels
and family folds, out of fold), with Empatica's own sleep/wake detection as the manufacturer reference and LightGBM
(minute-level features) for the supplement.

All epoch-level measures use one common set: reliable-stretch epochs within the first 1,920 epochs of a recording
(scored by every network). Night-level measures: whole nights with >= 80 % of epochs scored by Dreem.
Excluded: nights whose Dreem hypnogram belongs to another recording (qc/wrong_dreem_hypnogram_nights.csv: the hypnogram
of the morning date does not overlap the recording in time, see consensus_validation.match).

Child-level group / age tests: linear mixed model, metric ~ NDD (autism and/or ADHD) + age + male + (1 | family), ML fit.
Model comparisons per child: paired Wilcoxon signed-rank tests (two-sided).

Output (wrist/paper/sensor/): eval_sensor_pred.parquet (in wrist/), epoch_metrics.csv, confusion4.csv, confusion5.csv,
night_agreement.csv, per_night_kappa.csv, n1n2_minutes.csv, child_metrics.csv, group_age_mlm.csv,
child_paired_tests.csv
"""
import glob
import os
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import pearsonr, wilcoxon
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, precision_recall_fscore_support

import paper_tables as pt
from baseline_lgbm import P, night_measures

warnings.filterwarnings('ignore')
W = f'{P}/wrist'
OUT = f'{W}/paper/sensor'
CHILD = os.environ.get('WRIST_CHILDREN',
                       '/Users/micha/Desktop/SSP/SSP_analysis/SOL_analysis/sleep_prediction/cache/child_master.csv')
MERGE = {0: 0, 1: 1, 2: 1, 3: 2, 4: 3}
NETS = {'raw': 'Pulse + motion', 'ppg': 'Pulse only', 'acc': 'Motion only'}
ALL = {**NETS, 'lgbm': 'LightGBM'}
N4, N5 = ['Wake', 'Light', 'N3', 'REM'], ['Wake', 'N1', 'N2', 'N3', 'REM']


def build():
    A = pd.read_parquet(f'{W}/eval_pred.parquet')
    for tag in ['ppg', 'acc']:
        fs = sorted(glob.glob(f'{W}/rawnet_pred/rawnet_pred_quality_5st_{tag}_fold?.parquet'))
        assert len(fs) == 5, tag
        R = pd.concat([pd.read_parquet(f, columns=['name', 'epoch', 'rawnet']) for f in fs]).rename(columns={'rawnet': f'{tag}_5'})
        A = A.merge(R, on=['name', 'epoch'], how='left', validate='1:1')
        A[f'{tag}_5m'] = A[f'{tag}_5'].map(MERGE)
    E = pd.read_parquet(f'{W}/epochs.parquet', columns=['name', 'epoch', 'family_SPID']).drop_duplicates('name')[['name', 'family_SPID']]
    A = A.merge(E, on='name', how='left')
    A['y5'] = A.stage.map({0: 0, 2: 1, 3: 2, 4: 3, 1: 4})
    A = A[~A.name.isin(pd.read_csv(f'{P}/qc/wrong_dreem_hypnogram_nights.csv').name)]
    A = A.sort_values(['name', 'epoch']).reset_index(drop=True)
    A.to_parquet(f'{W}/eval_sensor_pred.parquet', index=False, compression=None)
    return A


def common(A):
    m = A.mask_quality.fillna(False).astype(bool) & A.y.notna()
    for k in ALL:
        m &= A[f'{k}_5m'].notna()
    return A[m]


def epoch_metrics(S):
    rows, c4, c5 = [], [], []
    for k, lab in {**ALL, 'empatica': 'Empatica'}.items():
        if k == 'empatica':
            s = S[S.empatica.notna()]
            yt, yp = (s.y > 0).astype(int), s.empatica.astype(int)
            rows.append(dict(model=lab, epochs=len(s), ws_kappa=cohen_kappa_score(yt, yp), ws_acc=accuracy_score(yt, yp),
                             sleep_F1=f1_score(yt, yp, pos_label=1), wake_F1=f1_score(yt, yp, pos_label=0),
                             wake_recall=((yp == 0) & (yt == 0)).sum() / (yt == 0).sum()))
            continue
        y4, p4 = S.y.astype(int).to_numpy(), S[f'{k}_5m'].astype(int).to_numpy()
        y5, p5 = S.y5.astype(int).to_numpy(), S[f'{k}_5'].astype(int).to_numpy()
        r = dict(model=lab, epochs=len(S), ws_kappa=cohen_kappa_score(y4 > 0, p4 > 0), ws_acc=accuracy_score(y4 > 0, p4 > 0),
                 sleep_F1=f1_score(y4 > 0, p4 > 0), wake_F1=f1_score(y4 > 0, p4 > 0, pos_label=False),
                 wake_recall=((p4 == 0) & (y4 == 0)).sum() / (y4 == 0).sum(),
                 kappa4=cohen_kappa_score(y4, p4), acc4=accuracy_score(y4, p4), macroF1_4=f1_score(y4, p4, average='macro'),
                 kappa5=cohen_kappa_score(y5, p5), acc5=accuracy_score(y5, p5), macroF1_5=f1_score(y5, p5, average='macro'))
        pr, rc, f1, _ = precision_recall_fscore_support(y4, p4, labels=range(4), zero_division=0)
        for i, c in enumerate(N4):
            r[f'{c}_P4'], r[f'{c}_R4'], r[f'{c}_F1_4'] = pr[i], rc[i], f1[i]
        pr, rc, f1, _ = precision_recall_fscore_support(y5, p5, labels=range(5), zero_division=0)
        for i, c in enumerate(N5):
            r[f'{c}_P5'], r[f'{c}_R5'], r[f'{c}_F1_5'] = pr[i], rc[i], f1[i]
        rows.append(r)
        for names, yt, yp, out in [(N4, y4, p4, c4), (N5, y5, p5, c5)]:
            cm = confusion_matrix(yt, yp, labels=range(len(names)))
            cm = cm / cm.sum(1, keepdims=True)
            for i, a in enumerate(names):
                out.append(dict(model=lab, dreem=a, **{f'pred_{b}': cm[i, j] for j, b in enumerate(names)}))
    return pd.DataFrame(rows), pd.DataFrame(c4), pd.DataFrame(c5)


def night_tables(A):
    pt.MODELS = {'empatica': 'Empatica', **{f'{k}_5m': v for k, v in ALL.items()}}
    N = pt.nights(A.assign(mask_quality=A.mask_quality.fillna(False).astype(bool)))
    S = pt.agreement(N)
    G = N[N.pct_scored >= 80]
    K = pd.DataFrame([dict(model=lab, measure=f'{w} kappa per night', median=G[f'{c}_{m}'].median(),
                           q25=G[f'{c}_{m}'].quantile(.25), q75=G[f'{c}_{m}'].quantile(.75), nights=G[f'{c}_{m}'].notna().sum())
                      for m, lab in pt.MODELS.items() for c, w in [('kappa', '4-stage'), ('kappa_ws', 'wake/sleep')]
                      if f'{c}_{m}' in G])
    return N, S, K


def n1n2(A):
    """N1 and N2 minutes per night (5-stage) vs Dreem, nights with >= 80 % scored."""
    good = A.groupby('name').y.apply(lambda x: x.notna().mean()) >= 0.8
    G = A[A.name.isin(good[good].index)]
    rows = []
    for name, g in G.groupby('name'):
        r = dict(name=name, SPID=g.SPID.iloc[0])
        both = g[g.y5.notna()]
        for src in ['y5'] + [f'{k}_5' for k in ALL]:
            b = both[both[src].notna()]
            for i, c in [(1, 'N1'), (2, 'N2')]:
                r[f'{c}_{src}'] = (b[src] == i).sum() / 2
        rows.append(r)
    N = pd.DataFrame(rows)
    out = []
    for k, lab in ALL.items():
        for c in ['N1', 'N2']:
            d = N[['SPID', f'{c}_y5', f'{c}_{k}_5']].dropna()
            a, b = d.iloc[:, 1], d.iloc[:, 2]
            wa, wb = a - a.groupby(d.SPID).transform('mean'), b - b.groupby(d.SPID).transform('mean')
            out.append(dict(model=lab, measure=f'{c} (min)', nights=len(d), dreem_mean=a.mean(), model_mean=b.mean(),
                            bias=(b - a).mean(), r=pearsonr(a, b)[0], within_child_r=pearsonr(wa, wb)[0]))
    return pd.DataFrame(out)


def child_metrics(S, N, C):
    rows = []
    for spid, d in S.groupby('SPID'):
        if len(d) < 200:
            continue
        r = dict(SPID=spid, epochs=len(d), family=d.family_SPID.fillna(d.SPID).iloc[0])
        for k in ALL:
            y4, p4 = d.y.astype(int), d[f'{k}_5m'].astype(int)
            y5, p5 = d.y5.astype(int), d[f'{k}_5'].astype(int)
            r[f'kappa4_{k}'] = cohen_kappa_score(y4, p4)
            r[f'kappa5_{k}'] = cohen_kappa_score(y5, p5)
            r[f'macroF1_{k}'] = f1_score(y4, p4, labels=range(4), average='macro', zero_division=0)
            r[f'wakeF1_{k}'] = f1_score(y4 > 0, p4 > 0, pos_label=False, zero_division=0)
            r[f'REMF1_{k}'] = f1_score(y4 == 3, p4 == 3, zero_division=0) if (y4 == 3).any() else np.nan
        rows.append(r)
    K = pd.DataFrame(rows)
    G = N[N.pct_scored >= 80]
    err = {'SPID': G.SPID}
    for k in ['empatica'] + [f'{m}_5m' for m in ALL]:
        for key in ['TST', 'WASO', 'n_awak']:
            err[f'abs_{key}_{k}'] = (G[f'{key}_{k}'] - G[f'{key}_y']).abs()
    Ech = pd.DataFrame(err).groupby('SPID').mean().reset_index()
    fam = S.groupby('SPID').family_SPID.first().reset_index()
    Ech = Ech.merge(fam, on='SPID', how='left')
    Ech['family'] = Ech.family_SPID.fillna(Ech.SPID)
    return K.merge(C, on='SPID', how='left'), Ech.merge(C, on='SPID', how='left')


def mlm_tests(df, metrics):
    """metric ~ NDD (autism and/or ADHD vs TD) + age + male + (1 | family)."""
    rows = []
    for met in metrics:
        d = df.dropna(subset=[met, 'group4', 'age', 'male']).copy()
        d['ndd'] = (d.group4 != 'TD').astype(float)
        d['male'] = d.male.astype(float)
        fit = smf.mixedlm(f'{met} ~ ndd + age + male', d, groups=d.family).fit(reml=False)
        r = dict(metric=met, children=len(d), families=d.family.nunique())
        for g, x in d.groupby(d.ndd.map({0.0: 'TD', 1.0: 'NDD'}))[met].agg(['mean', 'std', 'count']).iterrows():
            r[f'{g}_mean'], r[f'{g}_sd'], r[f'{g}_n'] = x['mean'], x['std'], x['count']
        for v in ['ndd', 'age', 'male']:
            r[f'b_{v}'], r[f'se_{v}'], r[f'p_{v}'] = fit.params[v], fit.bse[v], fit.pvalues[v]
        rows.append(r)
    return pd.DataFrame(rows)


def paired(K):
    rows = []
    for met in ['kappa4', 'kappa5', 'macroF1', 'wakeF1', 'REMF1']:
        for a, b in [('ppg', 'raw'), ('acc', 'raw'), ('ppg', 'acc'), ('raw', 'lgbm')]:
            x = K[[f'{met}_{a}', f'{met}_{b}']].dropna()
            dlt = x.iloc[:, 0] - x.iloc[:, 1]
            rows.append(dict(metric=met, a=ALL[a], b=ALL[b], children=len(x), mean_a=x.iloc[:, 0].mean(),
                             mean_b=x.iloc[:, 1].mean(), mean_diff=dlt.mean(), share_a_higher=(dlt > 0).mean(),
                             p=wilcoxon(dlt).pvalue))
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    A = build()
    S = common(A)
    print(f'common epoch set: {len(S):,} epochs, {S.name.nunique()} nights, {S.SPID.nunique()} children')
    M, C4, C5 = epoch_metrics(S)
    M.to_csv(f'{OUT}/epoch_metrics.csv', index=False)
    C4.to_csv(f'{OUT}/confusion4.csv', index=False)
    C5.to_csv(f'{OUT}/confusion5.csv', index=False)
    N, NA, K = night_tables(A)
    NA.to_csv(f'{OUT}/night_agreement.csv', index=False)
    K.to_csv(f'{OUT}/per_night_kappa.csv', index=False)
    N.to_csv(f'{OUT}/nights.csv', index=False)
    n1n2(A).to_csv(f'{OUT}/n1n2_minutes.csv', index=False)
    Cm = pd.read_csv(CHILD, usecols=['SPID', 'group4', 'age', 'male', 'asd', 'adhd'])
    KC, EC = child_metrics(S, N, Cm)
    KC.to_csv(f'{OUT}/child_metrics.csv', index=False)
    EC.to_csv(f'{OUT}/child_night_errors.csv', index=False)
    G = pd.concat([mlm_tests(KC, [f'{m}_{k}' for k in ALL for m in ['kappa4', 'kappa5', 'macroF1', 'wakeF1', 'REMF1']]),
                   mlm_tests(EC, [c for c in EC.columns if c.startswith('abs_')])])
    G.to_csv(f'{OUT}/group_age_mlm.csv', index=False)
    T = paired(KC)
    T.to_csv(f'{OUT}/child_paired_tests.csv', index=False)
    pd.set_option('display.width', 250)
    print(M.set_index('model').T.round(3).to_string())
    print(NA[['model', 'measure', 'nights', 'bias', 'loa_low', 'loa_high', 'MAE', 'r', 'ICC_A1', 'within_child_r', 'child_mean_r']].round(2).to_string(index=False))
    print(K.round(2).to_string(index=False))
    print(G[['metric', 'children', 'families', 'TD_mean', 'NDD_mean', 'b_ndd', 'p_ndd', 'b_age', 'p_age']].round(3).to_string(index=False))
    print(T.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
