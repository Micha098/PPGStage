"""
YASA and POPS staging of one Dreem night, on the Dreem epoch grid and with true epoch times.

Replaces the earlier staging runs, which cannot be joined to Dreem reliably:
  - YASA (dreem_processor.py, perform_sleep_scoring): the EEG was cropped at the first non-wear window before scoring
    (133 nights lost 161-1,740 epochs at the end), band-passed 0.5-25 Hz before YASA's own filtering, scored at the
    EDF header sample rate on the H5->EDF drift nights (header 249 / 251 Hz instead of ~250; epochs ~5 late by the end
    of the night), and timed from the EDF header clock.
  - POPS (cluster python_files/dreem_pops.py): scored on the native Dreem EDFs, which are clipped at +-500 uV, and
    saved without epoch times.

Here, for one recording of the recording table (SOP qc/dreem_recordings.csv):
  1. the unclipped H5-derived EDF (dreem/edf_unclipped/<SPID>/<name>) is read whole, F7-O1, F8-O2, F8-O1, F7-O2, no
     pre-filtering
  2. on the drift nights (qc/h52edf_drift_affected_nights.csv) the signal is resampled from its implied true rate to
     250 Hz
  3. the start is cropped to the next Dreem epoch boundary, so that every 30-s epoch is a Dreem epoch; epoch times are
     recording start (UTC) + offset + 30 s x epoch, and the Dreem stage is joined on time (+-15 s); a hypnogram that
     does not overlap the recording in time (after the known one-day Dreem date shift) is not used
  4. YASA (age and sex from metadata/SSP_participants.csv) on each channel; consensus stage = argmax of the mean
     F7-O1 and F8-O2 probabilities (the montage POPS uses)
  5. POPS (Luna, s2 library, two channels F7-O1 / F8-O2, default EDGER and filtering) on a temporary 250-Hz EDF of the
     same signal (physical range +-3,000 uV, so no clipping in the sleep range)

Output: <PROJ>/dreem/hypno_auto/<SPID>/auto_<name>.csv (name = recording file name, so short '_HHMM' recordings that
        share a morning date with the main night keep their own file), one row per epoch:
        epoch, time_utc, stage_dreem, yasa, yasa_conf, yasa_<ch> and yasa_<ch>_<W|N1|N2|N3|R> per channel,
        pops, pops_conf, pops_flag, pops_PP_<W|N1|N2|N3|R>
        Stage codes as Dreem: 0 W, 1 REM, 2 N1, 3 N2, 4 N3.

    python auto_staging.py <row of the recording table>      # one night
    python auto_staging.py --tasks > auto_staging_tasks      # disBatch task list, one line per night
    python auto_staging.py --relabel                         # re-join the Dreem stage of existing outputs only
Environment: conda env 'sleep' on rusty (yasa 0.6.4, mne 1.4.2, lunapi). SOP_PROJ overrides the project path.
"""
import os
import sys
import tempfile

import mne
import numpy as np
import pandas as pd
import yasa

PROJ = os.environ.get('SOP_PROJ', '/mnt/ceph/users/mhacohen/Sleep_Onset_prediction_model')
POPS_PATH = '/mnt/ceph/users/mhacohen/luna/luna-api-notebooks/pops'
CHANNELS = ['F7-O1', 'F8-O2', 'F8-O1', 'F7-O2']
FS = 250
EPOCH = 30
CODE = {'W': 0, 'R': 1, 'N1': 2, 'N2': 3, 'N3': 4}
STAGES = ['W', 'N1', 'N2', 'N3', 'R']
mne.set_log_level('ERROR')


def recordings():
    return pd.read_csv(f'{PROJ}/qc/dreem_recordings.csv').dropna(subset=['dest']).reset_index(drop=True)


def read_eeg(spid, rec):
    """Whole-night EEG (V) at exactly 250 Hz; the H5->EDF drift nights are resampled from their true rate."""
    raw = mne.io.read_raw_edf(f'{PROJ}/dreem/edf_unclipped/{spid}/{rec["name"]}', preload=False)
    raw.rename_channels(lambda c: c.removeprefix('EEG '))
    raw.pick([c for c in CHANNELS if c in raw.ch_names]).load_data()
    drift = pd.read_csv(f'{PROJ}/qc/h52edf_drift_affected_nights.csv')
    drift = drift[drift['bad']].set_index('name')['implied_true_fs']
    true_fs = float(drift.get(f'{rec["recording"]}.edf', raw.info['sfreq']))
    if true_fs != FS:
        raw = mne.io.RawArray(raw.get_data(), mne.create_info(raw.ch_names, true_fs, 'eeg')).resample(FS)
    return raw, true_fs


RAW_CODES = {'SLEEP-S0': 0, 'SLEEP-REM': 1, 'SLEEP-S1': 2, 'SLEEP-S2': 3, 'SLEEP-S3': 4}


def dreem_stages(spid, rec, t0, t1):
    """Dreem hypnogram of the morning date -> t (UTC), stage_dreem, restricted to this recording (t0..t1).

    Reads the harmonized tab-separated files (times rebuilt as first time + 30 s x row) and Dreem's raw 'Dreem
    Hypnogram Export' format (times of day only, dated from the recording start). Hypnograms dated exactly one day early (known Dreem date shift) are moved forward
    a day. Returns None if the file is missing or unreadable, or if it does not overlap the recording (it then belongs
    to another recording, e.g. the main night when this is a short '_HHMM' recording of the same date).
    """
    f = f'{PROJ}/dreem/hypno_dreem/{spid}/dreem_hypno_{spid}_{rec["morning_date"]}.csv'
    try:
        with open(f) as fh:
            raw_format = fh.readline().startswith('Dreem Hypnogram Export')
        if raw_format:
            with open(f) as fh:
                skip = next(i for i, line in enumerate(fh) if line.startswith('Sleep Stage'))
            d = pd.read_csv(f, sep='\t', skiprows=skip)
            tod = pd.to_timedelta(d['Time [hh:mm:ss]'])
            day = (tod.diff() < pd.Timedelta(0)).cumsum()
            local0 = pd.Timestamp(rec['start_local'])
            t = (local0.normalize() + tod + pd.to_timedelta(day, unit='D')).dt.tz_convert('UTC')
            d = pd.DataFrame({'t': t, 'stage_dreem': d['Sleep Stage'].map(RAW_CODES)})
        else:
            d = pd.read_csv(f, sep='\t')
            t = pd.to_datetime(d['time'], utc=True, format='mixed')
            # regular 30-s grid from the first row: in some harmonized files the rows after 06:00 carry the previous
            # day's date
            d = pd.DataFrame({'t': t.iloc[0] + pd.to_timedelta(EPOCH * np.arange(len(d)), unit='s'),
                              'stage_dreem': pd.to_numeric(d['Sleep Stage'], errors='coerce')})
    except (OSError, KeyError, ValueError, StopIteration, pd.errors.ParserError):
        return None
    d = d.dropna(subset=['t']).sort_values('t')
    if len(d) and abs(d['t'].iloc[0] + pd.Timedelta(days=1) - t0) < pd.Timedelta('5min'):
        d['t'] += pd.Timedelta(days=1)
    d = d[(d['t'] >= t0 - pd.Timedelta('30s')) & (d['t'] <= t1)]
    return d if d['stage_dreem'].notna().any() else None


def grid_offset(dreem, t0):
    """Seconds to crop from the recording start so that epochs fall on the Dreem epoch grid."""
    if dreem is None:
        return 0.0
    offset = (dreem['t'].iloc[0] - t0).total_seconds() % EPOCH
    return 0.0 if min(offset, EPOCH - offset) < 0.5 / FS else offset


def join_dreem(df, dreem):
    if dreem is None:
        return np.full(len(df), np.nan)
    m = pd.merge_asof(df[['time_utc']], dreem, left_on='time_utc', right_on='t', direction='nearest',
                      tolerance=pd.Timedelta('15s'))
    return m['stage_dreem'].to_numpy()


def write_edf(path, x_uv, labels, start):
    """Minimal EDF+ writer: 1-s records at FS, int16, physical range +-3,000 uV."""
    n_ch = len(labels)
    n_rec = x_uv.shape[1] // FS
    pmin, pmax = -3000, 3000
    x = np.clip(np.nan_to_num(x_uv[:, :n_rec * FS]), pmin, pmax)
    dig = np.round((x - pmin) / (pmax - pmin) * 65535 - 32768).astype('<i2')

    def f(v, w):
        return f'{v:<{w}}'[:w].encode('ascii')

    hdr = (f('0', 8) + f('X X X X', 80) + f(f'Startdate {start:%d-%b-%Y}'.upper() + ' X X X', 80)
           + f(f'{start:%d.%m.%y}', 8) + f(f'{start:%H.%M.%S}', 8) + f(256 * (n_ch + 1), 8) + f('', 44)
           + f(n_rec, 8) + f(1, 8) + f(n_ch, 4))
    for w, vals in [(16, labels), (80, [''] * n_ch), (8, ['uV'] * n_ch), (8, [pmin] * n_ch), (8, [pmax] * n_ch),
                    (8, [-32768] * n_ch), (8, [32767] * n_ch), (80, [''] * n_ch), (8, [FS] * n_ch),
                    (32, [''] * n_ch)]:
        hdr += b''.join(f(v, w) for v in vals)
    with open(path, 'wb') as o:
        o.write(hdr)
        o.write(dig.reshape(n_ch, n_rec, FS).transpose(1, 0, 2).tobytes())


def score_yasa(raw, age, male):
    out = {}
    for ch in raw.ch_names:
        sls = yasa.SleepStaging(raw, eeg_name=ch, metadata={'age': age, 'male': male})
        pred = sls.predict()
        prob = sls.predict_proba()[STAGES].to_numpy()
        out[f'yasa_{ch}'] = pd.Series(pred).map(CODE).to_numpy()
        for j, s in enumerate(STAGES):
            out[f'yasa_{ch}_{s}'] = prob[:, j]
    df = pd.DataFrame(out)
    pr = sum(df[[f'yasa_{ch}_{s}' for s in STAGES]].to_numpy() for ch in ['F7-O1', 'F8-O2'] if f'yasa_{ch}_W' in df)
    pr = pr / pr.sum(1, keepdims=True)
    df.insert(0, 'yasa', np.array([CODE[s] for s in STAGES])[pr.argmax(1)])
    df.insert(1, 'yasa_conf', pr.max(1))
    return df


def score_pops(raw, start):
    import lunapi as lp
    with tempfile.TemporaryDirectory() as tmp:
        edf = f'{tmp}/night.edf'
        write_edf(edf, raw.get_data(picks=['F7-O1', 'F8-O2'], units='uV'), ['F7_O1', 'F8_O2'], start)
        proj = lp.proj(verbose=False)
        proj.silence()
        p = proj.inst('night')
        p.attach_edf(edf)
        d = p.pops(s1='F7_O1', s2='F8_O2', path=POPS_PATH, lib='s2')
    if not isinstance(d, pd.DataFrame):
        raise RuntimeError(f'POPS failed: {d}')
    d = d.set_index(d['E'].astype(int) - 1)
    out = pd.DataFrame({'pops': d['PRED'].map(CODE), 'pops_conf': d['CONF'], 'pops_flag': d['FLAG']})
    for s in STAGES:
        out[f'pops_PP_{s}'] = d[f'PP_{s}']
    return out


def run(i):
    rec = recordings().loc[i]
    spid, date = rec['SPID'], rec['morning_date']
    out = f'{PROJ}/dreem/hypno_auto/{spid}/auto_{rec["name"].removesuffix(".edf")}.csv'
    if os.path.exists(out):
        return out
    raw, true_fs = read_eeg(spid, rec)
    t0 = pd.Timestamp(rec['start_utc'])
    dreem = dreem_stages(spid, rec, t0, t0 + pd.Timedelta(seconds=raw.times[-1]))
    offset = grid_offset(dreem, t0)
    if offset:
        raw.crop(tmin=offset)
    n_ep = len(raw.times) // (EPOCH * FS)
    df = pd.DataFrame({'epoch': np.arange(n_ep),
                       'time_utc': t0 + pd.to_timedelta(offset + EPOCH * np.arange(n_ep), unit='s')})
    df['stage_dreem'] = join_dreem(df, dreem)

    meta = pd.read_csv(f'{PROJ}/metadata/SSP_participants.csv').set_index('SPID')
    age = float(meta.loc[spid, 'age_months']) / 12 if spid in meta.index else None
    male = bool(meta.loc[spid, 'sex'] == 'Male') if spid in meta.index else None
    y = score_yasa(raw, age, male)
    p = score_pops(raw, (t0 + pd.Timedelta(seconds=offset)).to_pydatetime())
    df = pd.concat([df, y.iloc[:n_ep].reset_index(drop=True), p.reindex(range(n_ep))], axis=1)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False, float_format='%.4g')
    print(f'{spid} {date}: {n_ep} epochs, true fs {true_fs:.3f}, start offset {offset:.1f} s, '
          f'YASA {len(y)} / POPS {len(p)} epochs, Dreem scored {df.stage_dreem.notna().sum()} -> {out}')
    return out


def relabel(i):
    """Re-join the Dreem stage of an existing output (after a change to the hypnogram reading) without rescoring.
    Returns False if the Dreem epoch grid moved, i.e. the night must be rescored."""
    rec = recordings().loc[i]
    spid = rec['SPID']
    out = f'{PROJ}/dreem/hypno_auto/{spid}/auto_{rec["name"].removesuffix(".edf")}.csv'
    if not os.path.exists(out):
        return True
    df = pd.read_csv(out)
    df['time_utc'] = pd.to_datetime(df['time_utc'], utc=True)
    t0 = pd.Timestamp(rec['start_utc'])
    dreem = dreem_stages(spid, rec, t0, df['time_utc'].iloc[-1] + pd.Timedelta(seconds=EPOCH))
    if abs((df['time_utc'].iloc[0] - t0).total_seconds() - grid_offset(dreem, t0)) > 0.5:
        print(f'{rec["name"]}: Dreem grid moved, rescore')
        return False
    new = join_dreem(df, dreem)
    if not np.array_equal(np.nan_to_num(new, nan=-9), np.nan_to_num(df['stage_dreem'].to_numpy(float), nan=-9)):
        df['stage_dreem'] = new
        df.to_csv(out, index=False, float_format='%.4g')
        print(f'{rec["name"]}: Dreem stage re-joined ({np.isfinite(new).sum()} scored epochs)')
    return True


if __name__ == '__main__':
    if sys.argv[1] == '--tasks':
        here = os.path.abspath(__file__)
        for i in range(len(recordings())):
            print(f'source ~/slurm_files/init_conda.sh; python {here} {i} &> {PROJ}/dreem/hypno_auto/logs/{i}.log')
    elif sys.argv[1] == '--relabel':  # all recordings
        moved = [i for i in range(len(recordings())) if not relabel(i)]
        print(f'{len(moved)} recordings need rescoring: {moved}')
    else:
        run(int(sys.argv[1]))
