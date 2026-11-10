"""
Convert PhysioNet datasets to ShieldSense CSVs (time_s,hr,spo2 at 1 Hz) + event label files.

    python convert_datasets.py --apnea-ecg PATH_TO/apnea-ecg-database-1.0.0 --ucddb PATH_TO/ucddb-1.0.0/files --out datasets_csv

Apnea-ECG : SpO2 from the a??r / b??r / c??r respiration record (100 Hz); HR derived from the ECG
            (R-peak detection, neurokit2). Labels: expert apnea annotation per minute (.apn).
UCDDB     : SpO2 and oximeter Pulse channels (8 Hz) from the .rec (EDF) file.
            Labels: scored respiratory events from *_respevt.txt.
Requires: pip install wfdb mne neurokit2 numpy pandas
"""
import argparse, os, glob, shutil, tempfile, warnings, datetime as dt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
SPO2_OK = (50, 100)
HR_OK = (30, 220)


def to_1hz(x, fs, ok):
    """Median per second; out-of-range samples -> NaN; short gaps (<=10 s) interpolated."""
    x = np.asarray(x, float)
    x[(x < ok[0]) | (x > ok[1])] = np.nan
    n = int(len(x) // fs)
    x = x[:int(n * fs)].reshape(n, int(fs)) if float(fs).is_integer() else \
        np.array([x[int(i * fs):int((i + 1) * fs)] for i in range(n)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        y = np.nanmedian(x, axis=1)
    return pd.Series(y).interpolate(limit=10, limit_area="inside").to_numpy()


def hr_from_ecg(ecg, fs):
    import neurokit2 as nk
    clean = nk.ecg_clean(ecg, sampling_rate=fs)
    _, info = nk.ecg_peaks(clean, sampling_rate=fs, correct_artifacts=True)
    peaks = np.asarray(info["ECG_R_Peaks"])
    rr = np.diff(peaks) / fs
    t_beat = peaks[1:] / fs
    hr_beat = 60.0 / rr
    good = (hr_beat > HR_OK[0]) & (hr_beat < HR_OK[1])
    t_beat, hr_beat = t_beat[good], hr_beat[good]
    # robustify against missed/extra beats: rolling median over 5 beats
    hr_beat = pd.Series(hr_beat).rolling(5, center=True, min_periods=1).median().to_numpy()
    n = int(len(ecg) / fs)
    grid = np.arange(n)
    hr = np.interp(grid, t_beat, hr_beat, left=np.nan, right=np.nan)
    # blank seconds more than 5 s from any detected beat (ECG lost)
    idx = np.searchsorted(t_beat, grid)
    near = np.minimum(np.abs(t_beat[np.clip(idx, 0, len(t_beat) - 1)] - grid),
                      np.abs(t_beat[np.clip(idx - 1, 0, len(t_beat) - 1)] - grid))
    hr[near > 5] = np.nan
    return hr


def save(out, name, hr, spo2):
    n = min(len(hr), len(spo2))
    df = pd.DataFrame({"time_s": np.arange(n), "hr": np.round(hr[:n], 1), "spo2": np.round(spo2[:n], 1)})
    df = df.dropna()
    df.to_csv(os.path.join(out, f"{name}.csv"), index=False)
    return df


def convert_apnea_ecg(src, out):
    import wfdb
    rows = []
    for hea in sorted(glob.glob(os.path.join(src, "*r.hea"))):
        rec = os.path.basename(hea)[:-4]          # e.g. a01r
        base = rec[:-1]                            # a01
        if not os.path.exists(os.path.join(src, base + ".dat")):
            continue
        h = wfdb.rdheader(os.path.join(src, rec))
        if "SpO2" not in h.sig_name:
            continue
        r = wfdb.rdrecord(os.path.join(src, rec), channel_names=["SpO2"])
        spo2 = to_1hz(r.p_signal[:, 0], r.fs, SPO2_OK)
        e = wfdb.rdrecord(os.path.join(src, base))
        hr = hr_from_ecg(e.p_signal[:, 0], e.fs)
        df = save(out, f"apnea-ecg_{base}", hr, spo2)
        if os.path.exists(os.path.join(src, base + ".apn")):
            a = wfdb.rdann(os.path.join(src, base), "apn")
            pd.DataFrame({"onset_s": (a.sample / e.fs).astype(int), "duration_s": 60,
                          "type": ["APNEA" if s == "A" else "NORMAL" for s in a.symbol]}) \
              .to_csv(os.path.join(out, f"apnea-ecg_{base}_events.csv"), index=False)
        rows.append((f"apnea-ecg_{base}", len(df) / 3600))
        print(f"  apnea-ecg {base}: {len(df)/3600:.1f} h", flush=True)
    return rows


def _parse_respevt(path, start_tod):
    ev = []
    for line in open(path, errors="ignore"):
        p = line.split()
        if len(p) < 3 or p[0].count(":") != 2:
            continue
        try:
            hh, mm, ss = map(int, p[0].split(":"))
            dur = float(p[2]) if p[2].replace(".", "").isdigit() else float(p[3])
        except ValueError:
            continue
        t = hh * 3600 + mm * 60 + ss - start_tod
        if t < 0:
            t += 86400                             # crossed midnight
        ev.append((int(t), dur, p[1]))
    return pd.DataFrame(ev, columns=["onset_s", "duration_s", "type"])


def convert_ucddb(src, out):
    import mne
    rows = []
    tmp = tempfile.mkdtemp()
    for rec in sorted(glob.glob(os.path.join(src, "ucddb*.rec"))):
        name = os.path.basename(rec)[:-4]
        edf = os.path.join(tmp, name + ".edf")
        shutil.copy(rec, edf)
        raw = mne.io.read_raw_edf(edf, include=["SpO2", "Pulse"], preload=True, verbose=False)
        fs = raw.info["sfreq"]                     # mne upsamples all channels to the fastest rate
        d = dict(zip(raw.ch_names, raw.get_data()))
        spo2 = to_1hz(d["SpO2"], fs, SPO2_OK)
        hr = to_1hz(d["Pulse"], fs, HR_OK)
        df = save(out, f"ucddb_{name[5:]}", hr, spo2)
        md = raw.info["meas_date"]
        start_tod = md.hour * 3600 + md.minute * 60 + md.second
        ev_file = os.path.join(src, name + "_respevt.txt")
        if os.path.exists(ev_file):
            _parse_respevt(ev_file, start_tod).to_csv(os.path.join(out, f"ucddb_{name[5:]}_events.csv"), index=False)
        os.remove(edf)
        rows.append((f"ucddb_{name[5:]}", len(df) / 3600))
        print(f"  ucddb {name}: {len(df)/3600:.1f} h", flush=True)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--apnea-ecg"); ap.add_argument("--ucddb"); ap.add_argument("--out", default="datasets_csv")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.apnea_ecg:
        print("Apnea-ECG:"); convert_apnea_ecg(a.apnea_ecg, a.out)
    if a.ucddb:
        print("UCDDB:"); convert_ucddb(a.ucddb, a.out)
    print("done ->", a.out)
