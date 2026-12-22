# WindRamp-UQ full pipeline as a single script (Kaggle, CPU, internet enabled).
# Deep-sequence baselines use the same target (t+6 steps) and test samples as the ensemble, seeds 42-44.
# Also writes the per-state calibration sample counts (Fallback_counts.csv).

display=print


# 1. Environment, packages and deterministic setup
import os, sys, time, json, math, random, re, warnings, zipfile, gc, subprocess, platform
from pathlib import Path
warnings.filterwarnings('ignore')

SEED=42
random.seed(SEED)
import numpy as np
np.random.seed(SEED)

def ensure_package(import_name, pip_name=None):
    try:
        return __import__(import_name)
    except Exception:
        subprocess.check_call([sys.executable,'-m','pip','install','-q',pip_name or import_name])
        return __import__(import_name)

for imp,pip in [
    ('pandas','pandas>=2.1'),('sklearn','scikit-learn>=1.4'),('scipy','scipy>=1.11'),
    ('lightgbm','lightgbm>=4.3'),('xgboost','xgboost>=2.0'),('catboost','catboost>=1.2'),
    ('river','river>=0.21'),('shap','shap>=0.45'),('optuna','optuna>=3.6'),('openpyxl','openpyxl>=3.1')]:
    ensure_package(imp,pip)

import pandas as pd
import matplotlib.pyplot as plt
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.metrics import (mean_absolute_error,mean_squared_error,r2_score,
                             precision_recall_fscore_support,confusion_matrix,
                             balanced_accuracy_score,average_precision_score)
from sklearn.inspection import permutation_importance
from sklearn.utils.class_weight import compute_sample_weight
from scipy.stats import norm
from lightgbm import LGBMRegressor,LGBMClassifier
from xgboost import XGBRegressor,XGBClassifier
from catboost import CatBoostRegressor
from river.drift import ADWIN,PageHinkley
import optuna, shap, joblib, requests
optuna.logging.set_verbosity(optuna.logging.WARNING)

ROOT=Path('/tmp/wr')
DATA=ROOT/'data'; CACHE=ROOT/'cache'; OUT=Path('/kaggle/working/out')
TAB=OUT/'tables'; FIG=OUT/'figures'; MOD=OUT/'models'
for p in [ROOT,DATA,CACHE,OUT,TAB,FIG,MOD]: p.mkdir(parents=True,exist_ok=True)

print('Python:',sys.version)
print('Platform:',platform.platform())
print('ROOT:',ROOT)

# 2. Full-run configuration
FULL_MODE=True
RUN_OPTUNA=True
RUN_DEEP=True
RUN_EXTERNAL=True
RUN_ROBUSTNESS=True
RUN_DRIFT=True

HORIZONS={'10min':1,'30min':3,'60min':6,'3h':18,'6h':36,'12h':72,'24h':144}
ALPHA=0.10
RATED_KW=2050.0
MAX_TRAIN_ROWS=180000 if FULL_MODE else 40000
OPTUNA_TRIALS=15 if FULL_MODE else 4
BOOTSTRAP_REPS=500 if FULL_MODE else 100
DEEP_EPOCHS=25 if FULL_MODE else 6
DEEP_MAX_TRAIN=100000 if FULL_MODE else 20000
SEQ_LEN=36
SHAP_SAMPLE=1200 if FULL_MODE else 300

PRIMARY_FILES=[
 ('Kelmarsh_SCADA_2016_3082.zip','https://zenodo.org/records/16807551/files/Kelmarsh_SCADA_2016_3082.zip?download=1'),
 ('Kelmarsh_SCADA_2017_3083.zip','https://zenodo.org/records/16807551/files/Kelmarsh_SCADA_2017_3083.zip?download=1')]
EXTERNAL_FILES=[
 ('Penmanshiel_SCADA_2016_WT01-10_3107.zip','https://zenodo.org/records/16807304/files/Penmanshiel_SCADA_2016_WT01-10_3107.zip?download=1'),
 ('Penmanshiel_SCADA_2016_WT11-15_3107.zip','https://zenodo.org/records/16807304/files/Penmanshiel_SCADA_2016_WT11-15_3107.zip?download=1')]
DATASET_DOIS={'Kelmarsh':'10.5281/zenodo.16807551','Penmanshiel':'10.5281/zenodo.16807304'}
print('FULL_MODE=',FULL_MODE,'| RUN_EXTERNAL=',RUN_EXTERNAL,'| RUN_DEEP=',RUN_DEEP)

# 3. Robust real-data download and extraction — no synthetic fallback
from urllib.request import urlretrieve

def download_stream(url,dest,min_bytes=1_000_000,retries=4):
    dest=Path(dest)
    if dest.exists() and dest.stat().st_size>=min_bytes:
        print('[CACHE]',dest.name,f'{dest.stat().st_size/1e6:.1f} MB'); return dest
    tmp=dest.with_suffix(dest.suffix+'.part')
    headers={'User-Agent':'Mozilla/5.0 WindRamp-UQ academic reproducibility'}
    for a in range(1,retries+1):
        try:
            with requests.get(url,stream=True,timeout=(30,240),headers=headers,allow_redirects=True) as r:
                r.raise_for_status(); total=int(r.headers.get('content-length',0)); done=0
                with open(tmp,'wb') as f:
                    for chunk in r.iter_content(chunk_size=8*1024*1024):
                        if chunk:
                            f.write(chunk); done+=len(chunk)
                            if total and done%(80*1024*1024)<8*1024*1024:
                                print(f'  {dest.name}: {100*done/total:5.1f}%')
            if tmp.stat().st_size<min_bytes: raise RuntimeError('downloaded file too small')
            tmp.replace(dest); print('[DOWNLOADED]',dest.name,f'{dest.stat().st_size/1e6:.1f} MB'); return dest
        except Exception as e:
            print(f'[retry {a}/{retries}]',dest.name,e); time.sleep(3*a)
    raise RuntimeError(f'Real dataset download failed: {url}')

def extract_zip(zp,dest):
    zp,dest=Path(zp),Path(dest); marker=dest/'.extract_ok'
    if marker.exists(): print('[EXTRACT CACHE]',dest); return dest
    dest.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(zp) as z:
        bad=z.testzip()
        if bad: raise RuntimeError(f'Corrupt zip member: {bad}')
        z.extractall(dest)
    marker.write_text('ok'); print('[EXTRACTED]',zp.name,'->',dest); return dest

primary_root=DATA/'kelmarsh'; external_root=DATA/'penmanshiel'
for name,url in PRIMARY_FILES:
    extract_zip(download_stream(url,DATA/name),primary_root/name.replace('.zip',''))
if RUN_EXTERNAL:
    for name,url in EXTERNAL_FILES:
        extract_zip(download_stream(url,DATA/name),external_root/name.replace('.zip',''))
print('Primary CSVs:',len(list(primary_root.rglob('*.csv'))))
print('External CSVs:',len(list(external_root.rglob('*.csv'))) if RUN_EXTERNAL else 0)

# ============================================================
# CELL 4 — FINAL ROBUST KELMARSH + PENMANSHIEL SCADA LOADER
# v2.2 encoding/delimiter/header-safe
# NO SYNTHETIC FALLBACK
# ============================================================

import re
import csv
import codecs
import gc
from pathlib import Path

import numpy as np
import pandas as pd


# ------------------------------------------------------------
# 1. Normalize signal names
# ------------------------------------------------------------
def norm_name(s):
    s = str(s).replace("\ufeff", "").replace("\x00", "")
    s = s.strip().lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


# ------------------------------------------------------------
# 2. Semantic signal matcher
# ------------------------------------------------------------
def best_col(cols, kind):

    scored = []

    for c in cols:

        s = norm_name(c)
        score = None

        # ---------------- TIMESTAMP ----------------
        if kind == "time":

            if s == "date and time":
                score = 200

            elif s in {
                "datetime",
                "date time",
                "timestamp",
                "time stamp"
            }:
                score = 190

            elif "date" in s and "time" in s:
                score = 180

            elif "timestamp" in s:
                score = 170

        # ---------------- ACTIVE POWER ----------------
        elif kind == "power":

            bad = [
                "reactive",
                "apparent",
                "factor",
                "energy",
                "setpoint",
                "potential",
                "lost production",
                "standard deviation",
                "stddev",
                "minimum",
                "maximum",
                "min ",
                "max "
            ]

            if not any(x in s for x in bad):

                if s == "power kw":
                    score = 220

                elif s == "power":
                    score = 215

                elif s.startswith("active power"):
                    score = 210

                elif "active power" in s:
                    score = 205

                elif s.startswith("power "):
                    score = 195

                elif "power" in s:
                    score = 160

        # ---------------- WIND SPEED ----------------
        elif kind == "wind_speed":

            bad = [
                "standard deviation",
                "stddev",
                "minimum",
                "maximum",
                "min ",
                "max ",
                "sensor 1",
                "sensor 2"
            ]

            if not any(x in s for x in bad):

                if s in {
                    "wind speed",
                    "wind speed m s"
                }:
                    score = 220

                elif s.startswith("wind speed"):
                    score = 210

                elif "wind speed" in s:
                    score = 190

        # ---------------- WIND DIRECTION ----------------
        elif kind == "wind_dir":

            bad = [
                "standard deviation",
                "stddev",
                "minimum",
                "maximum"
            ]

            if not any(x in s for x in bad):

                if s in {
                    "wind direction",
                    "wind direction deg"
                }:
                    score = 220

                elif s.startswith("wind direction"):
                    score = 210

                elif "wind direction" in s:
                    score = 200

                # only secondary fallbacks
                elif "nacelle direction" in s:
                    score = 140

                elif "nacelle position" in s:
                    score = 130

                elif "vane position" in s:
                    score = 120

        if score is not None:
            scored.append((score, c))

    if not scored:
        return None

    scored.sort(
        key=lambda x: x[0],
        reverse=True
    )

    return scored[0][1]


# ------------------------------------------------------------
# 3. Detect encoding from raw bytes
# ------------------------------------------------------------
def encoding_candidates(path):

    raw = Path(path).read_bytes()[:65536]

    encs = []

    # BOM-based detection
    if raw.startswith(codecs.BOM_UTF8):
        encs.append("utf-8-sig")

    if raw.startswith(codecs.BOM_UTF16_LE):
        encs += ["utf-16", "utf-16-le"]

    elif raw.startswith(codecs.BOM_UTF16_BE):
        encs += ["utf-16", "utf-16-be"]

    # Null bytes strongly indicate UTF-16 even without BOM
    null_ratio = (
        raw.count(b"\x00") / max(len(raw), 1)
    )

    if null_ratio > 0.05:
        encs += [
            "utf-16",
            "utf-16-le",
            "utf-16-be"
        ]

    # Ordinary fallbacks
    encs += [
        "utf-8-sig",
        "utf-8",
        "cp1252",
        "latin1"
    ]

    # preserve order / remove duplicates
    return list(dict.fromkeys(encs)), null_ratio


# ------------------------------------------------------------
# 4. Detect likely delimiter from decoded sample
# ------------------------------------------------------------
def delimiter_candidates(path, encoding):

    raw = Path(path).read_bytes()[:131072]

    try:
        txt = raw.decode(
            encoding,
            errors="replace"
        )
    except Exception:
        return [",", ";", "\t", "|"]

    txt = txt.replace("\x00", "")

    lines = [
        x for x in txt.splitlines()
        if x.strip()
    ][:20]

    if not lines:
        return [",", ";", "\t", "|"]

    sample = "\n".join(lines)

    ranked = []

    # csv.Sniffer first
    try:
        sn = csv.Sniffer().sniff(
            sample,
            delimiters=",;\t|"
        )
        ranked.append(sn.delimiter)
    except Exception:
        pass

    # rank by frequency
    for sep in [",", ";", "\t", "|"]:

        counts = [
            line.count(sep)
            for line in lines
        ]

        med = float(
            np.median(counts)
        ) if counts else 0

        ranked.append(
            (med, sep)
        )

    freq = [
        x[1]
        for x in sorted(
            [
                x for x in ranked
                if isinstance(x, tuple)
            ],
            reverse=True
        )
    ]

    explicit = [
        x for x in ranked
        if isinstance(x, str)
    ]

    return list(
        dict.fromkeys(
            explicit + freq + [
                ",", ";", "\t", "|"
            ]
        )
    )


# ------------------------------------------------------------
# 5. Inspect one file robustly
# ------------------------------------------------------------
def inspect_schema(path):

    encs, null_ratio = encoding_candidates(
        path
    )

    best = None

    for enc in encs:

        seps = delimiter_candidates(
            path,
            enc
        )

        for sep in seps:

            # Greenbyte usually begins at row 0,
            # but tolerate metadata rows.
            for header_row in range(0, 11):

                try:

                    h = pd.read_csv(
                        path,
                        sep=sep,
                        header=header_row,
                        nrows=5,
                        encoding=enc,
                        engine="python",
                        on_bad_lines="skip"
                    )

                except Exception:
                    continue

                cols = list(h.columns)

                # wrong decoding/delimiter often gives one column
                if len(cols) < 4:
                    continue

                found = {
                    k: best_col(
                        cols,
                        k
                    )
                    for k in [
                        "time",
                        "power",
                        "wind_speed",
                        "wind_dir"
                    ]
                }

                score = sum(
                    v is not None
                    for v in found.values()
                )

                candidate = {
                    "score": score,
                    "encoding": enc,
                    "sep": sep,
                    "header": header_row,
                    "schema": found,
                    "ncols": len(cols),
                    "null_ratio": null_ratio,
                    "columns": cols
                }

                if (
                    best is None
                    or score > best["score"]
                    or (
                        score == best["score"]
                        and len(cols) > best["ncols"]
                    )
                ):
                    best = candidate

                # all four required fields found
                if score == 4:
                    return candidate

    return best


# ------------------------------------------------------------
# 6. Turbine ID extraction
# ------------------------------------------------------------
def turbine_from_path(path, farm):

    stem = Path(path).stem

    if farm.lower().startswith("kel"):

        patterns = [
            r"Turbine_Data_Kelmarsh[_ -]0?(\d+)",
            r"Kelmarsh[_ -]0?(\d+)",
            r"WT0?(\d+)"
        ]

    else:

        patterns = [
            r"Turbine_Data_Penmanshiel[_ -](?:WT)?0?(\d+)",
            r"Penmanshiel[_ -](?:WT)?0?(\d+)",
            r"WT0?(\d+)"
        ]

    for pat in patterns:

        m = re.search(
            pat,
            stem,
            flags=re.I
        )

        if m:
            return (
                f"T{int(m.group(1)):02d}"
            )

    m = re.search(
        r"(?:^|[_ -])0?(\d{1,2})(?:[_ -]|$)",
        stem
    )

    return (
        f"T{int(m.group(1)):02d}"
        if m
        else stem[:40]
    )


# ------------------------------------------------------------
# 7. Read a validated telemetry file
# ------------------------------------------------------------
def read_scada_file(path, farm):

    fmt = inspect_schema(path)

    if (
        fmt is None
        or fmt["score"] < 4
    ):
        return None, fmt

    sch = fmt["schema"]

    use = list(
        dict.fromkeys(
            [
                sch["time"],
                sch["power"],
                sch["wind_speed"],
                sch["wind_dir"]
            ]
        )
    )

    try:

        x = pd.read_csv(
            path,
            sep=fmt["sep"],
            header=fmt["header"],
            encoding=fmt["encoding"],
            engine="python",
            usecols=use,
            on_bad_lines="skip"
        )

    except Exception as e:

        print(
            "[FULL READ FAILED]",
            Path(path).name,
            repr(e)
        )

        return None, fmt

    t = pd.to_datetime(
        x[sch["time"]],
        errors="coerce",
        dayfirst=True,
        utc=True
    )

    z = pd.DataFrame({
        "time":
            t.dt.tz_convert(None),

        "POWER_RAW":
            pd.to_numeric(
                x[sch["power"]],
                errors="coerce"
            ),

        "WIND_SPEED":
            pd.to_numeric(
                x[sch["wind_speed"]],
                errors="coerce"
            ),

        "WIND_DIR":
            pd.to_numeric(
                x[sch["wind_dir"]],
                errors="coerce"
            )
    })

    z["TURBINE"] = turbine_from_path(
        path,
        farm
    )

    z["FARM"] = farm

    z = z.dropna(
        subset=[
            "time",
            "POWER_RAW"
        ]
    )

    if len(z) < 100:
        return None, fmt

    return z, fmt


# ------------------------------------------------------------
# 8. Complete farm loader
# ------------------------------------------------------------
def load_farm(root, farm):

    root = Path(root)

    all_csv = sorted(
        root.rglob("*.csv")
    )

    candidates = [
        p for p in all_csv
        if (
            "turbine_data" in p.name.lower()
            and "status" not in p.name.lower()
        )
    ]

    print(
        f"\n[{farm}] CSV files discovered:",
        len(all_csv)
    )

    print(
        f"[{farm}] turbine telemetry candidates:",
        len(candidates)
    )

    if not candidates:

        raise RuntimeError(
            f"No Turbine_Data CSV files found under {root}"
        )

    good = []
    rejected = []

    for p in candidates:

        z, fmt = read_scada_file(
            p,
            farm
        )

        if z is None:

            rejected.append(
                {
                    "file": p.name,
                    "format": fmt
                }
            )

            continue

        good.append(z)

        print(
            "\n[VALID]",
            p.name
        )

        print(
            "   turbine :",
            z["TURBINE"].iloc[0]
        )

        print(
            "   rows    :",
            f"{len(z):,}"
        )

        print(
            "   encoding:",
            fmt["encoding"]
        )

        print(
            "   sep     :",
            repr(fmt["sep"])
        )

        print(
            "   header  :",
            fmt["header"]
        )

        print(
            "   columns :",
            fmt["schema"]
        )

    if not good:

        # Raw-byte diagnostics so another generic error is impossible.
        print(
            "\n========== RAW FILE DIAGNOSTICS =========="
        )

        for p in candidates[:3]:

            raw = p.read_bytes()[:300]

            encs, nr = encoding_candidates(
                p
            )

            print(
                "\nFILE:",
                p.name
            )

            print(
                "SIZE:",
                p.stat().st_size
            )

            print(
                "FIRST 80 RAW BYTES:",
                repr(raw[:80])
            )

            print(
                "NULL RATIO:",
                nr
            )

            print(
                "ENCODING CANDIDATES:",
                encs
            )

            for enc in encs[:4]:

                try:

                    preview = raw.decode(
                        enc,
                        errors="replace"
                    )

                    print(
                        f"[{enc}]",
                        repr(
                            preview[:220]
                        )
                    )

                except Exception as e:
                    print(
                        f"[{enc}] decode error:",
                        repr(e)
                    )

        raise RuntimeError(
            "SCADA files exist, but no file passed schema validation. "
            "Copy the RAW FILE DIAGNOSTICS block if this occurs."
        )

    d = pd.concat(
        good,
        ignore_index=True
    )

    d = (
        d
        .sort_values(
            [
                "TURBINE",
                "time"
            ]
        )
        .drop_duplicates(
            [
                "TURBINE",
                "time"
            ],
            keep="last"
        )
        .reset_index(drop=True)
    )

    # Detect whether power was stored in MW or kW.
    q99 = float(
        d["POWER_RAW"]
        .abs()
        .quantile(.99)
    )

    scale = (
        1000.0
        if q99 < 10
        else 1.0
    )

    d["POWER_KW"] = (
        d["POWER_RAW"] * scale
    )

    d["POWER_N"] = (
        d["POWER_KW"]
        / RATED_KW
    )

    d["WIND_DIR"] = np.mod(
        d["WIND_DIR"],
        360
    )

    # Physical filtering
    d = d[
        (d.POWER_KW >= -0.10*RATED_KW)
        & (d.POWER_KW <= 1.30*RATED_KW)
        & (
            d.WIND_SPEED.isna()
            | (
                (d.WIND_SPEED >= 0)
                & (d.WIND_SPEED <= 50)
            )
        )
    ].copy()

    print(
        f"\n[{farm}] FINAL REAL TELEMETRY"
    )

    print(
        "Rows:",
        f"{len(d):,}"
    )

    print(
        "Turbines:",
        d.TURBINE.nunique()
    )

    print(
        "IDs:",
        sorted(
            d.TURBINE.unique()
        )
    )

    print(
        "Period:",
        d.time.min(),
        "→",
        d.time.max()
    )

    print(
        "Power scale:",
        scale
    )

    return d


# ============================================================
# 9. LOAD REAL DATA
# ============================================================

primary_raw = load_farm(
    primary_root,
    "Kelmarsh"
)

external_raw = (
    load_farm(
        external_root,
        "Penmanshiel"
    )
    if RUN_EXTERNAL
    else pd.DataFrame()
)


# ============================================================
# 10. HARD DATASET INTEGRITY GATE
# ============================================================

if primary_raw.TURBINE.nunique() != 6:

    raise RuntimeError(
        "Kelmarsh integrity failure: "
        f"expected exactly 6 turbines, found "
        f"{primary_raw.TURBINE.nunique()} "
        f"{sorted(primary_raw.TURBINE.unique())}"
    )

if RUN_EXTERNAL:

    if external_raw.TURBINE.nunique() < 10:

        raise RuntimeError(
            "Penmanshiel integrity failure: "
            f"only {external_raw.TURBINE.nunique()} turbines discovered."
        )


summary = (
    primary_raw
    .groupby("TURBINE")
    .agg(
        N=("time", "size"),
        Start=("time", "min"),
        End=("time", "max"),
        WindMean=("WIND_SPEED", "mean"),
        PowerMean_kW=("POWER_KW", "mean"),
        PowerP99_kW=(
            "POWER_KW",
            lambda s:
            s.quantile(.99)
        )
    )
    .reset_index()
)

display(summary)

print(
    "\n✅ KELMARSH REAL-DATA INTEGRITY PASSED"
)

if RUN_EXTERNAL:
    print(
        "✅ PENMANSHIEL REAL-DATA INTEGRITY PASSED"
    )

# 5. 10-minute alignment, quality flags and dataset registry

def align_one(g):
    tid=g.TURBINE.iloc[0]; farm=g.FARM.iloc[0]
    z=g.sort_values('time').set_index('time')[['POWER_KW','POWER_N','WIND_SPEED','WIND_DIR']].resample('10min').mean()
    z['WIND_MISSING_ORIG']=z.WIND_SPEED.isna().astype('float32')
    z['WIND_SPEED']=z.WIND_SPEED.interpolate(limit=2,limit_area='inside')
    ang=np.deg2rad(z.WIND_DIR)
    ss=pd.Series(np.sin(ang),index=z.index).interpolate(limit=2,limit_area='inside')
    cc=pd.Series(np.cos(ang),index=z.index).interpolate(limit=2,limit_area='inside')
    z['WIND_DIR']=np.mod(np.rad2deg(np.arctan2(ss,cc)),360)
    z=z.reset_index(); z['TURBINE']=tid; z['FARM']=farm
    return z

def align_farm(d): return pd.concat([align_one(g) for _,g in d.groupby('TURBINE',sort=True)],ignore_index=True)

primary=align_farm(primary_raw); external=align_farm(external_raw) if RUN_EXTERNAL else pd.DataFrame()
del primary_raw,external_raw; gc.collect()

def reg_row(name,d,doi,role):
    return {'Dataset':name,'DOI':doi,'Cadence':'10 min','AlignedRows':len(d),'Turbines':d.TURBINE.nunique(),
            'Start':d.time.min(),'End':d.time.max(),'Role':role,'SyntheticDataUsed':False}
registry=pd.DataFrame([
    reg_row('Kelmarsh',primary,'10.5281/zenodo.16807551','Primary development + turbine/time holdout'),
    reg_row('Penmanshiel',external,'10.5281/zenodo.16807304','Independent cross-farm zero-shot validation') if RUN_EXTERNAL else {}]).dropna(how='all')
registry.to_csv(TAB/'Table_00_Dataset_Registry.csv',index=False); display(registry)

# 6. Multi-scale leakage-safe feature base (computed once per farm)
LAGS=[1,2,3,6,12,18,36,72,144]
ROLLS=[6,12,18,36,72,144]

def spectral_features(a,window=36):
    a=np.asarray(a,dtype=np.float32); out=np.full((len(a),5),np.nan,dtype=np.float32)
    if len(a)<window: return out
    w=sliding_window_view(a,window_shape=window); valid=np.isfinite(w).all(axis=1)
    if valid.any():
        ff=np.abs(np.fft.rfft(w[valid],axis=1))[:,1:]; prob=ff/(ff.sum(axis=1,keepdims=True)+1e-12)
        ent=-(prob*np.log(prob+1e-12)).sum(axis=1)/np.log(ff.shape[1]+1e-12)
        vals=np.column_stack([ff[:,0],ff[:,1],ff[:,2],ent,np.sqrt(np.mean(np.diff(w[valid],axis=1)**2,axis=1))])
        out[np.where(valid)[0]+window-1]=vals.astype(np.float32)
    return out

def feature_one(g):
    q=g.sort_values('time').copy().reset_index(drop=True)
    q['hour_sin']=np.sin(2*np.pi*q.time.dt.hour/24).astype('float32'); q['hour_cos']=np.cos(2*np.pi*q.time.dt.hour/24).astype('float32')
    doy=q.time.dt.dayofyear
    q['doy_sin']=np.sin(2*np.pi*doy/365.25).astype('float32'); q['doy_cos']=np.cos(2*np.pi*doy/365.25).astype('float32')
    q['dir_sin']=np.sin(np.deg2rad(q.WIND_DIR)).astype('float32'); q['dir_cos']=np.cos(np.deg2rad(q.WIND_DIR)).astype('float32')
    base=['POWER_N','WIND_SPEED','dir_sin','dir_cos','hour_sin','hour_cos','doy_sin','doy_cos']
    stat=[]; temp=[]; beh=[]; spec=[]
    for v in ['POWER_N','WIND_SPEED']:
        for lag in LAGS:
            c=f'{v}_lag{lag}'; q[c]=q[v].shift(lag).astype('float32'); temp.append(c)
        for r in ROLLS:
            sr=q[v].shift(1).rolling(r,min_periods=r)
            for fn in ['mean','std','min','max']:
                c=f'{v}_{fn}{r}'; q[c]=getattr(sr,fn)().astype('float32'); stat.append(c)
    p1=q.POWER_N.shift(1)
    q['POWER_absdiff_mean36']=p1.diff().abs().rolling(36).mean().astype('float32')
    q['POWER_zero_ratio36']=(p1.abs()<0.005).astype(float).rolling(36).mean().astype('float32')
    q['POWER_ramp_std36']=p1.diff().rolling(36).std().astype('float32')
    q['POWER_trend36']=((p1-p1.shift(35))/35).astype('float32')
    q['POWER_acf1_36']=p1.rolling(36).corr(p1.shift(1)).astype('float32')
    q['WIND_trend36']=((q.WIND_SPEED.shift(1)-q.WIND_SPEED.shift(36))/35).astype('float32')
    q['missing_wind_ratio36']=q.WIND_MISSING_ORIG.shift(1).rolling(36).mean().astype('float32')
    beh=['POWER_absdiff_mean36','POWER_zero_ratio36','POWER_ramp_std36','missing_wind_ratio36']
    temp += ['POWER_trend36','POWER_acf1_36','WIND_trend36']
    sf=spectral_features(q.POWER_N.shift(1).to_numpy(),36)
    for j,n in enumerate(['FFT_H1','FFT_H2','FFT_H3','FFT_entropy','Haar_detail_energy']): q[n]=sf[:,j]; spec.append(n)
    features=base+stat+temp+beh+spec
    keep=['time','TURBINE','FARM','POWER_KW','POWER_N','WIND_SPEED']+features
    q=q[keep].replace([np.inf,-np.inf],np.nan).reset_index(drop=True)
    return q,features,{'Base':base,'Statistical':stat,'Temporal':temp,'Behavioral':beh,'Spectral':spec}

def feature_farm(d):
    parts=[];features=groups=None
    for _,g in d.groupby('TURBINE',sort=True):
        z,features,groups=feature_one(g); parts.append(z)
    return pd.concat(parts,ignore_index=True),features,groups

primary_feat,FEATURES,FEATURE_GROUPS=feature_farm(primary)
external_feat,FEATURES_EXT,_=feature_farm(external) if RUN_EXTERNAL else (pd.DataFrame(),[],{})
assert FEATURES==FEATURES_EXT or not RUN_EXTERNAL
print('Features:',len(FEATURES),'| Primary feature rows:',len(primary_feat),'| External:',len(external_feat))

primary_feat=primary_feat.loc[:,~primary_feat.columns.duplicated()].copy()
external_feat=external_feat.loc[:,~external_feat.columns.duplicated()].copy()
FEATURES=list(dict.fromkeys(FEATURES)); assert len(FEATURES)==86

# 7. Mandatory turbine-wise + chronological split and integrity plan
primary_turbines=sorted(primary_feat.TURBINE.unique())
if len(primary_turbines)<6: raise RuntimeError(f'Expected 6 Kelmarsh turbines; discovered {primary_turbines}')
TRAIN_TURBINES=primary_turbines[:3]; VAL_TURBINE=primary_turbines[3]; TEST_TURBINE=primary_turbines[4]; SECONDARY_TURBINE=primary_turbines[5]

times=np.sort(primary_feat.time.unique())
T70=pd.Timestamp(times[int(.70*(len(times)-1))]); T80=pd.Timestamp(times[int(.80*(len(times)-1))]); T90=pd.Timestamp(times[int(.90*(len(times)-1))])

split_plan=pd.DataFrame([
 {'Partition':'Train','Turbines':','.join(TRAIN_TURBINES),'TimeRule':f'time <= {T70}','Purpose':'Fit base and ramp models'},
 {'Partition':'Validation','Turbines':VAL_TURBINE,'TimeRule':f'time <= {T70}','Purpose':'Base-model weighting/model choice'},
 {'Partition':'Adaptation tuning','Turbines':VAL_TURBINE,'TimeRule':f'{T70} < time <= {T80}','Purpose':'Drift-gate selection only'},
 {'Partition':'Conformal calibration','Turbines':VAL_TURBINE,'TimeRule':f'{T80} < time <= {T90}','Purpose':'Conformal residual pools only'},
 {'Partition':'Primary untouched test','Turbines':TEST_TURBINE,'TimeRule':f'time > {T90}','Purpose':'Final primary evidence'},
 {'Partition':'Secondary untouched turbine','Turbines':SECONDARY_TURBINE,'TimeRule':f'time > {T90}','Purpose':'Within-farm turbine-transfer evidence'}])
split_plan.to_csv(TAB/'Table_01_Split_Plan.csv',index=False); display(split_plan)

def horizon_data(base,h):
    parts=[]
    for _,g in base.groupby('TURBINE',sort=True):
        q=g.sort_values('time').copy()
        q['TARGET_N']=q.POWER_N.shift(-h); q['TARGET_KW']=q.POWER_KW.shift(-h); q['RAMP_DELTA_N']=q.TARGET_N-q.POWER_N
        q=q.dropna(subset=['TARGET_N','TARGET_KW']+FEATURES).reset_index(drop=True); parts.append(q)
    return pd.concat(parts,ignore_index=True)

def split_horizon(q):
    tr=q[q.TURBINE.isin(TRAIN_TURBINES)&(q.time<=T70)].copy()
    va=q[(q.TURBINE==VAL_TURBINE)&(q.time<=T70)].copy()
    ad=q[(q.TURBINE==VAL_TURBINE)&(q.time>T70)&(q.time<=T80)].copy()
    cp=q[(q.TURBINE==VAL_TURBINE)&(q.time>T80)&(q.time<=T90)].copy()
    te=q[(q.TURBINE==TEST_TURBINE)&(q.time>T90)].copy()
    te2=q[(q.TURBINE==SECONDARY_TURBINE)&(q.time>T90)].copy()
    for n,z in {'train':tr,'validation':va,'adapt':ad,'conformal':cp,'test':te,'test2':te2}.items():
        if len(z)<500: raise RuntimeError(f'{n} split too small: {len(z)}')
    return tr,va,ad,cp,te,te2

def cap_train(df,n=MAX_TRAIN_ROWS):
    if len(df)<=n: return df
    idx=np.linspace(0,len(df)-1,n,dtype=int); return df.iloc[idx].copy()

# 8. Optuna tuning on 60-min horizon — train -> validation only
DEFAULT_LGBM=dict(n_estimators=450,learning_rate=.035,num_leaves=31,max_depth=-1,min_child_samples=30,
                  subsample=.9,colsample_bytree=.9,reg_lambda=.1)
q60=horizon_data(primary_feat,HORIZONS['60min']); tr60,va60,ad60,cp60,te60,te260=split_horizon(q60)
train60=cap_train(tr60)
if RUN_OPTUNA:
    def objective(trial):
        pars=dict(n_estimators=trial.suggest_int('n_estimators',250,700),learning_rate=trial.suggest_float('learning_rate',.015,.08,log=True),
                  num_leaves=trial.suggest_int('num_leaves',20,70),max_depth=trial.suggest_int('max_depth',5,12),
                  min_child_samples=trial.suggest_int('min_child_samples',20,80),subsample=trial.suggest_float('subsample',.75,1.0),
                  colsample_bytree=trial.suggest_float('colsample_bytree',.70,1.0),reg_lambda=trial.suggest_float('reg_lambda',1e-4,2.0,log=True))
        m=LGBMRegressor(**pars,random_state=SEED,n_jobs=-1,verbosity=-1); m.fit(train60[FEATURES],train60.TARGET_N)
        return float(np.sqrt(mean_squared_error(va60.TARGET_N,m.predict(va60[FEATURES]))))
    study=optuna.create_study(direction='minimize',sampler=optuna.samplers.TPESampler(seed=SEED)); study.optimize(objective,n_trials=OPTUNA_TRIALS,show_progress_bar=True)
    LGBM_PARAMS={**DEFAULT_LGBM,**study.best_params}; optuna_df=study.trials_dataframe(); optuna_df.to_csv(TAB/'Table_02_Optuna_Trials.csv',index=False)
else:
    LGBM_PARAMS=DEFAULT_LGBM; optuna_df=pd.DataFrame()
print('Selected LGBM:',LGBM_PARAMS)
del q60,tr60,va60,ad60,cp60,te60,te260,train60; gc.collect()

# 9. Forecasting model factory, metrics and ensemble utilities

def model_factory():
    return {
      'Ridge':Pipeline([('scale',StandardScaler()),('model',Ridge(alpha=1.0))]),
      'RandomForest':RandomForestRegressor(n_estimators=180,min_samples_leaf=3,max_features=.75,n_jobs=-1,random_state=SEED),
      'ExtraTrees':ExtraTreesRegressor(n_estimators=260,min_samples_leaf=2,max_features=.8,n_jobs=-1,random_state=SEED),
      'LightGBM':LGBMRegressor(**LGBM_PARAMS,random_state=SEED,n_jobs=-1,verbosity=-1),
      'XGBoost':XGBRegressor(n_estimators=380,max_depth=7,learning_rate=.035,subsample=.9,colsample_bytree=.9,
                             objective='reg:squarederror',tree_method='hist',n_jobs=-1,random_state=SEED),
      'CatBoost':CatBoostRegressor(iterations=380,depth=7,learning_rate=.04,loss_function='RMSE',verbose=False,random_seed=SEED,thread_count=-1)}

def rmse(y,p): return float(np.sqrt(mean_squared_error(y,p)))
def smape(y,p): return float(100*np.mean(2*np.abs(p-y)/(np.abs(y)+np.abs(p)+1e-8)))

def forecast_metrics(y,p,persistence,horizon,model):
    y=np.asarray(y); p=np.asarray(p); persistence=np.asarray(persistence)
    r=rmse(y,p); rp=rmse(y,persistence)
    return {'Horizon':horizon,'Model':model,'N':len(y),'MAE':mean_absolute_error(y,p),'RMSE':r,'nRMSE':r,
            'sMAPE_pct':smape(y,p),'R2':r2_score(y,p),'Skill_vs_Persistence_pct':100*(1-r/(rp+1e-12))}

def validation_weights(y,pred_dict):
    e={n:rmse(y,p) for n,p in pred_dict.items()}; inv={n:1/(v+1e-8) for n,v in e.items()}; s=sum(inv.values())
    return {n:v/s for n,v in inv.items()},e

def combine(pred_dict,w): return sum(w[n]*np.asarray(pred_dict[n]) for n in w)

def pred_matrix(pred_dict,names): return np.column_stack([np.asarray(pred_dict[n]) for n in names])

# 10. Drift-gated horizon-delayed adaptive ensemble (never forces adaptation)

def new_detectors(): return ADWIN(),PageHinkley()

def adaptive_stream(P,y,static_pred,init_w,horizon_steps,times,blend=.2,eta=.08,gate_len=144,state=None):
    # Exact horizon-delayed feedback: a forecast error is used only when its target timestamp is observable.
    P=np.asarray(P,float); y=np.asarray(y,float); static_pred=np.asarray(static_pred,float); times=pd.to_datetime(np.asarray(times))
    if state is None:
        w=np.asarray(init_w,float).copy(); ad,ph=new_detectors(); gate=0; pending=[]; scale=max(float(np.nanstd(y)),.05)
    else:
        w=state['w'].copy(); ad=state['ad']; ph=state['ph']; gate=int(state['gate']); pending=list(state.get('pending',[])); scale=float(state.get('scale',max(float(np.nanstd(y)),.05)))
    w=np.maximum(w,1e-8); w/=w.sum(); out=np.zeros(len(y)); wh=np.zeros((len(y),P.shape[1])); active=np.zeros(len(y),bool); events=[]
    horizon_delta=pd.Timedelta(minutes=10*int(horizon_steps))
    def consume(entry,current_i):
        nonlocal w,gate
        yy,pp,pred=entry['y'],entry['P'],entry['pred']; ens_err=abs(yy-pred)/scale
        ad.update(float(ens_err)); ph.update(float(ens_err)); drift=False
        if ad.drift_detected: events.append({'Index':current_i,'Detector':'ADWIN','Signal':ens_err}); drift=True
        if ph.drift_detected: events.append({'Index':current_i,'Detector':'PageHinkley','Signal':ens_err}); drift=True
        if drift: gate=max(gate,gate_len)
        if gate>0 and blend>0:
            losses=np.abs(pp-yy)/scale; w*=np.exp(-eta*losses); w=np.maximum(w,1e-8); w/=w.sum(); gate-=1
    for i,t in enumerate(times):
        still=[]
        for entry in pending:
            if entry['available']<=t: consume(entry,i)
            else: still.append(entry)
        pending=still
        pa=float(P[i]@w); active[i]=gate>0 and blend>0
        out[i]=(1-blend)*static_pred[i]+blend*pa if active[i] else static_pred[i]; wh[i]=w
        pending.append({'available':t+horizon_delta,'y':float(y[i]),'P':P[i].copy(),'pred':float(out[i])})
    return out,wh,pd.DataFrame(events),{'w':w,'ad':ad,'ph':ph,'gate':gate,'pending':pending,'scale':scale},active

def select_adaptation(P,y,static_pred,init_w,horizon_steps,times):
    rows=[]; best=None
    for blend in [0.0,.10,.20,.30,.40]:
        configs=[(.0,0)] if blend==0 else [(e,g) for e in [.04,.08,.12] for g in [72,144,288]]
        for eta,gate in configs:
            p,_,ev,_,act=adaptive_stream(P,y,static_pred,init_w,horizon_steps,times,blend,eta,gate)
            row={'Blend':blend,'Eta':eta,'GateLen':gate,'RMSE':rmse(y,p),'MAE':mean_absolute_error(y,p),
                 'DriftEvents':len(ev),'GateActiveRate':float(np.mean(act))}; rows.append(row)
            if best is None or row['RMSE']<best['RMSE']: best=row
    return pd.DataFrame(rows),best

# 11. Dedicated train-defined ramp classifier and conformal utilities
RAMP_NAMES={-1:'DownRamp',0:'Normal',1:'UpRamp'}

def ramp_label(delta,lo,hi): return np.where(delta<lo,-1,np.where(delta>hi,1,0))

def ramp_classifier_candidates():
    return {
      'LightGBM_Ramp':LGBMClassifier(n_estimators=400,learning_rate=.04,num_leaves=31,class_weight='balanced',random_state=SEED,n_jobs=-1,verbosity=-1),
      'XGBoost_Ramp':XGBClassifier(n_estimators=350,max_depth=6,learning_rate=.04,subsample=.9,colsample_bytree=.9,
                                   objective='multi:softprob',num_class=3,tree_method='hist',n_jobs=-1,random_state=SEED)}

def fit_ramp_classifier(tr,va,features,lo,hi):
    ytr=ramp_label(tr.RAMP_DELTA_N.values,lo,hi); yv=ramp_label(va.RAMP_DELTA_N.values,lo,hi)
    map3={-1:0,0:1,1:2}; inv={0:-1,1:0,2:1}; best=None; rows=[]
    for name,m in ramp_classifier_candidates().items():
        yy=np.array([map3[x] for x in ytr]); sw=compute_sample_weight('balanced',yy)
        try: m.fit(tr[features],yy,sample_weight=sw)
        except TypeError: m.fit(tr[features],yy)
        pv=m.predict(va[features]); pred=np.array([inv[int(x)] for x in pv])
        pr,re,f1,_=precision_recall_fscore_support(yv,pred,labels=[-1,0,1],average='macro',zero_division=0)
        rows.append({'Model':name,'MacroPrecision':pr,'MacroRecall':re,'MacroF1':f1})
        if best is None or f1>best[0]: best=(f1,name,m)
    return best[2],best[1],pd.DataFrame(rows)

def finite_quantile(a,alpha=ALPHA):
    a=np.asarray(a,float); a=a[np.isfinite(a)]
    if len(a)==0: return np.nan
    level=min(1.0,math.ceil((len(a)+1)*(1-alpha))/len(a))
    try: return float(np.quantile(a,level,method='higher'))
    except TypeError: return float(np.quantile(a,level,interpolation='higher'))

def conformal_pools(y,p,pred_state,min_n=40):
    resid=np.abs(np.asarray(y)-np.asarray(p)); pooled=finite_quantile(resid)
    q={}
    for s in [-1,0,1]:
        r=resid[np.asarray(pred_state)==s]; q[s]=finite_quantile(r) if len(r)>=min_n else pooled
    return q,pooled

def conformal_apply(p,pred_state,q,pooled):
    qq=np.array([q.get(int(s),pooled) for s in pred_state],float)
    return np.asarray(p)-qq,np.asarray(p)+qq,qq

FALLBACK=[]


# 12. Full seven-horizon primary experiment
FORECAST_ROWS=[]; WEIGHT_ROWS=[]; ADAPT_ROWS=[]; RAMP_ROWS=[]; CONFORMAL_ROWS=[]; EFF_ROWS=[]
SECONDARY_ROWS=[]; DRIFT_ROWS=[]; STORES={}; MODELS={}; RAMP_MODELS={}

for hn,h in HORIZONS.items():
    print('\n===',hn,'===')
    q=horizon_data(primary_feat,h); tr,va,ad,cp,te,te2=split_horizon(q); trfit=cap_train(tr)
    mods=model_factory(); pv={}; pad={}; pcp={}; pt={}; pt2={}
    persistence=te.POWER_N.values; persistence2=te2.POWER_N.values
    FORECAST_ROWS.append(forecast_metrics(te.TARGET_N,persistence,persistence,hn,'Persistence'))
    for name,m in mods.items():
        st=time.perf_counter(); m.fit(trfit[FEATURES],trfit.TARGET_N); fit_s=time.perf_counter()-st
        pv[name]=m.predict(va[FEATURES]); pad[name]=m.predict(ad[FEATURES]); pcp[name]=m.predict(cp[FEATURES]); pt[name]=m.predict(te[FEATURES]); pt2[name]=m.predict(te2[FEATURES])
        EFF_ROWS.append({'Horizon':hn,'Model':name,'Fit_s':fit_s,'TrainRows':len(trfit)})
        FORECAST_ROWS.append(forecast_metrics(te.TARGET_N,pt[name],persistence,hn,name))
    names=list(mods); w,verr=validation_weights(va.TARGET_N.values,pv); wvec=np.array([w[n] for n in names])
    for n in names: WEIGHT_ROWS.append({'Horizon':hn,'Model':n,'Weight':w[n],'Validation_RMSE':verr[n]})
    static_ad=combine(pad,w); static_cp=combine(pcp,w); static_te=combine(pt,w); static_te2=combine(pt2,w)
    FORECAST_ROWS.append(forecast_metrics(te.TARGET_N,static_te,persistence,hn,'Static_ValidationWeighted_Ensemble'))

    # adaptation parameters selected on adaptation-tuning split only
    P_ad=pred_matrix(pad,names); search,best=select_adaptation(P_ad,ad.TARGET_N.values,static_ad,wvec,h,ad.time.values)
    search['Horizon']=hn; ADAPT_ROWS.extend(search.to_dict('records'))
    blend,eta,gate=float(best['Blend']),float(best['Eta']),int(best['GateLen'])
    _,_,_,state,_=adaptive_stream(P_ad,ad.TARGET_N.values,static_ad,wvec,h,ad.time.values,blend,eta,gate)
    P_cp=pred_matrix(pcp,names); dyn_cp,_,ev_cp,state,act_cp=adaptive_stream(P_cp,cp.TARGET_N.values,static_cp,wvec,h,cp.time.values,blend,eta,gate,state)
    P_te=pred_matrix(pt,names); dyn_te,wh,ev_te,state_te,act_te=adaptive_stream(P_te,te.TARGET_N.values,static_te,wvec,h,te.time.values,blend,eta,gate,state)
    selected_te=dyn_te if blend>0 else static_te
    selected_cp=dyn_cp if blend>0 else static_cp
    final_name='WindRamp_UQ_DriftGated' if blend>0 else 'WindRamp_UQ_Static'
    FORECAST_ROWS.append(forecast_metrics(te.TARGET_N,selected_te,persistence,hn,final_name))
    for _,r in ev_te.iterrows(): DRIFT_ROWS.append({'Horizon':hn,'Index':int(r.Index),'Time':str(te.time.iloc[int(r.Index)]),'Detector':r.Detector,'Signal':r.Signal})

    # train-defined ramp events and dedicated classifier
    rlo,rhi=np.quantile(tr.RAMP_DELTA_N.values,[.05,.95]); ramp_model,ramp_name,ramp_sel=fit_ramp_classifier(trfit,va,FEATURES,rlo,rhi)
    yp=ramp_model.predict(te[FEATURES]); yp=np.where(yp==0,-1,np.where(yp==1,0,1)); yt=ramp_label(te.RAMP_DELTA_N.values,rlo,rhi)
    ypcp=ramp_model.predict(cp[FEATURES]); ypcp=np.where(ypcp==0,-1,np.where(ypcp==1,0,1))
    pr,re_,f1,_=precision_recall_fscore_support(yt,yp,labels=[-1,0,1],average='macro',zero_division=0)
    ybin=label_binarize(yt,classes=[-1,0,1]); prob=ramp_model.predict_proba(te[FEATURES])
    try: prauc=average_precision_score(ybin,prob,average='macro')
    except Exception: prauc=np.nan
    RAMP_ROWS.append({'Horizon':hn,'RampModel':ramp_name,'DownThreshold_N':rlo,'UpThreshold_N':rhi,'MacroPrecision':pr,'MacroRecall':re_,'MacroF1':f1,
                      'Macro_PR_AUC':prauc,'TrueRampRate':np.mean(yt!=0),'FalseAlarmRate':np.mean((yt==0)&(yp!=0)),'MissedRampRate':np.mean((yt!=0)&(yp==0))})

    # predicted-state-conditioned conformal residual pools; audit by TRUE state on untouched test
    cq,pooled=conformal_pools(cp.TARGET_N.values,selected_cp,ypcp)
    FALLBACK.append({'Horizon':hn,'CalN':len(cp),'PredDown':int((ypcp==-1).sum()),'PredNormal':int((ypcp==0).sum()),'PredUp':int((ypcp==1).sum()),'q_down':cq[-1],'q_normal':cq[0],'q_up':cq[1],'q_pooled':pooled,'rlo':float(rlo),'rhi':float(rhi),'TestN':len(te),'TrainN':len(trfit)})
    pd.DataFrame(FALLBACK).to_csv(TAB/'Fallback_counts.csv',index=False)
    lo,hi,qq=conformal_apply(selected_te,yp,cq,pooled)
    for sname,sval in [('Overall',None),('DownRamp',-1),('Normal',0),('UpRamp',1)]:
        mask=np.ones(len(te),bool) if sval is None else yt==sval
        if mask.sum():
            CONFORMAL_ROWS.append({'Horizon':hn,'State':sname,'N':int(mask.sum()),'PICP':float(np.mean((te.TARGET_N.values[mask]>=lo[mask])&(te.TARGET_N.values[mask]<=hi[mask]))),
                                   'MPIW_N':float(np.mean((hi-lo)[mask])),'MeanQ':float(np.mean(qq[mask])),'TargetCoverage':1-ALPHA})

    SECONDARY_ROWS.append(forecast_metrics(te2.TARGET_N,static_te2,persistence2,hn,'Static_Ensemble_SecondaryTurbine'))
    STORES[hn]={'h':h,'train':tr,'val':va,'adapt':ad,'cp':cp,'test':te,'test2':te2,'names':names,'weights':w,'static_test':static_te,
                'final_test':selected_te,'final_cp':selected_cp,'blend':blend,'eta':eta,'gate':gate,'drift_events':ev_te,'gate_active':act_te,
                'ramp_model':ramp_model,'ramp_pred':yp,'ramp_true':yt,'ramp_lo':rlo,'ramp_hi':rhi,'conf_lo':lo,'conf_hi':hi,'conf_q':qq,'models':mods,'pred_test':pt}
    MODELS[hn]=mods; RAMP_MODELS[hn]=ramp_model
    del q,trfit; gc.collect()

forecast_df=pd.DataFrame(FORECAST_ROWS); weights_df=pd.DataFrame(WEIGHT_ROWS); adapt_search_df=pd.DataFrame(ADAPT_ROWS)
ramp_df=pd.DataFrame(RAMP_ROWS); conformal_df=pd.DataFrame(CONFORMAL_ROWS); efficiency_df=pd.DataFrame(EFF_ROWS)
secondary_df=pd.DataFrame(SECONDARY_ROWS); drift_df=pd.DataFrame(DRIFT_ROWS)
for fn,df in [('Table_03_Primary_Forecasting.csv',forecast_df),('Table_04_Ensemble_Weights.csv',weights_df),('Table_05_Adaptation_Search.csv',adapt_search_df),
              ('Table_06_Ramp_Events.csv',ramp_df),('Table_07_Conditional_Conformal.csv',conformal_df),('Table_08_Efficiency.csv',efficiency_df),
              ('Table_09_Secondary_Turbine.csv',secondary_df),('Table_10_Drift_Events.csv',drift_df)]: df.to_csv(TAB/fn,index=False)
display(forecast_df[forecast_df.Model.str.startswith('WindRamp')].sort_values('Horizon'))
display(ramp_df); display(conformal_df)


# corrected deep-sequence baselines: same test rows and same 60-minute target as the ensemble
import tensorflow as tf
from tensorflow.keras import Sequential,Model
from tensorflow.keras.layers import Input,GRU,Conv1D,GlobalAveragePooling1D,Dense,LayerNormalization,MultiHeadAttention,Add,Dropout
from tensorflow.keras.callbacks import EarlyStopping
z=STORES['60min']
def seqs(rows):
    XX=[];YY=[];PP=[]
    for tid,r in rows.groupby('TURBINE',sort=False):
        g=primary[primary.TURBINE==tid].sort_values('time').reset_index(drop=True)
        ang=np.deg2rad(g.WIND_DIR.values)
        A=pd.DataFrame(np.column_stack([g.POWER_N.values,g.WIND_SPEED.values,np.sin(ang),np.cos(ang)])).ffill(limit=SEQ_LEN).fillna(0).values.astype('float32')
        pos=pd.Series(np.arange(len(g)),index=g.time)
        for i,y,p in zip(pos.loc[r.time].values,r.TARGET_N.values,r.POWER_N.values):
            assert i>=SEQ_LEN-1 and abs(A[i,0]-p)<1e-5 and abs(g.POWER_N.values[i+6]-y)<1e-5
            XX.append(A[i-SEQ_LEN+1:i+1]);YY.append(y)
    return np.asarray(XX,'float32'),np.asarray(YY,'float32')
Xtr,Ytr=seqs(z['train']); Xv,Yv=seqs(z['val']); Xt,Yt=seqs(z['test'])
if len(Xtr)>DEEP_MAX_TRAIN:
    ii=np.linspace(0,len(Xtr)-1,DEEP_MAX_TRAIN,dtype=int); Xtr,Ytr=Xtr[ii],Ytr[ii]
mu=Xtr.mean((0,1)); sd=Xtr.std((0,1))+1e-6; ym=Ytr.mean(); ysd=Ytr.std()+1e-6
Xtr=(Xtr-mu)/sd; Xv=(Xv-mu)/sd; Xt=(Xt-mu)/sd; ytr=(Ytr-ym)/ysd; yv=(Yv-ym)/ysd
def gru(): return Sequential([Input((SEQ_LEN,4)),GRU(48),Dropout(.1),Dense(1)])
def tcn(): return Sequential([Input((SEQ_LEN,4)),Conv1D(32,3,padding='causal',activation='relu'),Conv1D(48,3,padding='causal',dilation_rate=2,activation='relu'),Conv1D(64,3,padding='causal',dilation_rate=4,activation='relu'),GlobalAveragePooling1D(),Dense(1)])
def trans():
    inp=Input((SEQ_LEN,4)); x=Dense(48)(inp); a=MultiHeadAttention(num_heads=4,key_dim=12)(x,x); x=LayerNormalization()(Add()([x,a])); x=Dense(48,activation='relu')(x); return Model(inp,Dense(1)(GlobalAveragePooling1D()(x)))
rr=[]
for seed in [42,43,44]:
    for name,fac in {'GRU':gru,'TCN':tcn,'TransformerLite':trans}.items():
        tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(seed)
        m=fac(); m.compile('adam','mse'); st=time.perf_counter()
        h=m.fit(Xtr,ytr,validation_data=(Xv,yv),epochs=DEEP_EPOCHS,batch_size=256,verbose=0,callbacks=[EarlyStopping(patience=4,restore_best_weights=True)])
        fit_s=time.perf_counter()-st; p=m.predict(Xt,batch_size=512,verbose=0).ravel()*ysd+ym
        rr.append({'Model':name,'Seed':seed,'N':len(Yt),'RMSE':rmse(Yt,p),'MAE':float(mean_absolute_error(Yt,p)),'R2':float(r2_score(Yt,p)),'Fit_s':fit_s,'Epochs':len(h.history['loss'])})
        print(rr[-1],flush=True); pd.DataFrame(rr).to_csv(TAB/'Deep_corrected.csv',index=False)
ens=z['final_test']
pd.DataFrame([{'N':len(z['test']),'RMSE':rmse(z['test'].TARGET_N,ens),'MAE':float(mean_absolute_error(z['test'].TARGET_N,ens)),'R2':float(r2_score(z['test'].TARGET_N,ens))}]).to_csv(TAB/'Ensemble60.csv',index=False)
