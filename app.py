import io
import json
import os
import re
import time
import zipfile
import warnings

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.tree import DecisionTreeRegressor

try:
    from xgboost import XGBRegressor

    HAS_XGB = True
except Exception:
    HAS_XGB = False

warnings.filterwarnings("ignore", category=FutureWarning)

MODEL_DIR = "saved_models"
MAX_FILE_MB = 200
MAX_ZIP_ENTRIES = 500

INDEX_COLS = ["unit", "cycle"]
SETTING_COLS = ["op_setting_1", "op_setting_2", "op_setting_3"]
SENSOR_COLS = [f"sensor_{i}" for i in range(1, 22)]
ALL_COLS = INDEX_COLS + SETTING_COLS + SENSOR_COLS

SUBSET_INFO = {
    "FD001": {"conditions": 1, "faults": 1},
    "FD002": {"conditions": 6, "faults": 1},
    "FD003": {"conditions": 1, "faults": 2},
    "FD004": {"conditions": 6, "faults": 2},
}

SENSOR_NAMES = {
    "sensor_1": "T2 Total temp at fan inlet", "sensor_2": "T24 Total temp at LPC outlet",
    "sensor_3": "T30 Total temp at HPC outlet", "sensor_4": "T50 Total temp at LPT outlet",
    "sensor_5": "P2 Pressure at fan inlet", "sensor_6": "P15 Total pressure in bypass duct",
    "sensor_7": "P30 Total pressure at HPC outlet", "sensor_8": "Nf Physical fan speed",
    "sensor_9": "Nc Physical core speed", "sensor_10": "epr Engine pressure ratio",
    "sensor_11": "Ps30 Static pressure at HPC outlet", "sensor_12": "phi Fuel flow / Ps30 ratio",
    "sensor_13": "NRf Corrected fan speed", "sensor_14": "NRc Corrected core speed",
    "sensor_15": "BPR Bypass ratio", "sensor_16": "farB Burner fuel-air ratio",
    "sensor_17": "htBleed Bleed enthalpy", "sensor_18": "Nf_dmd Demanded fan speed",
    "sensor_19": "PCNfR_dmd Demanded corrected fan speed", "sensor_20": "W31 HPT coolant bleed",
    "sensor_21": "W32 LPT coolant bleed",
}

ML_MODEL_NAMES = ["Linear Regression", "Decision Tree", "Random Forest", "XGBoost"]


FILE_PATTERN = re.compile(r"^(train|test|rul)_fd00([1-4])(?:\.txt)?$", re.IGNORECASE)


def match_dataset_name(path: str):
    base = os.path.basename(path.replace("\\", "/"))
    m = FILE_PATTERN.match(base)
    if not m:
        return None
    kind = m.group(1).lower()
    kind = "RUL" if kind == "rul" else kind
    return f"{kind}_FD00{m.group(2)}"


def extract_from_zip(raw: bytes):
    found, msgs = {}, []
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            infos = zf.infolist()
            if len(infos) > MAX_ZIP_ENTRIES:
                return {}, [f"ZIP has {len(infos)} entries (limit {MAX_ZIP_ENTRIES}); refused."]
            for info in infos:
                if info.is_dir():
                    continue
                key = match_dataset_name(info.filename)
                if key is None:
                    continue
                if info.file_size > MAX_FILE_MB * 1024 * 1024:
                    msgs.append(f"Skipped {info.filename}: larger than {MAX_FILE_MB} MB.")
                    continue
                if key not in found:
                    found[key] = zf.read(info)
    except zipfile.BadZipFile:
        msgs.append("The uploaded file is not a valid ZIP archive.")
    return found, msgs


def collect_uploaded_files(uploaded_files):
    found, msgs = {}, []
    for f in uploaded_files:
        data = f.getvalue()
        if len(data) > MAX_FILE_MB * 1024 * 1024:
            msgs.append(f"Skipped {f.name}: larger than {MAX_FILE_MB} MB.")
            continue
        if f.name.lower().endswith(".zip"):
            zf_found, zf_msgs = extract_from_zip(data)
            found.update(zf_found)
            msgs.extend(zf_msgs)
        else:
            key = match_dataset_name(f.name)
            if key:
                found[key] = data
            else:
                msgs.append(f"Ignored '{f.name}': not named like train_FD001 / test_FD001 / RUL_FD001.")
    return found, msgs


def parse_cmapss(raw: bytes, label: str):
    df = pd.read_csv(io.BytesIO(raw), sep=r"\s+", header=None)
    df = df.dropna(axis=1, how="all")
    if df.shape[1] != len(ALL_COLS):
        raise ValueError(f"{label}: expected {len(ALL_COLS)} columns but found {df.shape[1]}.")
    df.columns = ALL_COLS
    df = df.apply(pd.to_numeric, errors="coerce")
    if df[INDEX_COLS].isna().any().any():
        raise ValueError(f"{label}: engine ID or cycle column contains invalid values.")
    df["unit"] = df["unit"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    df = df.sort_values(INDEX_COLS).reset_index(drop=True)
    return df


def parse_rul(raw: bytes) -> np.ndarray:
    df = pd.read_csv(io.BytesIO(raw), sep=r"\s+", header=None).dropna(axis=1, how="all")
    if df.shape[1] != 1:
        raise ValueError(f"RUL file should have 1 column but has {df.shape[1]}.")
    vals = pd.to_numeric(df.iloc[:, 0], errors="coerce")
    if vals.isna().any() or (vals < 0).any():
        raise ValueError("RUL file contains missing or negative values.")
    return vals.to_numpy(float)


def validate_frame(df: pd.DataFrame, label: str):
    warns = []
    values = df.to_numpy(dtype=float)
    report = {
        "dataset": label,
        "rows": len(df),
        "columns": df.shape[1],
        "engines": int(df["unit"].nunique()),
        "missing values": int(df.isna().sum().sum()),
        "duplicate rows": int(df.duplicated().sum()),
        "infinite values": int(np.isinf(values[~np.isnan(values)]).sum()),
    }
    bad_cycles = 0
    for _, g in df.groupby("unit"):
        if not np.array_equal(g["cycle"].to_numpy(), np.arange(1, len(g) + 1)):
            bad_cycles += 1
    report["engines with non-contiguous cycles"] = bad_cycles
    if report["missing values"]:
        warns.append(f"{label}: {report['missing values']} missing/non-numeric values found.")
    if report["duplicate rows"]:
        warns.append(f"{label}: {report['duplicate rows']} duplicate rows found (kept, not removed).")
    if report["infinite values"]:
        warns.append(f"{label}: infinite values found.")
    if bad_cycles:
        warns.append(f"{label}: {bad_cycles} engines do not have cycles 1..N without gaps.")
    return report, warns


def load_subset(raw_files: dict, subset: str):
    train_raw = parse_cmapss(raw_files[f"train_{subset}"], f"train_{subset}")
    test_raw = parse_cmapss(raw_files[f"test_{subset}"], f"test_{subset}")
    rul = parse_rul(raw_files[f"RUL_{subset}"])
    n_test = test_raw["unit"].nunique()
    if len(rul) != n_test:
        raise ValueError(f"RUL_{subset} has {len(rul)} rows but test_{subset} has {n_test} engines.")
    r1, w1 = validate_frame(train_raw, "train")
    r2, w2 = validate_frame(test_raw, "test")
    hard_errors = []
    for r in (r1, r2):
        if r["missing values"] or r["infinite values"]:
            hard_errors.append(f"{r['dataset']}: missing or infinite values must be fixed before modelling.")
    if hard_errors:
        raise ValueError(" ".join(hard_errors))
    return {"subset": subset, "train_raw": train_raw, "test_raw": test_raw, "rul": rul,
            "reports": [r1, r2], "warnings": w1 + w2}


def add_train_rul(train_df: pd.DataFrame, clip_value, use_clip: bool) -> pd.DataFrame:
    df = train_df.sort_values(INDEX_COLS).reset_index(drop=True).copy()
    df["RUL_actual"] = df.groupby("unit")["cycle"].transform("max") - df["cycle"]
    df["RUL_clipped"] = df["RUL_actual"].clip(upper=clip_value)
    df["RUL_target"] = df["RUL_clipped"] if use_clip else df["RUL_actual"]
    return df


def add_test_rul(test_df: pd.DataFrame, rul_values: np.ndarray, clip_value, use_clip: bool) -> pd.DataFrame:
    df = test_df.sort_values(INDEX_COLS).reset_index(drop=True).copy()
    units = np.sort(df["unit"].unique())
    if len(units) != len(rul_values):
        raise ValueError("Number of test engines does not match the RUL file length.")
    final_rul = pd.Series(rul_values, index=units)
    last_cycle = df.groupby("unit")["cycle"].transform("max")
    df["RUL_actual"] = df["unit"].map(final_rul) + (last_cycle - df["cycle"])
    df["RUL_clipped"] = df["RUL_actual"].clip(upper=clip_value)
    df["RUL_target"] = df["RUL_clipped"] if use_clip else df["RUL_actual"]
    return df


def fit_scaler_state(train_df: pd.DataFrame, mode: str, n_conditions: int, seed: int) -> dict:
    settings = train_df[SETTING_COLS].to_numpy(float)
    set_mean = settings.mean(axis=0)
    set_std = settings.std(axis=0)
    set_std[set_std < 1e-12] = 1.0
    if mode == "per_condition" and n_conditions > 1:
        km = KMeans(n_clusters=n_conditions, n_init=10, random_state=seed)
        labels = km.fit_predict((settings - set_mean) / set_std)
        k = n_conditions
    else:
        km, labels, k = None, np.zeros(len(train_df), dtype=int), 1
    sensors = train_df[SENSOR_COLS].to_numpy(float)
    means, stds = np.zeros((k, len(SENSOR_COLS))), np.zeros((k, len(SENSOR_COLS)))
    for c in range(k):
        sub = sensors[labels == c]
        means[c] = sub.mean(axis=0)
        stds[c] = sub.std(axis=0)
    raw_stds = stds.copy()
    stds[stds < 1e-8] = 1.0
    return {"mode": mode if km is not None else "global", "kmeans": km, "set_mean": set_mean,
            "set_std": set_std, "means": means, "stds": stds, "raw_stds": raw_stds}


def transform_state(df: pd.DataFrame, state: dict) -> pd.DataFrame:
    out = df.sort_values(INDEX_COLS).reset_index(drop=True).copy()
    settings = (out[SETTING_COLS].to_numpy(float) - state["set_mean"]) / state["set_std"]
    if state["kmeans"] is not None:
        labels = state["kmeans"].predict(settings)
    else:
        labels = np.zeros(len(out), dtype=int)
    out[SENSOR_COLS] = (out[SENSOR_COLS].to_numpy(float) - state["means"][labels]) / state["stds"][labels]
    out[SETTING_COLS] = settings
    out["condition"] = labels
    return out


def select_sensors(state: dict, threshold: float):
    max_std = state["raw_stds"].max(axis=0)
    kept = [s for s, v in zip(SENSOR_COLS, max_std) if v > threshold]
    table = pd.DataFrame({"sensor": SENSOR_COLS, "max std within condition": max_std,
                          "kept": [s in kept for s in SENSOR_COLS],
                          "meaning": [SENSOR_NAMES[s] for s in SENSOR_COLS]})
    return kept, table


def add_rolling_features(df: pd.DataFrame, cols: list, window: int) -> pd.DataFrame:
    out = df.copy()
    grp = out.groupby("unit")[cols]
    rm = grp.rolling(window, min_periods=1).mean().reset_index(level=0, drop=True).reindex(out.index)
    rs = grp.rolling(window, min_periods=1).std().reset_index(level=0, drop=True).reindex(out.index).fillna(0.0)
    rm.columns = [f"{c}_rmean{window}" for c in cols]
    rs.columns = [f"{c}_rstd{window}" for c in cols]
    return pd.concat([out, rm, rs], axis=1)


def apply_preprocessing(df_raw: pd.DataFrame, pp: dict) -> pd.DataFrame:
    out = transform_state(df_raw, pp["state"])
    if pp["use_rolling"]:
        out = add_rolling_features(out, pp["kept_sensors"], pp["window"])
    return out


def run_preprocessing(data: dict, cfg: dict) -> dict:
    clip_value = cfg["clip_value"] if cfg["use_clip"] else None
    train_df = add_train_rul(data["train_raw"], cfg["clip_value"], cfg["use_clip"])
    test_df = add_test_rul(data["test_raw"], data["rul"], cfg["clip_value"], cfg["use_clip"])

    units = np.sort(train_df["unit"].unique())
    rng = np.random.RandomState(cfg["seed"])
    perm = rng.permutation(units)
    n_val = max(1, int(round(len(units) * cfg["val_fraction"])))
    val_units, train_units = np.sort(perm[:n_val]), np.sort(perm[n_val:])
    assert set(val_units).isdisjoint(set(train_units)), "Engine leakage between train and validation!"

    tr_raw = train_df[train_df["unit"].isin(train_units)]
    va_raw = train_df[train_df["unit"].isin(val_units)]

    state = fit_scaler_state(tr_raw, cfg["scaler_mode"], cfg["n_conditions"], cfg["seed"])
    kept, sensor_table = select_sensors(state, cfg["std_threshold"])
    if not kept:
        raise ValueError("All sensors were removed by the constant-sensor filter; lower the threshold.")
    base_cols = kept + (SETTING_COLS if cfg["include_settings"] else [])
    pp = {"state": state, "kept_sensors": kept, "include_settings": cfg["include_settings"],
          "base_cols": base_cols, "use_rolling": cfg["use_rolling"], "window": cfg["window"],
          "use_clip": cfg["use_clip"], "clip_value": cfg["clip_value"], "scaler_mode": state["mode"],
          "n_conditions": cfg["n_conditions"], "subset": data["subset"], "seed": cfg["seed"]}
    tr, va, te = (apply_preprocessing(d, pp) for d in (tr_raw, va_raw, test_df))
    feature_cols = base_cols + ([f"{c}_rmean{cfg['window']}" for c in kept] +
                                [f"{c}_rstd{cfg['window']}" for c in kept] if cfg["use_rolling"] else [])
    pp["feature_cols"] = feature_cols
    te_last = te.groupby("unit").tail(1).sort_values("unit").reset_index(drop=True)
    return {"id": time.time(), "cfg": cfg, "pp": pp, "tr": tr, "va": va, "te": te, "te_last": te_last,
            "train_units": train_units, "val_units": val_units, "sensor_table": sensor_table,
            "clip_value": clip_value}


def make_sequences(df: pd.DataFrame, cols: list, seq_len: int, target_col=None, only_last=False):
    xs, ys, us, cs = [], [], [], []
    for unit, g in df.groupby("unit", sort=True):
        g = g.sort_values("cycle")
        arr = g[cols].to_numpy(np.float32)
        padded = np.vstack([np.repeat(arr[:1], seq_len - 1, axis=0), arr]) if seq_len > 1 else arr
        wins = sliding_window_view(padded, (seq_len, arr.shape[1]))[:, 0]
        cyc = g["cycle"].to_numpy()
        tgt = g[target_col].to_numpy(np.float32) if target_col else None
        if only_last:
            wins, cyc = wins[-1:], cyc[-1:]
            tgt = tgt[-1:] if tgt is not None else None
        xs.append(np.ascontiguousarray(wins))
        us.append(np.full(len(cyc), unit))
        cs.append(cyc)
        if tgt is not None:
            ys.append(tgt)
    X = np.concatenate(xs)
    y = np.concatenate(ys) if ys else None
    return X, y, np.concatenate(us), np.concatenate(cs)


def nasa_score(y_true, y_pred) -> float:
    d = np.asarray(y_pred, float) - np.asarray(y_true, float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)))


def regression_metrics(y_true, y_pred, with_nasa=False) -> dict:
    out = {"MAE": float(mean_absolute_error(y_true, y_pred)),
           "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
           "R2": float(r2_score(y_true, y_pred))}
    if with_nasa:
        out["NASA"] = nasa_score(y_true, y_pred)
    return out


def evaluate_predictions(val_pred, test_pred, prep: dict) -> dict:
    va, tl = prep["va"], prep["te_last"]
    val = regression_metrics(va["RUL_target"], val_pred)
    test = regression_metrics(tl["RUL_target"], test_pred, with_nasa=True)
    test["MAE_vs_actual"] = float(mean_absolute_error(tl["RUL_actual"], test_pred))
    return {"val": val, "test": test}


def plot_actual_vs_pred(y_true, y_pred, title):
    fig = px.scatter(x=y_true, y=y_pred, labels={"x": "Actual RUL", "y": "Predicted RUL"}, title=title,
                     opacity=0.6)
    m = float(max(np.max(y_true), np.max(y_pred)))
    fig.add_trace(go.Scatter(x=[0, m], y=[0, m], mode="lines", name="Perfect prediction",
                             line=dict(dash="dash")))
    return fig


def plot_residuals(y_true, y_pred, title):
    resid = np.asarray(y_pred) - np.asarray(y_true)
    fig = px.scatter(x=y_pred, y=resid, labels={"x": "Predicted RUL", "y": "Residual (pred - actual)"},
                     title=title, opacity=0.6)
    fig.add_hline(y=0, line_dash="dash")
    return fig


def get_model_specs(seed: int) -> dict:
    specs = {
        "Linear Regression": (LinearRegression(), None),
        "Decision Tree": (DecisionTreeRegressor(max_depth=10, min_samples_leaf=10, random_state=seed),
                          {"max_depth": [4, 6, 8, 10, 12, 16], "min_samples_leaf": [1, 5, 10, 20, 50]}),
        "Random Forest": (RandomForestRegressor(n_estimators=100, max_depth=14, min_samples_leaf=5,
                                                max_features=0.5, n_jobs=-1, random_state=seed),
                          {"n_estimators": [100, 200], "max_depth": [8, 12, 16], "min_samples_leaf": [3, 5, 10],
                           "max_features": [0.3, 0.5, 1.0]}),
    }
    if HAS_XGB:
        specs["XGBoost"] = (XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.9,
                                         colsample_bytree=0.8, tree_method="hist", n_jobs=-1, random_state=seed),
                            {"n_estimators": [200, 400], "max_depth": [3, 5, 7], "learning_rate": [0.03, 0.05, 0.1],
                             "subsample": [0.7, 0.9, 1.0], "colsample_bytree": [0.6, 0.8, 1.0]})
    return specs


def train_ml_model(name, estimator, params, X_tr, y_tr, groups, tune, n_iter, seed):
    best_params = {}
    if tune and params:
        search = RandomizedSearchCV(estimator, params, n_iter=n_iter, cv=GroupKFold(n_splits=3),
                                    scoring="neg_mean_absolute_error", random_state=seed, n_jobs=1)
        search.fit(X_tr, y_tr, groups=groups)
        model, best_params = search.best_estimator_, search.best_params_
    else:
        model = estimator.fit(X_tr, y_tr)
    return model, best_params


def model_dir(subset: str) -> str:
    path = os.path.join(MODEL_DIR, subset)
    os.makedirs(path, exist_ok=True)
    return path


def save_preprocessing(prep: dict):
    d = model_dir(prep["pp"]["subset"])
    joblib.dump(prep["pp"], os.path.join(d, "preprocessing.joblib"))
    with open(os.path.join(d, "selected_features.json"), "w") as f:
        json.dump({"feature_cols": prep["pp"]["feature_cols"], "base_cols": prep["pp"]["base_cols"],
                   "kept_sensors": prep["pp"]["kept_sensors"]}, f, indent=2)


def save_ml_results(subset: str, results: dict):
    d = model_dir(subset)
    summary = {}
    for name, r in results.items():
        joblib.dump(r["model"], os.path.join(d, f"{name.replace(' ', '_')}.joblib"))
        summary[name] = {"val": r["val"], "test": r["test"], "best_params": r["best_params"],
                         "train_seconds": r["train_seconds"]}
    with open(os.path.join(d, "ml_results.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)


def load_saved_bundle(subset: str):
    d = os.path.join(MODEL_DIR, subset)
    pp_path = os.path.join(d, "preprocessing.joblib")
    if not os.path.exists(pp_path):
        raise FileNotFoundError(f"No saved preprocessing found in {d}.")
    pp = joblib.load(pp_path)
    ml_results = {}
    summary_path = os.path.join(d, "ml_results.json")
    summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {}
    for name in ML_MODEL_NAMES:
        p = os.path.join(d, f"{name.replace(' ', '_')}.joblib")
        if os.path.exists(p):
            s = summary.get(name, {})
            ml_results[name] = {"model": joblib.load(p), "val": s.get("val"), "test": s.get("test"),
                                "best_params": s.get("best_params", {}), "val_pred": None, "test_pred": None,
                                "train_seconds": s.get("train_seconds")}
    lstm = None
    lp, lc = os.path.join(d, "lstm_model.keras"), os.path.join(d, "lstm_config.json")
    if os.path.exists(lp) and os.path.exists(lc):
        try:
            from tensorflow import keras
            cfg = json.load(open(lc))
            lstm = {"model": keras.models.load_model(lp), "cfg": cfg, "history": cfg.get("history"),
                    "val": cfg.get("val"), "test": cfg.get("test"), "val_pred": None, "test_pred": None}
        except Exception as e:
            st.warning(f"LSTM could not be loaded: {e}")
    return pp, ml_results, lstm


def train_lstm(prep: dict, p: dict, progress_cb=None) -> dict:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    tf.random.set_seed(p["seed"])
    np.random.seed(p["seed"])
    base, L = prep["pp"]["base_cols"], p["seq_len"]
    Xtr, ytr, _, _ = make_sequences(prep["tr"], base, L, "RUL_target")
    Xva, yva, _, _ = make_sequences(prep["va"], base, L, "RUL_target")
    Xte, yte, units_te, _ = make_sequences(prep["te"], base, L, "RUL_target", only_last=True)
    assert np.array_equal(units_te, prep["te_last"]["unit"].to_numpy()), "Test engine order mismatch"
    y_scale = float(ytr.max())

    model = keras.Sequential([
        layers.Input(shape=(L, len(base))),
        layers.LSTM(p["units1"], return_sequences=True),
        layers.Dropout(p["dropout"]),
        layers.LSTM(p["units2"]),
        layers.Dropout(p["dropout"]),
        layers.Dense(16, activation="relu"),
        layers.Dense(1),
    ])
    model.compile(optimizer=keras.optimizers.Adam(p["lr"]), loss="mse", metrics=["mae"])
    callbacks = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=p["patience"],
                                               restore_best_weights=True),
                 keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3)]
    if progress_cb:
        callbacks.append(keras.callbacks.LambdaCallback(
            on_epoch_end=lambda e, logs: progress_cb(e + 1, p["epochs"], logs)))
    t0 = time.time()
    hist = model.fit(Xtr, ytr / y_scale, validation_data=(Xva, yva / y_scale), epochs=p["epochs"],
                     batch_size=p["batch_size"], callbacks=callbacks, verbose=0)
    val_pred = np.clip(model.predict(Xva, verbose=0).ravel() * y_scale, 0, None)
    test_pred = np.clip(model.predict(Xte, verbose=0).ravel() * y_scale, 0, None)
    metrics = evaluate_predictions(val_pred, test_pred, prep)
    history = {k: [float(x) for x in v] for k, v in hist.history.items()}
    cfg = {"seq_len": L, "y_scale": y_scale, "base_cols": base, "history": history,
           "val": metrics["val"], "test": metrics["test"], "params": p}
    d = model_dir(prep["pp"]["subset"])
    model.save(os.path.join(d, "lstm_model.keras"))
    with open(os.path.join(d, "lstm_config.json"), "w") as f:
        json.dump(cfg, f, indent=2, default=str)
    return {"model": model, "cfg": cfg, "history": history, "val": metrics["val"], "test": metrics["test"],
            "val_pred": val_pred, "test_pred": test_pred, "prep_id": prep["id"],
            "seconds": time.time() - t0}


def predict_rows(model_name: str, feats: pd.DataFrame, pp: dict):
    if model_name == "LSTM":
        lstm = st.session_state["lstm_results"]
        cfg = lstm["cfg"]
        X, _, u, c = make_sequences(feats, cfg["base_cols"], cfg["seq_len"])
        pred = lstm["model"].predict(X, verbose=0).ravel() * cfg["y_scale"]
        return np.clip(pred, 0, None), u, c
    model = st.session_state["ml_results"]["models"][model_name]["model"]
    pred = model.predict(feats[pp["feature_cols"]])
    return np.clip(pred, 0, None), feats["unit"].to_numpy(), feats["cycle"].to_numpy()


def init_state():
    for key, default in {"raw_files": {}, "data": None, "prep": None, "ml_results": None,
                         "lstm_results": None, "shap": None}.items():
        st.session_state.setdefault(key, default)


def reset_downstream():
    st.session_state.update({"prep": None, "ml_results": None, "lstm_results": None, "shap": None})


def require_data():
    data = st.session_state["data"]
    subset = st.session_state["subset"]
    if data is None:
        st.warning("No dataset loaded yet. Go to **2. Dataset Upload** first.")
        return None
    if data["subset"] != subset:
        st.warning(f"Loaded data is {data['subset']} but {subset} is selected in the sidebar. "
                   f"Load {subset} on the upload page (or switch the sidebar back).")
        return None
    return data


def require_prep():
    data = require_data()
    if data is None:
        return None
    if st.session_state["prep"] is None:
        st.warning("Run **4. Data Preprocessing** first.")
        return None
    return st.session_state["prep"]


def show_fig(fig):
    st.pyplot(fig)
    plt.close(fig)


def page_overview():
    st.title("Predictive Maintenance")
    data = st.session_state["data"]
    ml = st.session_state["ml_results"]
    trained = len(ml["models"]) if ml else 0
    trained += 1 if st.session_state["lstm_results"] else 0
    c1, c2, c3 = st.columns(3)
    c1.metric("Dataset", data["subset"] if data else "None")
    c2.metric("Preprocessed", "Yes" if st.session_state["prep"] else "No")
    c3.metric("Models trained", trained)


def page_upload():
    st.header("2. Dataset Upload")
    files = st.file_uploader("Dataset files", accept_multiple_files=True)
    if files:
        found, msgs = collect_uploaded_files(files)
        st.session_state["raw_files"].update(found)
        for m in msgs:
            st.warning(m)
    raw = st.session_state["raw_files"]
    status = pd.DataFrame({sub: {kind: ("found" if f"{kind}_{sub}" in raw else "missing")
                                 for kind in ("train", "test", "RUL")} for sub in SUBSET_INFO}).T
    st.subheader("Detected files")
    st.dataframe(status)

    subset = st.session_state["subset"]
    st.subheader(f"Load subset {subset}")
    needed = [f"{k}_{subset}" for k in ("train", "test", "RUL")]
    missing = [n for n in needed if n not in raw]
    if missing:
        st.error(f"Missing for {subset}: {', '.join(missing)}")
        return
    if st.button(f"Load and validate {subset}"):
        try:
            with st.spinner("Parsing and validating..."):
                st.session_state["data"] = load_subset(raw, subset)
            reset_downstream()
            st.success(f"{subset} loaded.")
        except Exception as e:
            st.error(f"Could not load {subset}: {e}")
    data = st.session_state["data"]
    if data and data["subset"] == subset:
        st.subheader("Validation report")
        st.dataframe(pd.DataFrame(data["reports"]).set_index("dataset").T.astype(str))
        for w in data["warnings"]:
            st.warning(w)
        if not data["warnings"]:
            st.success("No missing, infinite, duplicate or cycle-gap problems found.")
        st.subheader("Preview")
        st.dataframe(data["train_raw"].head())


def page_eda():
    st.header("3. Exploratory Data Analysis")
    data = require_data()
    if data is None:
        return
    train, test = data["train_raw"], data["test_raw"]
    cfg_clip = st.slider("RUL clipping threshold used in the RUL plot", 50, 250, 125)
    life = train.groupby("unit")["cycle"].max()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Train engines", train["unit"].nunique())
    c2.metric("Test engines", test["unit"].nunique())
    c3.metric("Train observations", len(train))
    c4.metric("Features (3 settings + 21 sensors)", len(SETTING_COLS) + len(SENSOR_COLS))

    tabs = st.tabs(["Lifetimes", "Sensor distributions", "Correlation", "Trends", "Settings", "Missing values", "RUL"])
    with tabs[0]:
        fig = px.histogram(life, nbins=30, labels={"value": "Lifetime (cycles)"}, title="Training engine lifetimes")
        st.plotly_chart(fig)
        cyc_test = test.groupby("unit")["cycle"].max()
        st.write("Cycles per engine (train / test):")
        st.dataframe(pd.DataFrame({"train": life.describe(), "test (observed)": cyc_test.describe()}))
    with tabs[1]:
        sensor = st.selectbox("Sensor", SENSOR_COLS, format_func=lambda s: f"{s} - {SENSOR_NAMES[s]}")
        st.plotly_chart(px.histogram(train, x=sensor, nbins=50, title=f"Distribution of {sensor}"))
        if st.checkbox("Show all 21 sensors (Matplotlib grid)"):
            fig, axes = plt.subplots(7, 3, figsize=(12, 16))
            for ax, s in zip(axes.ravel(), SENSOR_COLS):
                ax.hist(train[s], bins=40)
                ax.set_title(s, fontsize=9)
            fig.tight_layout()
            show_fig(fig)
    with tabs[2]:
        tmp = add_train_rul(train, cfg_clip, True)
        cols = [c for c in SENSOR_COLS if train[c].std() > 0] + ["RUL_clipped"]
        fig, ax = plt.subplots(figsize=(11, 8))
        sns.heatmap(tmp[cols].corr(), cmap="coolwarm", center=0, ax=ax)
        show_fig(fig)
    with tabs[3]:
        engines = st.multiselect("Engines", sorted(train["unit"].unique()), default=sorted(train["unit"].unique())[:3])
        sensor2 = st.selectbox("Sensor ", SENSOR_COLS, index=10, format_func=lambda s: f"{s} - {SENSOR_NAMES[s]}")
        sub = train[train["unit"].isin(engines)]
        st.plotly_chart(px.line(sub, x="cycle", y=sensor2, color=sub["unit"].astype(str),
                                labels={"color": "Engine"}, title=f"{sensor2} over cycles"))
    with tabs[4]:
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
        for ax, c in zip(axes, SETTING_COLS):
            sns.histplot(train[c], bins=40, ax=ax)
        fig.tight_layout()
        show_fig(fig)
        st.plotly_chart(px.scatter(train.sample(min(5000, len(train)), random_state=0), x="op_setting_1",
                                   y="op_setting_2", title="Operating setting 1 vs 2 (sample)", opacity=0.5))
    with tabs[5]:
        miss = pd.DataFrame({"train": train.isna().sum(), "test": test.isna().sum()})
        st.dataframe(miss.T)
        if miss.to_numpy().sum() == 0:
            st.success("No missing values in either file.")
        else:
            st.plotly_chart(px.bar(miss.reset_index(), x="index", y=["train", "test"], barmode="group"))
    with tabs[6]:
        tmp = add_train_rul(train, cfg_clip, True)
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=tmp["RUL_actual"], name="Actual RUL", opacity=0.6))
        fig.add_trace(go.Histogram(x=tmp["RUL_clipped"], name=f"Clipped RUL (cap {cfg_clip})", opacity=0.6))
        fig.update_layout(barmode="overlay", xaxis_title="RUL (cycles)")
        st.plotly_chart(fig)


def page_preprocessing():
    st.header("4. Data Preprocessing")
    data = require_data()
    if data is None:
        return
    subset = data["subset"]
    info = SUBSET_INFO[subset]
    c1, c2 = st.columns(2)
    with c1:
        use_clip = st.checkbox("Clip RUL", value=True)
        clip_value = st.slider("Clip threshold (cycles)", 50, 250, 125, disabled=not use_clip)
        default_mode = 1 if info["conditions"] > 1 else 0
        mode_label = st.radio("Sensor scaling", ["Global (one z-score per sensor)",
                                                 "Per operating condition (KMeans clusters of settings)"],
                              index=default_mode, key=f"mode_{subset}")
        scaler_mode = "global" if mode_label.startswith("Global") else "per_condition"
        include_settings = st.checkbox("Also use the 3 operating settings as features", value=False)
    with c2:
        std_threshold = st.number_input("Drop a sensor if its std within each condition is below", 0.0, 1.0,
                                        0.005, step=0.001, format="%.4f")
        use_rolling = st.checkbox("Add rolling mean/std features (ML models)", value=True)
        window = st.slider("Rolling window (cycles)", 3, 30, 10, disabled=not use_rolling)
        val_fraction = st.slider("Validation fraction (of training ENGINES)", 0.1, 0.4, 0.2)
        seed = st.number_input("Random seed", 0, 9999, 42)
    if st.button("Run preprocessing"):
        cfg = {"use_clip": use_clip, "clip_value": int(clip_value), "scaler_mode": scaler_mode,
               "n_conditions": info["conditions"], "include_settings": include_settings,
               "std_threshold": float(std_threshold), "use_rolling": use_rolling, "window": int(window),
               "val_fraction": float(val_fraction), "seed": int(seed)}
        try:
            with st.spinner("Preprocessing..."):
                prep = run_preprocessing(data, cfg)
                save_preprocessing(prep)
            st.session_state["prep"] = prep
            st.session_state["ml_results"] = None
            st.session_state["lstm_results"] = None
            st.session_state["shap"] = None
            st.success("Preprocessing finished and configuration saved.")
        except Exception as e:
            st.error(f"Preprocessing failed: {e}")
    prep = st.session_state["prep"]
    if prep is None or prep["pp"]["subset"] != subset:
        return
    st.subheader("Result")
    c1, c2, c3 = st.columns(3)
    c1.metric("Train engines / rows", f"{len(prep['train_units'])} / {len(prep['tr'])}")
    c2.metric("Validation engines / rows", f"{len(prep['val_units'])} / {len(prep['va'])}")
    c3.metric("Features for ML models", len(prep["pp"]["feature_cols"]))
    st.write("**Sensor selection** (computed on training engines only):")
    st.dataframe(prep["sensor_table"])
    st.write("**Preprocessed training sample**")
    st.dataframe(prep["tr"][["unit", "cycle", "RUL_actual", "RUL_clipped", "RUL_target", "condition"]
                            + prep["pp"]["base_cols"][:4]].head(10))
    st.write("**Test engines (last observed cycle)**")
    st.dataframe(prep["te_last"][["unit", "cycle", "RUL_actual", "RUL_target"]].head(10))


def page_training():
    st.header("5. Model Training (classical ML)")
    prep = require_prep()
    if prep is None:
        return
    available = ML_MODEL_NAMES if HAS_XGB else [m for m in ML_MODEL_NAMES if m != "XGBoost"]
    if not HAS_XGB:
        st.warning("xgboost is not installed; XGBoost is disabled (`pip install xgboost`).")
    chosen = st.multiselect("Models to train", available, default=available)
    tune = st.checkbox("Hyper-parameter tuning", value=False)
    n_iter = st.slider("Random search iterations", 3, 20, 6, disabled=not tune)
    if st.button("Train selected models"):
        specs = get_model_specs(prep["cfg"]["seed"])
        feats = prep["pp"]["feature_cols"]
        X_tr, y_tr, groups = prep["tr"][feats], prep["tr"]["RUL_target"], prep["tr"]["unit"]
        results = {}
        bar = st.progress(0.0)
        for i, name in enumerate(chosen):
            try:
                with st.spinner(f"Training {name}..."):
                    t0 = time.time()
                    est, params = specs[name]
                    model, best = train_ml_model(name, est, params, X_tr, y_tr, groups, tune, n_iter,
                                                 prep["cfg"]["seed"])
                    val_pred = np.clip(model.predict(prep["va"][feats]), 0, None)
                    test_pred = np.clip(model.predict(prep["te_last"][feats]), 0, None)
                    m = evaluate_predictions(val_pred, test_pred, prep)
                    results[name] = {"model": model, "best_params": best, "val": m["val"], "test": m["test"],
                                     "val_pred": val_pred, "test_pred": test_pred,
                                     "train_seconds": round(time.time() - t0, 1)}
            except Exception as e:
                st.error(f"{name} failed: {e}")
            bar.progress((i + 1) / len(chosen))
        if results:
            st.session_state["ml_results"] = {"prep_id": prep["id"], "models": results}
            st.session_state["shap"] = None
            save_ml_results(prep["pp"]["subset"], results)
            st.success(f"Trained {len(results)} models and saved them to `{model_dir(prep['pp']['subset'])}`.")
    ml = st.session_state["ml_results"]
    if ml:
        st.write("Training summary:")
        st.dataframe(pd.DataFrame({n: {"seconds": r["train_seconds"], "best params": str(r["best_params"] or "defaults")}
                                   for n, r in ml["models"].items()}).T)
    st.divider()
    if st.button("Load previously saved models from disk"):
        try:
            pp, ml_res, lstm = load_saved_bundle(prep["pp"]["subset"])
            if pp["feature_cols"] != prep["pp"]["feature_cols"]:
                st.warning("Saved models used different features than the current preprocessing; "
                           "run preprocessing with the same settings, or retrain.")
            else:
                st.session_state["ml_results"] = {"prep_id": prep["id"], "models": ml_res}
                if lstm:
                    lstm["prep_id"] = prep["id"]
                    st.session_state["lstm_results"] = lstm
                st.success(f"Loaded {len(ml_res)} ML model(s)" + (" and the LSTM." if lstm else "."))
        except Exception as e:
            st.error(f"Could not load: {e}")


def comparison_table():
    rows = []
    ml = st.session_state["ml_results"]
    entries = dict(ml["models"]) if ml else {}
    if st.session_state["lstm_results"]:
        entries["LSTM"] = st.session_state["lstm_results"]
    for name, r in entries.items():
        if not r.get("test"):
            continue
        rows.append({"Model": name, "Val MAE": r["val"]["MAE"], "Val RMSE": r["val"]["RMSE"], "Val R2": r["val"]["R2"],
                     "Test MAE": r["test"]["MAE"], "Test RMSE": r["test"]["RMSE"], "Test R2": r["test"]["R2"],
                     "Test NASA score": r["test"]["NASA"], "Test MAE vs actual RUL": r["test"]["MAE_vs_actual"]})
    return pd.DataFrame(rows), entries


def page_comparison():
    st.header("6. Model Comparison")
    prep = require_prep()
    if prep is None:
        return
    if not st.session_state["ml_results"] and not st.session_state["lstm_results"]:
        st.warning("Train models first.")
        return
    table, entries = comparison_table()
    if table.empty:
        st.warning("No metrics available yet.")
        return
    st.dataframe(table.set_index("Model").round(3))
    best = table.loc[table["Test RMSE"].idxmin(), "Model"]
    st.write(f"Lowest test RMSE: **{best}**")
    cols = st.columns(2)
    for i, metric in enumerate(["Test MAE", "Test RMSE", "Test R2", "Test NASA score"]):
        with cols[i % 2]:
            st.plotly_chart(px.bar(table, x="Model", y=metric, title=metric, color="Model"))
    st.subheader("Actual vs predicted and residuals")
    name = st.selectbox("Model", [n for n, r in entries.items() if r.get("test_pred") is not None])
    if name:
        r, tl, va = entries[name], prep["te_last"], prep["va"]
        where = st.radio("Data", ["Test (last cycle per engine)", "Validation (all cycles)"], horizontal=True)
        y, p = (tl["RUL_target"], r["test_pred"]) if where.startswith("Test") else (va["RUL_target"], r["val_pred"])
        c1, c2 = st.columns(2)
        c1.plotly_chart(plot_actual_vs_pred(y, p, f"{name}: actual vs predicted"))
        c2.plotly_chart(plot_residuals(y, p, f"{name}: residuals"))
    else:
        st.info("Plots need models trained in this session (models loaded from disk carry metrics only).")


def page_lstm():
    st.header("7. LSTM Results")
    prep = require_prep()
    if prep is None:
        return
    try:
        import tensorflow
    except Exception:
        st.error("TensorFlow is not installed. Run `pip install tensorflow` and restart the app.")
        return
    c1, c2, c3 = st.columns(3)
    seq_len = c1.slider("Sequence length", 10, 60, 30)
    epochs = c1.slider("Max epochs", 5, 100, 30)
    batch_size = c2.selectbox("Batch size", [64, 128, 256], index=1)
    units1 = c2.selectbox("LSTM units (layer 1)", [32, 64, 128], index=1)
    units2 = c3.selectbox("LSTM units (layer 2)", [16, 32, 64], index=1)
    dropout = c3.slider("Dropout", 0.0, 0.5, 0.2)
    patience = c1.slider("Early-stopping patience", 2, 15, 5)
    lr = c2.selectbox("Learning rate", [0.0005, 0.001, 0.003], index=1)
    if st.button("Train LSTM"):
        params = {"seq_len": seq_len, "epochs": epochs, "batch_size": batch_size, "units1": units1,
                  "units2": units2, "dropout": dropout, "patience": patience, "lr": lr, "seed": prep["cfg"]["seed"]}
        bar, txt = st.progress(0.0), st.empty()

        def cb(ep, total, logs):
            bar.progress(ep / total)
            txt.write(f"Epoch {ep}/{total}: loss={logs['loss']:.5f}, val_loss={logs['val_loss']:.5f}")

        try:
            with st.spinner("Training LSTM (this can take a few minutes on a CPU)..."):
                st.session_state["lstm_results"] = train_lstm(prep, params, cb)
            st.success("LSTM trained and saved.")
        except Exception as e:
            st.error(f"LSTM training failed: {e}")
    r = st.session_state["lstm_results"]
    if not r:
        return
    if r.get("history"):
        h = r["history"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(y=h["loss"], name="Training loss"))
        fig.add_trace(go.Scatter(y=h["val_loss"], name="Validation loss"))
        fig.update_layout(title="Training vs validation loss (scaled MSE)", xaxis_title="Epoch")
        st.plotly_chart(fig)
        st.caption(f"Stopped after {len(h['loss'])} epochs.")
    if r.get("test"):
        st.dataframe(pd.DataFrame({"Validation": r["val"], "Test": r["test"]}).round(3))
    if r.get("test_pred") is not None:
        y = prep["te_last"]["RUL_target"]
        c1, c2 = st.columns(2)
        c1.plotly_chart(plot_actual_vs_pred(y, r["test_pred"], "LSTM: actual vs predicted (test)"))
        c2.plotly_chart(plot_residuals(y, r["test_pred"], "LSTM: residuals (test)"))


def page_xai():
    st.header("8. Explainable AI (SHAP)")
    prep = require_prep()
    if prep is None:
        return
    ml = st.session_state["ml_results"]
    tree_models = [n for n in (ml["models"] if ml else {}) if n in ("Decision Tree", "Random Forest", "XGBoost")]
    if not tree_models:
        st.warning("Train at least one tree-based model first.")
        return
    try:
        import shap
    except ImportError:
        st.error("SHAP is not installed. Run `pip install shap`.")
        return
    name = st.selectbox("Model", tree_models)
    n = st.slider("Validation rows to explain (more = slower)", 100, 1000, 300, step=100)
    if st.button("Compute SHAP values"):
        try:
            with st.spinner("Computing SHAP values..."):
                feats = prep["pp"]["feature_cols"]
                sample = prep["va"][feats].sample(min(n, len(prep["va"])), random_state=prep["cfg"]["seed"])
                sv = shap.TreeExplainer(ml["models"][name]["model"]).shap_values(sample)
                if isinstance(sv, list):
                    sv = sv[0]
                st.session_state["shap"] = {"name": name, "values": np.asarray(sv), "sample": sample,
                                            "prep_id": prep["id"]}
        except Exception as e:
            st.error(f"SHAP failed for {name}: {e}. Try fewer rows or another model.")
    s = st.session_state["shap"]
    if not s:
        return
    imp = pd.DataFrame({"feature": s["sample"].columns, "mean |SHAP|": np.abs(s["values"]).mean(axis=0)})
    imp = imp.sort_values("mean |SHAP|", ascending=False)
    st.subheader(f"Global feature importance ({s['name']})")
    st.plotly_chart(px.bar(imp.head(15).iloc[::-1], x="mean |SHAP|", y="feature", orientation="h"))
    imp["sensor"] = imp["feature"].str.replace(r"_(rmean|rstd)\d+$", "", regex=True)
    by_sensor = imp.groupby("sensor", as_index=False)["mean |SHAP|"].sum().sort_values("mean |SHAP|", ascending=False)
    by_sensor["meaning"] = by_sensor["sensor"].map(SENSOR_NAMES).fillna("operating setting / condition")
    st.subheader("Most influential sensors (rolling features summed back to their sensor)")
    st.dataframe(by_sensor.head(12))
    st.subheader("SHAP summary plot")
    try:
        plt.figure()
        shap.summary_plot(s["values"], s["sample"], show=False, max_display=15)
        show_fig(plt.gcf())
    except Exception as e:
        st.warning(f"Summary plot could not be drawn: {e}")


def page_predict():
    st.header("9. Predict RUL for an Engine")
    prep = require_prep()
    if prep is None:
        return
    data = st.session_state["data"]
    pp = prep["pp"]
    options = list((st.session_state["ml_results"] or {"models": {}})["models"].keys())
    if st.session_state["lstm_results"]:
        options.append("LSTM")
    if not options:
        st.warning("Train (or load) at least one model first.")
        return
    model_name = st.selectbox("Model", options)
    unit = st.selectbox("Test engine", sorted(data["test_raw"]["unit"].unique()))
    eng_raw = data["test_raw"][data["test_raw"]["unit"] == unit]
    st.write(f"Engine {unit}: **{len(eng_raw)}** observed cycles (last observed cycle: {int(eng_raw['cycle'].max())}).")
    sensor = st.selectbox("Sensor to display", SENSOR_COLS, index=10, format_func=lambda s: f"{s} - {SENSOR_NAMES[s]}")
    st.plotly_chart(px.line(eng_raw, x="cycle", y=sensor, title=f"{sensor} history for engine {unit}"))
    with st.expander("Latest raw sensor readings"):
        st.dataframe(eng_raw.tail(1).T.rename(columns={eng_raw.index[-1]: "last cycle"}))
    if st.button("Predict RUL"):
        try:
            with st.spinner("Predicting..."):
                feats = apply_preprocessing(eng_raw, pp)
                pred, _, cyc = predict_rows(model_name, feats, pp)
            est = float(pred[-1])
            truth_row = prep["te_last"][prep["te_last"]["unit"] == unit].iloc[0]
            st.metric("Estimated RUL", f"{est:.1f} cycles")
            if est < 30:
                st.error("Low remaining life: maintenance should be scheduled soon (illustrative threshold).")
            elif est < 75:
                st.warning("Moderate remaining life: plan maintenance (illustrative threshold).")
            else:
                st.success("Comfortable remaining life (illustrative threshold).")
            st.caption("This is a model *estimate*, not a guaranteed failure time. "
                       + (f"The model was trained with RUL capped at {pp['clip_value']} cycles, so it cannot "
                          f"predict higher values." if pp["use_clip"] else ""))
            st.write(f"Dataset ground truth (for comparison only, from RUL file): "
                     f"actual {truth_row['RUL_actual']:.0f}, target used for evaluation {truth_row['RUL_target']:.0f}. "
                     f"Error: {est - truth_row['RUL_target']:+.1f} cycles.")
            truth_curve = eng_raw["cycle"].map(
                prep["te"][prep["te"]["unit"] == unit].set_index("cycle")["RUL_target"])
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=cyc, y=pred, name="Predicted RUL"))
            fig.add_trace(go.Scatter(x=eng_raw["cycle"], y=truth_curve, name="True RUL (derived from RUL file)"))
            fig.update_layout(title="RUL estimate over the observed cycles", xaxis_title="Cycle",
                              yaxis_title="RUL")
            st.plotly_chart(fig)
        except Exception as e:
            st.error(f"Prediction failed: {e}")


def page_about():
    st.header("About")
    st.write("Remaining Useful Life estimation for turbofan engines (NASA C-MAPSS).")


PAGES = {
    "1. Project Overview": page_overview,
    "2. Dataset Upload": page_upload,
    "3. Exploratory Data Analysis": page_eda,
    "4. Data Preprocessing": page_preprocessing,
    "5. Model Training": page_training,
    "6. Model Comparison": page_comparison,
    "7. LSTM Results": page_lstm,
    "8. Explainable AI": page_xai,
    "9. Predict RUL for an Engine": page_predict,
    "10. About the Project": page_about,
}


def main():
    st.set_page_config(page_title="Predictive Maintenance", layout="wide")
    st.markdown("<style>#MainMenu {visibility: hidden;} footer {visibility: hidden;}</style>",
                unsafe_allow_html=True)
    init_state()
    st.sidebar.title("Predictive Maintenance")
    choice = st.sidebar.radio("Navigate", list(PAGES))
    st.sidebar.selectbox("Dataset subset", list(SUBSET_INFO), key="subset")
    data = st.session_state["data"]
    st.sidebar.caption(f"Loaded: {data['subset'] if data else 'nothing'}")
    PAGES[choice]()


if __name__ == "__main__":
    main()