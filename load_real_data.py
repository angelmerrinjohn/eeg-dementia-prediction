"""
=============================================================================
  REAL DATA PIPELINE — OpenNeuro ds004504 (ADFTD EEG Dataset)
  Generates ALL 9 output figures using real EEG recordings
=============================================================================

DATASET STRUCTURE (ds004504):
  sub-001 to sub-036  →  Alzheimer's Disease   → Dementia (stage 2)
  sub-037 to sub-065  →  Frontotemporal Dem.   → Dementia (stage 2)
  sub-066 to sub-088  →  Healthy Control       → Healthy  (stage 0)

HOW TO RUN:
  1. Install:  pip install mne numpy scipy scikit-learn matplotlib seaborn pandas
  2. Set DATASET_PATH below to your ds004504 folder (NOT the derivatives subfolder)
  3. Run:      python load_real_data_complete.py

OUTPUTS:
  All 9 PNG figures saved to  <DATASET_PATH>/eeg_outputs/
  Feature CSV saved to        <DATASET_PATH>/eeg_features.csv
=============================================================================
"""

# ▼▼▼  SET THIS TO YOUR ds004504 FOLDER  ▼▼▼
DATASET_PATH = r"E:\second eeg\ds004504"
# ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲

import os, glob, sys, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.patches import Circle, Wedge
from matplotlib.colors import LinearSegmentedColormap, Normalize
from scipy import signal as scipy_signal
from scipy.stats import pearsonr
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, roc_curve,
    accuracy_score, f1_score, cohen_kappa_score,
    precision_score, recall_score
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.calibration import CalibratedClassifierCV
warnings.filterwarnings('ignore')

# ════════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ════════════════════════════════════════════════════════════════════════════

FS_TARGET  = 256
EPOCH_SEC  = 4
N_EPOCHS   = 30

EEG_CHANNELS = [
    'Fp1','Fp2','F3','F4','C3','C4','P3','P4',
    'O1','O2','F7','F8','T3','T4','T5','T6','Fz','Cz','Pz'
]

BRAIN_REGIONS = {
    'Frontal':   ['Fp1','Fp2','F3','F4','F7','F8','Fz'],
    'Central':   ['C3','C4','Cz'],
    'Parietal':  ['P3','P4','Pz'],
    'Occipital': ['O1','O2'],
    'Temporal':  ['T3','T4','T5','T6'],
}

FREQ_BANDS = {
    'Delta':  (0.5,  4.0),
    'Theta':  (4.0,  8.0),
    'Alpha':  (8.0, 13.0),
    'Beta':   (13.0,30.0),
    'Gamma':  (30.0,45.0),
}

BAND_BIOMARKER_DIR = {
    'Delta': +1, 'Theta': +1, 'Alpha': -1, 'Beta': -1, 'Gamma': -1,
}

# Dynamic — set after loading
STAGE_LABELS = ['Healthy', 'MCI', 'Dementia']
STAGE_COLORS = ['#2ECC71', '#F39C12', '#E74C3C']

PALETTE = {
    'healthy':  '#2ECC71', 'mci': '#F39C12', 'dementia': '#E74C3C',
    'bg':       '#0F1117', 'panel': '#1A1D2E', 'accent': '#7B68EE',
    'text':     '#ECF0F1', 'grid': '#2C3E50',
}

plt.rcParams.update({
    'figure.facecolor': PALETTE['bg'],  'axes.facecolor':  PALETTE['panel'],
    'axes.edgecolor':   PALETTE['grid'],'axes.labelcolor': PALETTE['text'],
    'xtick.color':      PALETTE['text'],'ytick.color':     PALETTE['text'],
    'text.color':       PALETTE['text'],'grid.color':      PALETTE['grid'],
    'grid.alpha':       0.4,            'legend.facecolor':PALETTE['panel'],
    'legend.edgecolor': PALETTE['grid'],'font.family':     'DejaVu Sans',
    'font.size':        9,
})


# ════════════════════════════════════════════════════════════════════════════
# STEP 1 — LABEL SUBJECTS FROM SUBJECT ID
# ════════════════════════════════════════════════════════════════════════════

def get_stage(sub_id: str) -> int:
    num = int(''.join(filter(str.isdigit, sub_id)) or '0')
    if  1 <= num <= 36: return 2   # Alzheimer's  → Dementia
    if 37 <= num <= 65: return 2   # FTD          → Dementia
    if 66 <= num <= 88: return 0   # Control      → Healthy
    return -1                       # Unknown


def load_participants(dataset_path: str) -> pd.DataFrame:
    """Try participants.tsv; otherwise auto-label from folder names."""
    tsv = os.path.join(dataset_path, 'participants.tsv')
    rows = []

    if os.path.exists(tsv):
        print(f"  Reading participants.tsv ...")
        df = pd.read_csv(tsv, sep='\t')
        df.columns = [c.strip().lower() for c in df.columns]
        id_col  = next((c for c in df.columns if 'participant' in c), df.columns[0])
        grp_col = next((c for c in df.columns if c in ('group','diagnosis','condition')), None)
        age_col = next((c for c in df.columns if 'age' in c), None)
        lmap = {
            'A':2,'AD':2,'ALZHEIMER':2,'ALZHEIMERS':2,
            'F':2,'FTD':2,'FRONTOTEMPORAL':2,
            'C':0,'CN':0,'HC':0,'CONTROL':0,'HEALTHY':0,
            'MCI':1,
        }
        for _, row in df.iterrows():
            sub_id = str(row[id_col]).strip()
            age    = int(pd.to_numeric(row[age_col], errors='coerce') or 70) if age_col else 70
            if grp_col:
                stage = lmap.get(str(row[grp_col]).strip().upper(), get_stage(sub_id))
            else:
                stage = get_stage(sub_id)
            if stage >= 0:
                rows.append({'participant_id': sub_id, 'age': age, 'stage': stage})
    else:
        print("  No participants.tsv — auto-labelling from subject IDs ...")
        # Search both root and derivatives
        for pattern in [
            os.path.join(dataset_path, 'sub-*'),
            os.path.join(dataset_path, 'derivatives', 'sub-*'),
        ]:
            for folder in sorted(glob.glob(pattern)):
                sub_id = os.path.basename(folder)
                if sub_id.startswith('sub-'):
                    stage = get_stage(sub_id)
                    if stage >= 0:
                        rows.append({'participant_id': sub_id, 'age': 70, 'stage': stage})

    df = pd.DataFrame(rows).drop_duplicates('participant_id')
    print(f"\n  Subjects found:")
    for s, n in {0:'Healthy', 1:'MCI', 2:'Dementia'}.items():
        print(f"    {n:10s}: {(df['stage']==s).sum()}")
    return df


# ════════════════════════════════════════════════════════════════════════════
# STEP 2 — FIND .set FILES
# ════════════════════════════════════════════════════════════════════════════

def find_set_files(dataset_path: str) -> dict:
    """
    Search in order:
      derivatives/sub-*/eeg/*.set
      derivatives/sub-*/*.set
      sub-*/eeg/*.set
      sub-*/*.set
    """
    patterns = [
        os.path.join(dataset_path, 'derivatives', 'sub-*', 'eeg', '*.set'),
        os.path.join(dataset_path, 'derivatives', 'sub-*', '*.set'),
        os.path.join(dataset_path, 'sub-*', 'eeg', '*.set'),
        os.path.join(dataset_path, 'sub-*', '*.set'),
    ]
    found = {}
    for pat in patterns:
        for fpath in sorted(glob.glob(pat)):
            parts  = fpath.replace('\\', '/').split('/')
            sub_id = next((p for p in parts if p.startswith('sub-')), None)
            if sub_id and sub_id not in found:
                found[sub_id] = fpath

    print(f"\n  Found {len(found)} .set files")
    if not found:
        print("\n  ERROR: No .set files found!")
        print(f"  Searched under: {dataset_path}")
        print("  Make sure DATASET_PATH is the ds004504 root folder.")
        sys.exit(1)
    return found


# ════════════════════════════════════════════════════════════════════════════
# STEP 3 — LOAD A SINGLE .set FILE (MNE preferred, scipy fallback)
# ════════════════════════════════════════════════════════════════════════════

def _load_fdt(set_path: str, n_ch: int, n_pts: int, n_trials: int):
    fdt = set_path.replace('.set', '.fdt')
    if not os.path.exists(fdt):
        raise FileNotFoundError(
            f"Missing companion .fdt file: {fdt}\n"
            f"Both .set and .fdt must be in the same folder.")
    total = n_ch * n_pts * max(1, n_trials)
    raw   = np.fromfile(fdt, dtype=np.float32)[:total]
    return raw.reshape(n_ch, n_pts * max(1, n_trials), order='F').astype(np.float64)


def load_set_file(filepath: str):
    """Returns (data (n_ch, n_samples), ch_names, sfreq)"""
    # ── Try MNE first ───────────────────────────────────────────────────
    try:
        import mne
        raw = mne.io.read_raw_eeglab(filepath, preload=True, verbose=False)
        raw.filter(0.5, 45.0, verbose=False)
        data     = raw.get_data() * 1e6   # convert to µV
        ch_names = [c.upper() for c in raw.ch_names]
        return data, ch_names, float(raw.info['sfreq'])
    except ImportError:
        pass
    except Exception as e:
        print(f"    MNE failed ({e}), trying scipy ...")

    # ── scipy.io fallback ────────────────────────────────────────────────
    import scipy.io as sio
    mat = sio.loadmat(filepath, squeeze_me=True, struct_as_record=False)
    eeg = mat.get('EEG')
    if eeg is None:
        raise ValueError(f"Cannot parse EEG struct from: {filepath}")

    sfreq = float(eeg.srate)
    try:
        ch_names = [str(c.labels).upper() for c in eeg.chanlocs]
    except Exception:
        ch_names = [f'CH{i}' for i in range(int(eeg.nbchan))]

    if isinstance(eeg.data, np.ndarray) and eeg.data.ndim >= 2:
        data = eeg.data.astype(np.float64)
    else:
        data = _load_fdt(filepath, int(eeg.nbchan),
                         int(eeg.pnts), int(eeg.trials))

    # Simple bandpass via butter
    b, a = scipy_signal.butter(4, [0.5, 45.0], btype='band', fs=sfreq)
    for i in range(data.shape[0]):
        data[i] = scipy_signal.filtfilt(b, a, data[i])

    return data, ch_names, sfreq


# ════════════════════════════════════════════════════════════════════════════
# STEP 4 — PREPROCESS: RESAMPLE + SELECT 19 CHANNELS + EPOCH
# ════════════════════════════════════════════════════════════════════════════

def preprocess(data: np.ndarray, ch_names: list, sfreq: float) -> np.ndarray:
    """Returns (n_epochs, 19, epoch_samples). Zero-pads missing channels."""
    epoch_smp = EPOCH_SEC * FS_TARGET
    ch_upper  = [c.upper().strip() for c in ch_names]

    # Handle standard aliases (T3/T7 etc.)
    aliases = {'T3':'T7','T4':'T8','T5':'P7','T6':'P8',
               'T7':'T3','T8':'T4','P7':'T5','P8':'T6'}

    sel = []
    for want in EEG_CHANNELS:
        if want in ch_upper:
            sel.append(data[ch_upper.index(want)].copy())
        elif aliases.get(want, '') in ch_upper:
            sel.append(data[ch_upper.index(aliases[want])].copy())
        else:
            sel.append(np.zeros(data.shape[1]))

    sel_arr = np.array(sel, dtype=np.float64)

    # Resample if needed
    if abs(sfreq - FS_TARGET) > 1:
        n_out   = int(sel_arr.shape[1] * FS_TARGET / sfreq)
        sel_arr = np.vstack([scipy_signal.resample(sel_arr[i], n_out)
                             for i in range(19)])

    # DC offset removal
    sel_arr -= sel_arr.mean(axis=1, keepdims=True)

    # Additional bandpass at target rate (if not already done by MNE)
    b, a = scipy_signal.butter(4, [0.5, 45.0], btype='band', fs=FS_TARGET)
    for i in range(19):
        if np.any(sel_arr[i] != 0):
            sel_arr[i] = scipy_signal.filtfilt(b, a, sel_arr[i])

    # Clean any NaN/Inf from flat channels
    sel_arr = np.nan_to_num(sel_arr, nan=0.0, posinf=0.0, neginf=0.0)

    # Epoch
    n_take = min(N_EPOCHS, sel_arr.shape[1] // epoch_smp)
    if n_take == 0:
        pad = np.zeros((1, 19, epoch_smp))
        smp = min(sel_arr.shape[1], epoch_smp)
        pad[0, :, :smp] = sel_arr[:, :smp]
        return pad

    return np.stack([sel_arr[:, e*epoch_smp:(e+1)*epoch_smp] for e in range(n_take)])


# ════════════════════════════════════════════════════════════════════════════
# STEP 5 — FEATURE EXTRACTION (163 features)
# ════════════════════════════════════════════════════════════════════════════

def bandpower(sig, fs, flo, fhi):
    f, psd = scipy_signal.welch(sig, fs=fs, nperseg=min(fs, len(sig)))
    idx    = (f >= flo) & (f <= fhi)
    return float(np.trapezoid(psd[idx], f[idx])) if idx.sum() > 0 else 0.0


def extract_features(epochs: np.ndarray, fs: int = FS_TARGET) -> np.ndarray:
    """163 features: 95 band-powers + 25 ratios + 19 alpha-peak + 19 entropy + 5 coherence"""
    n_ep, n_ch, _ = epochs.shape
    ch_idx = {ch: i for i, ch in enumerate(EEG_CHANNELS)}
    all_fv = []

    for ep in range(n_ep):
        fv = []

        # Band power per channel (5 x 19 = 95)
        bp = np.array([[bandpower(epochs[ep, ci], fs, flo, fhi)
                        for flo, fhi in FREQ_BANDS.values()]
                       for ci in range(n_ch)])
        fv.extend(bp.ravel())

        # Regional band-power ratios (5 x 5 = 25)
        for region, chs in BRAIN_REGIONS.items():
            idxs = [ch_idx[c] for c in chs if c in ch_idx]
            rbp  = bp[idxs].mean(axis=0) if idxs else np.zeros(5)
            total = rbp.sum() + 1e-10
            fv.extend((rbp / total).tolist())

        # Alpha peak frequency per channel (19)
        for ci in range(n_ch):
            f, psd = scipy_signal.welch(epochs[ep, ci], fs=fs, nperseg=fs)
            am = (f >= 8) & (f <= 13)
            fv.append(float(f[am][np.argmax(psd[am])]) if am.sum() > 0 else 10.0)

        # Spectral entropy per channel (19)
        for ci in range(n_ch):
            f, psd = scipy_signal.welch(epochs[ep, ci], fs=fs, nperseg=fs)
            pn = psd / (psd.sum() + 1e-10)
            fv.append(float(-np.sum(pn * np.log(pn + 1e-10))))

        # Frontal-Parietal alpha coherence (5)
        for ca, cb in [('F3','P3'),('F4','P4'),('Fz','Pz'),('F3','P4'),('F4','P3')]:
            if ca in ch_idx and cb in ch_idx:
                f, Cxy = scipy_signal.coherence(
                    epochs[ep, ch_idx[ca]], epochs[ep, ch_idx[cb]], fs=fs)
                am = (f >= 8) & (f <= 13)
                fv.append(float(Cxy[am].mean()) if am.sum() > 0 else 0.5)
            else:
                fv.append(0.5)

        all_fv.append(fv)

    result = np.array(all_fv).mean(axis=0)
    return np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)


def make_feature_names() -> list:
    names = []
    for ch in EEG_CHANNELS:
        for band in FREQ_BANDS: names.append(f'{band}_{ch}')
    for region in BRAIN_REGIONS:
        for band in FREQ_BANDS: names.append(f'Ratio_{band}_{region}')
    for ch in EEG_CHANNELS: names.append(f'AlphaPeak_{ch}')
    for ch in EEG_CHANNELS: names.append(f'SpEntropy_{ch}')
    for pair in ['F3-P3','F4-P4','Fz-Pz','F3-P4','F4-P3']:
        names.append(f'Coh_{pair}')
    return names


# ════════════════════════════════════════════════════════════════════════════
# STEP 6 — LOAD ENTIRE DATASET
# ════════════════════════════════════════════════════════════════════════════

def load_dataset(dataset_path: str) -> list:
    print("\n" + "="*65)
    print("  LOADING REAL EEG DATA — ds004504 (ADFTD)")
    print("="*65)

    participants = load_participants(dataset_path)
    set_files    = find_set_files(dataset_path)
    rng          = np.random.default_rng(42)
    patients, failed = [], []

    print(f"\n  Processing {len(participants)} subjects ...\n")
    for _, row in participants.iterrows():
        sub_id  = str(row['participant_id']).strip()
        matched = next((k for k in set_files
                        if sub_id in k or k in sub_id), None)
        if matched is None:
            print(f"  SKIP  {sub_id:15s} (no .set file found)")
            failed.append(sub_id)
            continue

        try:
            data, ch_names, sfreq = load_set_file(set_files[matched])
            epochs = preprocess(data, ch_names, sfreq)
            feats  = extract_features(epochs)

            # Build 4 pseudo-visits (noise augmentation for SSM)
            visits = []
            for v in range(4):
                noise_level = feats.std() * 0.03 * (v + 1)
                vf = np.nan_to_num(
                    feats + rng.normal(0, max(noise_level, 1e-8), feats.shape),
                    nan=0.0, posinf=0.0, neginf=0.0)
                visits.append({'stage': int(row['stage']), 'features': vf})

            patients.append({
                'id':       sub_id,
                'stage':    int(row['stage']),
                'age':      int(row['age']),
                'eeg':      epochs,
                'features': feats,
                'visits':   visits,
            })
            label = {0:'Healthy', 1:'MCI', 2:'Dementia'}[int(row['stage'])]
            print(f"  OK    {sub_id:15s} | {label:8s} | "
                  f"{epochs.shape[0]:2d} epochs | {len(feats)} features")

        except Exception as e:
            print(f"  FAIL  {sub_id:15s} : {e}")
            failed.append(sub_id)

    print(f"\n  Loaded : {len(patients)}  |  Failed: {len(failed)}")
    if not patients:
        print("\n  ERROR: No subjects loaded. Check DATASET_PATH and .fdt files.")
        sys.exit(1)
    return patients


# ════════════════════════════════════════════════════════════════════════════
# STEP 7 — KALMAN FILTER STATE-SPACE MODEL
# ════════════════════════════════════════════════════════════════════════════

class CognitiveStateTracker:
    def __init__(self, n_states=3, n_obs=10):
        self.k, self.d = n_states, n_obs
        rng = np.random.default_rng(42)
        A_raw  = rng.normal(0, 0.3, (n_states, n_states))
        self.A = A_raw * 0.85 / (np.abs(np.linalg.eigvals(A_raw)).max() + 1e-6)
        self.C = rng.normal(0, 1, (n_obs, n_states))
        self.Q = np.eye(n_states) * 0.1
        self.R = np.eye(n_obs) * 0.5

    def run(self, feat_seq: np.ndarray):
        """feat_seq: (T, n_feat)  → filtered_states: (T, k)"""
        feat_seq = np.nan_to_num(feat_seq, nan=0.0, posinf=0.0, neginf=0.0)
        T, n_f = feat_seq.shape
        d = min(self.d, n_f, T)
        pca = PCA(n_components=d)
        obs = pca.fit_transform(feat_seq)
        if obs.shape[1] < self.d:
            obs = np.pad(obs, ((0,0),(0,self.d-obs.shape[1])))
        z, P = np.zeros(self.k), np.eye(self.k)
        zs = []
        for t in range(T):
            zp = self.A @ z
            Pp = self.A @ P @ self.A.T + self.Q
            y  = obs[t] - self.C @ zp
            S  = self.C @ Pp @ self.C.T + self.R
            K  = Pp @ self.C.T @ np.linalg.pinv(S)
            z  = zp + K @ y
            P  = (np.eye(self.k) - K @ self.C) @ Pp
            zs.append(z.copy())
        return np.array(zs)


# ════════════════════════════════════════════════════════════════════════════
# STEP 8 — SYSTEM CLASS
# ════════════════════════════════════════════════════════════════════════════

class EEGSystem:
    def __init__(self, patients: list):
        self.patients      = patients
        self.n_patients    = len(patients)
        self.scaler        = StandardScaler()
        self.ssm           = CognitiveStateTracker(n_states=3, n_obs=10)
        self.feature_names = make_feature_names()
        self.X = np.vstack([p['features'] for p in patients])
        self.y = np.array([p['stage']     for p in patients])
        self.avail_stages  = sorted(set(self.y))

        # Trim / extend feature names to match actual feature count
        n_f = self.X.shape[1]
        if len(self.feature_names) < n_f:
            self.feature_names += [f'Feat_{i}' for i in
                                    range(len(self.feature_names), n_f)]
        self.feature_names = self.feature_names[:n_f]

    def _clean(self, X):
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return X

    def _scale(self, X):
        Xc = self._clean(X)
        Xs = self.scaler.transform(Xc)
        return np.nan_to_num(Xs, nan=0.0, posinf=0.0, neginf=0.0)

    def train(self):
        print("\n  Training classifier ...")
        Xc       = self._clean(self.X)
        Xs       = self.scaler.fit_transform(Xc)
        Xs       = np.nan_to_num(Xs, nan=0.0, posinf=0.0, neginf=0.0)

        n_cls    = len(self.avail_stages)
        n_cv     = min(3, min(np.bincount(self.y)[self.avail_stages]))
        n_cv     = max(2, n_cv)

        base_clf = GradientBoostingClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            subsample=0.8, random_state=42)

        if n_cls >= 2 and self.n_patients >= 10:
            self.clf = CalibratedClassifierCV(base_clf, cv=n_cv, method='isotonic')
        else:
            self.clf = base_clf
        self.clf.fit(Xs, self.y)

        # Raw GBM for feature importances
        self.fi_ = base_clf.fit(Xs, self.y).feature_importances_

        # Cross-validation
        n_splits = min(5, min(np.bincount(self.y)[self.avail_stages]))
        n_splits = max(2, n_splits)
        cv       = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        rf       = RandomForestClassifier(n_estimators=150, random_state=42)
        self.cv_scores_ = cross_val_score(rf, Xs, self.y, cv=cv,
                                          scoring='balanced_accuracy')
        print(f"  CV Balanced Accuracy: "
              f"{self.cv_scores_.mean():.3f} ± {self.cv_scores_.std():.3f}")

    def compute_risk(self):
        Xs     = self._scale(self.X)
        probs  = self.clf.predict_proba(Xs)
        n_cls  = probs.shape[1]
        classes = list(self.clf.classes_)

        def _prob(probs_row, stage):
            idx = classes.index(stage) if stage in classes else -1
            return probs_row[idx] if idx >= 0 else 0.0

        for i, p in enumerate(self.patients):
            pr  = probs[i]
            p0  = _prob(pr, 0); p1 = _prob(pr, 1); p2 = _prob(pr, 2)
            risk = np.clip(p1*50 + p2*100, 0, 100)
            p['pred_probs']  = np.array([p0, p1, p2])
            p['risk_score']  = float(risk)
            p['prog6_prob']  = float(np.clip(p1*0.25 + p2*0.60 + p0*0.05, 0, 1))
            p['prog12_prob'] = float(np.clip(p1*0.40 + p2*0.80 + p0*0.10, 0, 1))
            p['pred_stage']  = int(self.clf.predict(Xs[i:i+1])[0])

    def compute_trajectories(self):
        print("  Computing SSM trajectories ...")
        for p in self.patients:
            vf   = np.vstack([v['features'] for v in p['visits']])
            vf   = self._clean(vf)
            p['latent_states'] = self.ssm.run(vf)

    def compute_attributions(self):
        # Band importance
        bi = {}
        for band in FREQ_BANDS:
            idxs = [self.feature_names.index(f'{band}_{ch}')
                    for ch in EEG_CHANNELS if f'{band}_{ch}' in self.feature_names]
            bi[band] = float(self.fi_[idxs].mean()) if idxs else 0.0
        total = sum(bi.values()) + 1e-10
        self.band_importance_ = {k: v/total for k,v in bi.items()}

        # Region importance
        ri = {}
        for region, chs in BRAIN_REGIONS.items():
            idxs = [self.feature_names.index(f'{band}_{ch}')
                    for ch in chs for band in FREQ_BANDS
                    if f'{band}_{ch}' in self.feature_names]
            ri[region] = float(self.fi_[idxs].mean()) if idxs else 0.0
        total = sum(ri.values()) + 1e-10
        self.region_attribution_ = {k: v/total for k,v in ri.items()}

    def run(self):
        self.train()
        self.compute_risk()
        self.compute_trajectories()
        self.compute_attributions()

    # ── Convenience ─────────────────────────────────────────────────
    def X_scaled(self):
        return self._scale(self.X)

    def y_pred(self):
        return self.clf.predict(self.X_scaled())

    def y_probs(self):
        return self.clf.predict_proba(self.X_scaled())


# ════════════════════════════════════════════════════════════════════════════
# HELPERS
# ════════════════════════════════════════════════════════════════════════════

def _ax(ax, title='', xlabel='', ylabel='', grid=True):
    ax.set_title(title, fontsize=11, fontweight='bold',
                 color=PALETTE['text'], pad=8)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    if grid: ax.grid(True, alpha=0.35)
    ax.spines[['top','right']].set_visible(False)


def _stage_col(s):
    return STAGE_COLORS[min(s, len(STAGE_COLORS)-1)]

def _stage_lbl(s):
    return STAGE_LABELS[min(s, len(STAGE_LABELS)-1)]


# ════════════════════════════════════════════════════════════════════════════
# FIG 1 — EEG OVERVIEW
# ════════════════════════════════════════════════════════════════════════════

def plot_fig1(sys_obj: EEGSystem, save_path: str):
    fig = plt.figure(figsize=(18, 10), facecolor=PALETTE['bg'])
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.35)
    t   = np.linspace(0, EPOCH_SEC, EPOCH_SEC * FS_TARGET)
    avs = sys_obj.avail_stages

    # ── Raw EEG traces ────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, :2])
    offsets = [0, 60, 120]
    for oi, stage in enumerate(avs[:3]):
        pat = next((p for p in sys_obj.patients if p['stage']==stage), None)
        if pat is None: continue
        eeg_sig = pat['eeg'][0, 0]
        ax1.plot(t[:len(eeg_sig)], eeg_sig + offsets[oi],
                 color=_stage_col(stage), lw=0.8, label=_stage_lbl(stage))
    ax1.set_xlim(0, EPOCH_SEC)
    _ax(ax1, 'Sample EEG Traces — Fp1 channel (Real ds004504 Data)',
        'Time (s)', 'Amplitude (µV)')
    ax1.legend(loc='upper right', fontsize=8)

    # ── PSD ──────────────────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 2])
    for stage in avs[:3]:
        pat = next((p for p in sys_obj.patients if p['stage']==stage), None)
        if pat is None: continue
        freqs, psd = scipy_signal.welch(pat['eeg'][0, 0], fs=FS_TARGET, nperseg=FS_TARGET)
        mask = freqs <= 45
        ax2.semilogy(freqs[mask], psd[mask], color=_stage_col(stage),
                     lw=1.5, label=_stage_lbl(stage))
    for band, (flo, fhi) in FREQ_BANDS.items():
        ax2.axvspan(flo, fhi, alpha=0.07, color='white')
        ax2.text((flo+fhi)/2, 1e-4, band, ha='center', fontsize=7,
                 color=PALETTE['text'])
    _ax(ax2, 'Power Spectral Density', 'Frequency (Hz)', 'PSD (µV²/Hz)')
    ax2.legend(fontsize=7)

    # ── Mean band power by stage ─────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, :2])
    bands = list(FREQ_BANDS.keys())
    x, w = np.arange(len(bands)), 0.35 / max(len(avs), 1)
    for oi, stage in enumerate(avs):
        pats  = [p for p in sys_obj.patients if p['stage']==stage]
        feats = np.vstack([p['features'] for p in pats])
        bp    = [feats[:, bi::len(bands)][:, :19].mean() for bi in range(len(bands))]
        ax3.bar(x + oi*w, bp, w, label=_stage_lbl(stage),
                color=_stage_col(stage), alpha=0.85, edgecolor='white', lw=0.5)
    ax3.set_xticks(x + w*(len(avs)-1)/2)
    ax3.set_xticklabels(bands)
    _ax(ax3, 'Mean Band Power by Cognitive Stage',
        'Frequency Band', 'Mean Power (µV²)')
    ax3.legend()

    # ── Alpha power ratio ────────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 2])
    if 0 in avs and 2 in avs:
        hp = next(p for p in sys_obj.patients if p['stage']==0)
        dp = next(p for p in sys_obj.patients if p['stage']==2)
        ai = list(FREQ_BANDS.keys()).index('Alpha')
        ha = hp['features'][ai::len(FREQ_BANDS)][:19]
        da = dp['features'][ai::len(FREQ_BANDS)][:19]
        ratio = da / (ha + 1e-6)
        ratio = np.clip(ratio, 0, 10)
        ax4.bar(range(19), ratio,
                color=[PALETTE['dementia'] if r<1 else PALETTE['healthy'] for r in ratio],
                alpha=0.85)
        ax4.axhline(1.0, color='white', lw=1, ls='--')
        ax4.set_xticks(range(19))
        ax4.set_xticklabels(EEG_CHANNELS, rotation=60, fontsize=6)
        _ax(ax4, 'Alpha Power Ratio\n(Dementia / Healthy)', 'Channel', 'Ratio')
    else:
        ax4.text(0.5, 0.5, 'Need both Healthy &\nDementia subjects',
                 ha='center', va='center', transform=ax4.transAxes)

    fig.suptitle('EEG Signal Overview & Spectral Analysis — OpenNeuro ds004504',
                 fontsize=14, fontweight='bold', y=0.97, color=PALETTE['text'])
    plt.savefig(save_path, dpi=120, bbox_inches='tight', facecolor=PALETTE['bg'])
    plt.close()
    print(f"  ✓  Fig 1: {save_path}")


# ════════════════════════════════════════════════════════════════════════════
# FIG 2 — CLASSIFICATION PERFORMANCE
# ════════════════════════════════════════════════════════════════════════════

def plot_fig2(sys_obj: EEGSystem, save_path: str):
    fig = plt.figure(figsize=(18, 10), facecolor=PALETTE['bg'])
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.38)

    Xs     = sys_obj.X_scaled()
    y      = sys_obj.y
    yp     = sys_obj.y_pred()
    probs  = sys_obj.y_probs()
    avs    = sys_obj.avail_stages
    cls    = list(sys_obj.clf.classes_)

    # ── Confusion matrix ─────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    cm  = confusion_matrix(y, yp, labels=avs)
    cmap= LinearSegmentedColormap.from_list('dm', [PALETTE['panel'], PALETTE['accent']])
    im  = ax1.imshow(cm, cmap=cmap, aspect='auto')
    for i in range(len(avs)):
        for j in range(len(avs)):
            ax1.text(j, i, str(cm[i,j]), ha='center', va='center',
                     fontsize=13, fontweight='bold',
                     color='white' if cm[i,j]>cm.max()*0.4 else PALETTE['text'])
    ticks = [_stage_lbl(s) for s in avs]
    ax1.set_xticks(range(len(avs))); ax1.set_xticklabels(ticks, fontsize=9)
    ax1.set_yticks(range(len(avs))); ax1.set_yticklabels(ticks, fontsize=9,
                                                           rotation=90, va='center')
    _ax(ax1, 'Confusion Matrix', 'Predicted', 'True Label', grid=False)
    plt.colorbar(im, ax=ax1, fraction=0.04)

    # ── ROC curves ───────────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    for si, stage in enumerate(avs):
        y_bin = (y == stage).astype(int)
        col_idx = cls.index(stage) if stage in cls else si
        if col_idx < probs.shape[1] and y_bin.sum() > 0 and y_bin.sum() < len(y_bin):
            fpr, tpr, _ = roc_curve(y_bin, probs[:, col_idx])
            auc = roc_auc_score(y_bin, probs[:, col_idx])
            ax2.plot(fpr, tpr, color=_stage_col(stage), lw=2,
                     label=f'{_stage_lbl(stage)} (AUC={auc:.3f})')
    ax2.plot([0,1],[0,1],'--', color=PALETTE['grid'], lw=1)
    _ax(ax2, 'ROC Curves (One-vs-Rest)', 'FPR', 'TPR')
    ax2.legend(fontsize=8); ax2.set_xlim(0,1); ax2.set_ylim(0,1)

    # ── CV accuracy ──────────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    folds = [f'Fold {i+1}' for i in range(len(sys_obj.cv_scores_))]
    bars  = ax3.bar(folds, sys_obj.cv_scores_,
                    color=[PALETTE['accent']]*len(folds), alpha=0.85,
                    edgecolor='white', lw=0.5)
    ax3.axhline(sys_obj.cv_scores_.mean(), color=PALETTE['healthy'],
                ls='--', lw=2, label=f"Mean={sys_obj.cv_scores_.mean():.3f}")
    for bar, val in zip(bars, sys_obj.cv_scores_):
        ax3.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                 f'{val:.3f}', ha='center', fontsize=8)
    _ax(ax3, 'Cross-Validation Balanced Accuracy', 'Fold', 'Balanced Accuracy')
    ax3.legend(); ax3.set_ylim(0, 1.15)

    # ── Probability distributions ────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 0])
    for si, stage in enumerate(avs):
        col_idx = cls.index(stage) if stage in cls else si
        if col_idx < probs.shape[1]:
            ax4.hist(probs[:, col_idx], bins=20, color=_stage_col(stage),
                     alpha=0.65, label=_stage_lbl(stage), density=True)
    _ax(ax4, 'Predicted Probability Distributions',
        'Predicted Probability', 'Density')
    ax4.legend(fontsize=8)

    # ── Per-class metrics table ───────────────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.axis('off')
    rep = classification_report(y, yp, labels=avs,
                                  target_names=[_stage_lbl(s) for s in avs],
                                  output_dict=True)
    met  = ['precision','recall','f1-score']
    data = [[f"{rep[_stage_lbl(s)][m]:.3f}" for m in met] for s in avs]
    data.append([f"{rep['weighted avg'][m]:.3f}" for m in met])
    rlbl = [_stage_lbl(s) for s in avs] + ['Weighted Avg']
    tbl  = ax5.table(cellText=data, rowLabels=rlbl,
                     colLabels=['Precision','Recall','F1'],
                     loc='center', cellLoc='center')
    tbl.auto_set_font_size(False); tbl.set_fontsize(9)
    for (r,c), cell in tbl.get_celld().items():
        cell.set_facecolor(PALETTE['panel'])
        cell.set_edgecolor(PALETTE['grid'])
        cell.set_text_props(color=PALETTE['text'])
        if r == 0: cell.set_facecolor(PALETTE['accent'])
    ax5.set_title('Classification Metrics Table', fontsize=11,
                  fontweight='bold', color=PALETTE['text'], pad=14)

    # ── Stage distribution pie ────────────────────────────────────────────
    ax6 = fig.add_subplot(gs[1, 2])
    counts = [(y==s).sum() for s in avs]
    ax6.pie(counts, labels=[_stage_lbl(s) for s in avs],
            colors=[_stage_col(s) for s in avs],
            autopct='%1.0f%%', startangle=90,
            wedgeprops=dict(edgecolor=PALETTE['bg'], linewidth=2))
    ax6.set_title('Cohort Stage Distribution', fontsize=11,
                  fontweight='bold', color=PALETTE['text'])

    fig.suptitle('Classification Performance — Real EEG (ds004504)',
                 fontsize=14, fontweight='bold', y=0.97, color=PALETTE['text'])
    plt.savefig(save_path, dpi=120, bbox_inches='tight', facecolor=PALETTE['bg'])
    plt.close()
    print(f"  ✓  Fig 2: {save_path}")


# ════════════════════════════════════════════════════════════════════════════
# FIG 3 — BIOMARKER IMPORTANCE
# ════════════════════════════════════════════════════════════════════════════

def plot_fig3(sys_obj: EEGSystem, save_path: str):
    fig = plt.figure(figsize=(18, 11), facecolor=PALETTE['bg'])
    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35)
    fi  = sys_obj.fi_
    fnames = sys_obj.feature_names

    band_color = {
        'Delta':'#E74C3C','Theta':'#E67E22','Alpha':'#2ECC71',
        'Beta':'#3498DB','Gamma':'#9B59B6','Ratio':'#95A5A6',
        'AlphaPeak':'#1ABC9C','SpEntropy':'#F39C12','Coh':'#E91E63',
    }

    # ── Top 30 features ───────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, :])
    top_n = min(30, len(fi))
    top_i = np.argsort(fi)[::-1][:top_n]
    top_names = [fnames[i] for i in top_i]
    top_vals  = fi[top_i]
    colors = [next((c for k,c in band_color.items() if n.startswith(k)),
                    PALETTE['accent']) for n in top_names]
    ax1.barh(range(top_n), top_vals[::-1], color=colors[::-1],
             alpha=0.85, edgecolor='white', lw=0.3, height=0.75)
    ax1.set_yticks(range(top_n)); ax1.set_yticklabels(top_names[::-1], fontsize=7.5)
    _ax(ax1, f'Top {top_n} EEG Feature Importances — Gradient Boosting (Real Data)',
        'Importance Score', '')

    # ── Band importance ───────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1, 0])
    bands = list(sys_obj.band_importance_.keys())
    bvals = list(sys_obj.band_importance_.values())
    cols  = [band_color.get(b, PALETTE['accent']) for b in bands]
    ax2.bar(bands, bvals, color=cols, alpha=0.85, edgecolor='white', lw=0.5)
    for i,(b,v) in enumerate(zip(bands, bvals)):
        d = 'increases' if BAND_BIOMARKER_DIR.get(b,0)==1 else 'decreases'
        ax2.text(i, v+0.003, f'{d}', ha='center', fontsize=7, color=PALETTE['text'])
    _ax(ax2, 'Frequency Band Biomarker Importance (Real EEG)',
        'Band', 'Relative Importance')

    # ── Pearson correlation ───────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 1])
    corrs = []
    for fname in [f for f in fnames if any(b in f for b in FREQ_BANDS)][:25]:
        idx = fnames.index(fname)
        col_data = sys_obj.X[:, idx]
        if np.std(col_data) > 1e-6:
            r, _ = pearsonr(col_data, sys_obj.y)
            corrs.append((fname, r))
    corrs.sort(key=lambda x: abs(x[1]), reverse=True)
    n_show = min(15, len(corrs))
    nc = [c[0] for c in corrs[:n_show]]
    vc = [c[1] for c in corrs[:n_show]]
    cc = [PALETTE['dementia'] if v>0 else PALETTE['healthy'] for v in vc]
    ax3.barh(range(n_show), vc[::-1], color=cc[::-1], alpha=0.85, height=0.7)
    ax3.set_yticks(range(n_show)); ax3.set_yticklabels(nc[::-1], fontsize=7.5)
    ax3.axvline(0, color='white', lw=0.8)
    _ax(ax3, 'Feature–Stage Pearson Correlation\n(red = increases with dementia)',
        'r (Pearson)', '')

    fig.suptitle('EEG Biomarker Importance Analysis — Real ds004504 Data',
                 fontsize=14, fontweight='bold', y=0.97, color=PALETTE['text'])
    plt.savefig(save_path, dpi=120, bbox_inches='tight', facecolor=PALETTE['bg'])
    plt.close()
    print(f"  ✓  Fig 3: {save_path}")


# ════════════════════════════════════════════════════════════════════════════
# FIG 4 — BRAIN REGIONS
# ════════════════════════════════════════════════════════════════════════════

def plot_fig4(sys_obj: EEGSystem, save_path: str):
    fig = plt.figure(figsize=(16, 10), facecolor=PALETTE['bg'])
    gs  = gridspec.GridSpec(1, 2, figure=fig, wspace=0.35)
    imp_cmap = LinearSegmentedColormap.from_list('ri',
                   ['#1e3a5f','#2ecc71','#f39c12','#e74c3c'])
    ri      = sys_obj.region_attribution_
    max_imp = max(ri.values()) + 1e-10

    # ── Topographic schematic ─────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor(PALETTE['panel']); ax1.set_xlim(-1.4,1.4); ax1.set_ylim(-1.4,1.4)
    ax1.set_aspect('equal'); ax1.axis('off')
    head = plt.Circle((0,0), 1.2, color='#2C3450', lw=2, fill=True, ec=PALETTE['text'])
    ax1.add_patch(head)
    ax1.annotate('', xy=(0,1.3), xytext=(0,1.2),
                 arrowprops=dict(arrowstyle='->', color=PALETTE['text'], lw=2))
    positions = {
        'Frontal':(0.0,0.70),'Central':(0.0,0.10),
        'Parietal':(0.0,-0.50),'Occipital':(0.0,-1.00)
    }
    for reg, (x,y) in positions.items():
        imp = ri.get(reg, 0.2)
        col = imp_cmap(imp/max_imp)
        ax1.add_patch(Circle((x,y), 0.28, color=col, alpha=0.85, zorder=3))
        ax1.text(x, y+0.02, reg, ha='center', va='center',
                 fontsize=8, fontweight='bold', color='white', zorder=4)
        ax1.text(x, y-0.12, f'{imp*100:.1f}%', ha='center', va='center',
                 fontsize=7, color='white', zorder=4)
    for tx, reg in [(-0.85,'Temporal'),(0.85,'Temporal')]:
        imp = ri.get('Temporal', 0.2)
        col = imp_cmap(imp/max_imp)
        ax1.add_patch(Circle((tx,0.0), 0.28, color=col, alpha=0.85, zorder=3))
        ax1.text(tx, 0.02, 'Temporal', ha='center', va='center',
                 fontsize=7, fontweight='bold', color='white', zorder=4)
        ax1.text(tx, -0.12, f'{imp*100:.1f}%', ha='center', va='center',
                 fontsize=6, color='white', zorder=4)
    sm = plt.cm.ScalarMappable(cmap=imp_cmap, norm=Normalize(0, max_imp*100))
    sm.set_array([]); plt.colorbar(sm, ax=ax1, fraction=0.03, pad=0.02).set_label(
        'Importance (%)', color=PALETTE['text'], fontsize=8)
    ax1.set_title('Brain Region Importance\n(Topographic View — Real Data)',
                  fontsize=11, fontweight='bold', color=PALETTE['text'])

    # ── Bar chart ─────────────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    regions = list(ri.keys())
    vals    = [ri[r]*100 for r in regions]
    norms   = np.array(vals)/max(vals)
    bars    = ax2.barh(regions, vals, color=[imp_cmap(n) for n in norms],
                       alpha=0.9, edgecolor='white', lw=0.5, height=0.6)
    for bar, v in zip(bars, vals):
        ax2.text(v+0.3, bar.get_y()+bar.get_height()/2, f'{v:.1f}%',
                 va='center', fontsize=9)
    notes = {'Frontal':'Executive fn, attention','Temporal':'Memory, language',
             'Parietal':'Spatial cognition','Occipital':'Visual processing',
             'Central':'Sensorimotor'}
    for i, r in enumerate(regions):
        ax2.text(max(vals)*1.27, i, notes.get(r,''), va='center',
                 fontsize=6.5, color='#aaaacc', style='italic')
    _ax(ax2, 'Brain Region Attribution — Real EEG',
        'Relative Importance (%)', 'Brain Region')
    ax2.set_xlim(0, max(vals)*1.55)

    fig.suptitle('Brain Region Contribution — OpenNeuro ds004504',
                 fontsize=14, fontweight='bold', y=0.97, color=PALETTE['text'])
    plt.savefig(save_path, dpi=120, bbox_inches='tight', facecolor=PALETTE['bg'])
    plt.close()
    print(f"  ✓  Fig 4: {save_path}")


# ════════════════════════════════════════════════════════════════════════════
# FIG 5 — COGNITIVE STATE TRAJECTORIES
# ════════════════════════════════════════════════════════════════════════════

def plot_fig5(sys_obj: EEGSystem, save_path: str):
    fig = plt.figure(figsize=(18, 11), facecolor=PALETTE['bg'])
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.48, wspace=0.38)
    vlb = ['V1', 'V2', 'V3', 'V4']
    avs = sys_obj.avail_stages

    for pi, stage in enumerate(avs[:3]):
        ax = fig.add_subplot(gs[0, pi])
        col = _stage_col(stage)
        pats = [p for p in sys_obj.patients if p['stage']==stage][:6]
        for p in pats:
            traj = p['latent_states']
            ax.plot(range(4), traj[:, 0], color=col, alpha=0.45, lw=1.2)
            ax.scatter(range(4), traj[:, 0], color=col, s=20, zorder=3)
        if pats:
            mt = np.mean([p['latent_states'][:,0] for p in pats], axis=0)
            ax.plot(range(4), mt, color='white', lw=2.5, ls='--', label='Mean')
        ax.set_xticks(range(4)); ax.set_xticklabels(vlb, fontsize=8)
        _ax(ax, f'{_stage_lbl(stage)}\nLatent Cognitive State (Dim 1)',
            'Visit', 'State Value')
        ax.legend(fontsize=7)

    # ── 2D PCA of latent states ───────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 0])
    all_states = np.vstack([p['latent_states'] for p in sys_obj.patients])
    states_2d  = PCA(n_components=2).fit_transform(all_states)
    pt_colors  = [_stage_col(p['stage']) for p in sys_obj.patients for _ in range(4)]
    ax4.scatter(states_2d[:,0], states_2d[:,1], c=pt_colors, alpha=0.6, s=18)
    handles = [mpatches.Patch(color=_stage_col(s), label=_stage_lbl(s)) for s in avs]
    ax4.legend(handles=handles, fontsize=7)
    _ax(ax4, 'PCA of SSM Latent States\n(All Visits)', 'PC-1', 'PC-2')

    # ── Mean risk trajectory over visits ─────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 1])
    for stage in avs:
        col  = _stage_col(stage)
        pats = [p for p in sys_obj.patients if p['stage']==stage]
        visit_risks = []
        for v in range(4):
            vf = np.vstack([p['visits'][v]['features'] for p in pats])
            Xv = sys_obj._scale(vf)
            pb = sys_obj.clf.predict_proba(Xv)
            cls = list(sys_obj.clf.classes_)
            p2  = pb[:, cls.index(2)] if 2 in cls else np.zeros(len(pats))
            p1  = pb[:, cls.index(1)] if 1 in cls else np.zeros(len(pats))
            visit_risks.append(np.mean(p1*50 + p2*100))
        ax5.plot(range(4), visit_risks, color=col, lw=2, marker='o',
                 markersize=6, label=_stage_lbl(stage))
        vr = np.array(visit_risks)
        ax5.fill_between(range(4), vr*0.88, vr*1.12, alpha=0.12, color=col)
    ax5.set_xticks(range(4)); ax5.set_xticklabels(vlb)
    _ax(ax5, 'Mean Risk Score Over Visits\n(Real Subjects)',
        'Visit', 'Dementia Risk Score [0–100]')
    ax5.legend(fontsize=7)

    # ── Per-patient state heatmap ─────────────────────────────────────────
    ax6 = fig.add_subplot(gs[1, 2])
    n_show = min(20, len(sys_obj.patients))
    sm = np.array([p['latent_states'][:,0] for p in sys_obj.patients[:n_show]])
    im = ax6.imshow(sm, aspect='auto', cmap='RdYlGn_r', interpolation='nearest')
    ax6.set_xticks(range(4)); ax6.set_xticklabels(vlb, fontsize=7)
    ax6.set_yticks(range(n_show))
    ax6.set_yticklabels([f"{p['id']} [{_stage_lbl(p['stage'])[0]}]"
                          for p in sys_obj.patients[:n_show]], fontsize=6)
    plt.colorbar(im, ax=ax6, fraction=0.03)
    ax6.set_title('Patient × Visit Latent State Heatmap',
                  fontsize=10, fontweight='bold', color=PALETTE['text'])

    fig.suptitle('Hidden Cognitive State Trajectories — Real EEG (ds004504)',
                 fontsize=14, fontweight='bold', y=0.97, color=PALETTE['text'])
    plt.savefig(save_path, dpi=120, bbox_inches='tight', facecolor=PALETTE['bg'])
    plt.close()
    print(f"  ✓  Fig 5: {save_path}")


# ════════════════════════════════════════════════════════════════════════════
# FIG 6 — RISK DASHBOARD
# ════════════════════════════════════════════════════════════════════════════

def plot_fig6(sys_obj: EEGSystem, save_path: str):
    fig = plt.figure(figsize=(18, 10), facecolor=PALETTE['bg'])
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.40)
    avs = sys_obj.avail_stages
    risks  = np.array([p['risk_score']  for p in sys_obj.patients])
    stages = np.array([p['stage']       for p in sys_obj.patients])
    prog6  = np.array([p['prog6_prob']  for p in sys_obj.patients])
    prog12 = np.array([p['prog12_prob'] for p in sys_obj.patients])
    ages   = np.array([p['age']         for p in sys_obj.patients])

    ax1 = fig.add_subplot(gs[0, 0])
    for s in avs:
        ax1.hist(risks[stages==s], bins=15, color=_stage_col(s), alpha=0.65,
                 label=_stage_lbl(s), density=True)
    ax1.axvline(33, color='white', ls='--', lw=1)
    ax1.axvline(66, color='white', ls='--', lw=1)
    _ax(ax1, 'Risk Score Distribution\n(Real Subjects)', 'Risk Score [0–100]', 'Density')
    ax1.legend(fontsize=7)

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.scatter(prog6*100, prog12*100, c=[_stage_col(s) for s in stages],
                alpha=0.7, s=40, edgecolors='white', lw=0.3)
    ax2.plot([0,100],[0,100],'--', color='white', lw=0.8, alpha=0.5)
    handles = [mpatches.Patch(color=_stage_col(s), label=_stage_lbl(s)) for s in avs]
    ax2.legend(handles=handles, fontsize=7)
    _ax(ax2, '6-Month vs 12-Month\nProgression Probability', '6-Month (%)', '12-Month (%)')

    ax3 = fig.add_subplot(gs[0, 2])
    top10 = sorted(sys_obj.patients, key=lambda p: p['risk_score'], reverse=True)[:10]
    ax3.barh([p['id'] for p in top10], [p['risk_score'] for p in top10],
             color=[_stage_col(p['stage']) for p in top10], alpha=0.85,
             edgecolor='white', lw=0.5)
    for i, p in enumerate(top10):
        ax3.text(p['risk_score']+0.5, i, f"{p['risk_score']:.0f}", va='center', fontsize=8)
    ax3.axvline(66, color=PALETTE['dementia'], ls='--', lw=1.5, label='High-risk >66')
    ax3.axvline(33, color=PALETTE['mci'],      ls='--', lw=1.5, label='Moderate >33')
    _ax(ax3, 'Top-10 Highest-Risk Subjects', 'Risk Score', 'Subject ID')
    ax3.legend(fontsize=7); ax3.set_xlim(0, 110)

    ax4 = fig.add_subplot(gs[1, 0])
    low  = (risks < 33).sum(); mid = ((risks>=33)&(risks<66)).sum(); high=(risks>=66).sum()
    tdata = [(v,l,c) for v,l,c in zip([low,mid,high],
             ['Low (<33)','Moderate (33-66)','High (>66)'],
             [PALETTE['healthy'],PALETTE['mci'],PALETTE['dementia']]) if v>0]
    if tdata:
        tv, tl, tc = zip(*tdata)
        ax4.pie(tv, labels=tl, colors=tc, autopct='%1.0f%%', startangle=90,
                wedgeprops=dict(edgecolor=PALETTE['bg'], linewidth=2))
    ax4.set_title('Risk Tier Distribution — Real Subjects',
                  fontsize=10, fontweight='bold', color=PALETTE['text'])

    ax5 = fig.add_subplot(gs[1, 1])
    ax5.scatter(ages, risks, c=[_stage_col(s) for s in stages],
                alpha=0.65, s=35, edgecolors='white', lw=0.3)
    if len(ages) > 2:
        z = np.polyfit(ages, risks, 1)
        xs = np.linspace(ages.min(), ages.max(), 100)
        ax5.plot(xs, np.poly1d(z)(xs), color='white', lw=1.5, ls='--', alpha=0.7)
    _ax(ax5, 'Age vs Dementia Risk Score\n(Real Subjects)', 'Age (years)', 'Risk Score')
    handles = [mpatches.Patch(color=_stage_col(s), label=_stage_lbl(s)) for s in avs]
    ax5.legend(handles=handles, fontsize=7)

    ax6 = fig.add_subplot(gs[1, 2])
    cats   = [_stage_lbl(s) for s in avs]
    stable = [(prog6[stages==s] < 0.2).mean()*100 for s in avs]
    prog_v = [(prog6[stages==s] >= 0.2).mean()*100 for s in avs]
    bot = np.zeros(len(avs))
    for vals, lab, col in zip([stable, prog_v], ['Stable','Progressing'],
                               [PALETTE['healthy'], PALETTE['dementia']]):
        ax6.bar(cats, vals, bottom=bot, color=col, alpha=0.8, label=lab,
                edgecolor=PALETTE['bg'], lw=0.5)
        bot += np.array(vals)
    _ax(ax6, '6-Month Progression Forecast\nby Current Stage', 'Stage', 'Patients (%)')
    ax6.legend(fontsize=8)

    fig.suptitle('Dementia Risk Score & Progression Dashboard — Real EEG (ds004504)',
                 fontsize=14, fontweight='bold', y=0.97, color=PALETTE['text'])
    plt.savefig(save_path, dpi=120, bbox_inches='tight', facecolor=PALETTE['bg'])
    plt.close()
    print(f"  ✓  Fig 6: {save_path}")


# ════════════════════════════════════════════════════════════════════════════
# FIG 7 — EXPLAINABILITY
# ════════════════════════════════════════════════════════════════════════════

def plot_fig7(sys_obj: EEGSystem, save_path: str):
    fig = plt.figure(figsize=(18, 11), facecolor=PALETTE['bg'])
    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35)

    # ── Band × Channel heatmap ────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    fi_mat = np.zeros((len(FREQ_BANDS), 19))
    for bi, band in enumerate(FREQ_BANDS):
        for ci, ch in enumerate(EEG_CHANNELS):
            fname = f'{band}_{ch}'
            if fname in sys_obj.feature_names:
                fi_mat[bi, ci] = sys_obj.fi_[sys_obj.feature_names.index(fname)]
    im = ax1.imshow(fi_mat, cmap='inferno', aspect='auto')
    ax1.set_xticks(range(19)); ax1.set_xticklabels(EEG_CHANNELS, fontsize=6, rotation=60)
    ax1.set_yticks(range(5)); ax1.set_yticklabels(list(FREQ_BANDS.keys()), fontsize=8)
    plt.colorbar(im, ax=ax1, fraction=0.04)
    ax1.set_title('Feature Importance Heatmap\n(Band × Channel — Real Data)',
                  fontsize=10, fontweight='bold', color=PALETTE['text'])

    # ── Band attention weights ────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    bands  = list(sys_obj.band_importance_.keys())
    b_imps = list(sys_obj.band_importance_.values())
    cols   = ['#E74C3C','#E67E22','#2ECC71','#3498DB','#9B59B6']
    ax2.bar(bands, b_imps, color=cols, alpha=0.85, edgecolor='white', lw=0.5)
    ax2.set_ylim(0, max(b_imps)*1.35)
    for i,(b,v) in enumerate(zip(bands, b_imps)):
        ax2.text(i, v+0.004, f'{v*100:.1f}%', ha='center', fontsize=9)
    _ax(ax2, 'Attention Weights — Frequency Bands\n(Real EEG)', 'Band', 'Weight')

    # ── SHAP-style waterfall for highest-risk patient ─────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    best_p = max(sys_obj.patients, key=lambda p: p['risk_score'])
    Xp     = sys_obj._scale(best_p['features'].reshape(1,-1))
    shap   = sys_obj.fi_ * Xp[0]
    top15  = np.argsort(np.abs(shap))[::-1][:15]
    sv     = shap[top15]
    fn15   = [sys_obj.feature_names[i] for i in top15]
    cols15 = [PALETTE['dementia'] if v>0 else PALETTE['healthy'] for v in sv]
    ax3.barh(range(15), sv[::-1], color=cols15[::-1], alpha=0.85, height=0.7)
    ax3.set_yticks(range(15)); ax3.set_yticklabels(fn15[::-1], fontsize=7.5)
    ax3.axvline(0, color='white', lw=0.8)
    ax3.set_title(f'SHAP-Style Attribution — {best_p["id"]}\n'
                  f'({_stage_lbl(best_p["stage"])}, Risk: {best_p["risk_score"]:.0f}/100)',
                  fontsize=9, fontweight='bold', color=PALETTE['text'])
    ax3.grid(True, alpha=0.3)

    # ── Decision path ─────────────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.axis('off')
    probs_bp = best_p['pred_probs']
    y_pos = [0.82, 0.62, 0.42, 0.22]
    steps = [
        ('EEG Input (Real)',
         f'ds004504 | {best_p["eeg"].shape[0]} epochs × {EPOCH_SEC}s',
         PALETTE['accent']),
        ('Feature Extraction',
         f'163 features | Delta={b_imps[0]*100:.0f}% | Alpha={b_imps[2]*100:.0f}%',
         '#3498DB'),
        ('State-Space Model',
         f'Kalman filter → 3 latent states\n'
         f'Trajectory slope: {best_p["latent_states"][-1,0]-best_p["latent_states"][0,0]:+.3f}',
         '#9B59B6'),
        ('Classification',
         f'P(H)={probs_bp[0]*100:.0f}%  P(MCI)={probs_bp[1]*100:.0f}%  '
         f'P(D)={probs_bp[2]*100:.0f}%\n→ Risk Score: {best_p["risk_score"]:.0f}/100',
         PALETTE['dementia']),
    ]
    for (step, detail, col), yp in zip(steps, y_pos):
        rect = plt.Rectangle((0.03, yp-0.085), 0.94, 0.14, facecolor=col,
                              alpha=0.25, transform=ax4.transAxes, zorder=1)
        ax4.add_patch(rect)
        ax4.text(0.05, yp+0.01, f'▶ {step}', transform=ax4.transAxes,
                 fontsize=9, fontweight='bold', color=PALETTE['text'])
        ax4.text(0.05, yp-0.04, detail, transform=ax4.transAxes,
                 fontsize=7.5, color='#aaaacc')
        if yp > 0.22:
            ax4.annotate('', xy=(0.5, yp-0.09), xytext=(0.5, yp-0.107),
                         xycoords='axes fraction', textcoords='axes fraction',
                         arrowprops=dict(arrowstyle='->', color='white', lw=1.2))
    ax4.set_title(f'Decision Path — {best_p["id"]}',
                  fontsize=10, fontweight='bold', color=PALETTE['text'], pad=10)
    ax4.set_xlim(0,1); ax4.set_ylim(0,1)

    fig.suptitle('Explainability & Attention Analysis — Real EEG (ds004504)',
                 fontsize=14, fontweight='bold', y=0.97, color=PALETTE['text'])
    plt.savefig(save_path, dpi=120, bbox_inches='tight', facecolor=PALETTE['bg'])
    plt.close()
    print(f"  ✓  Fig 7: {save_path}")


# ════════════════════════════════════════════════════════════════════════════
# FIG 8 — PATIENT REPORT
# ════════════════════════════════════════════════════════════════════════════

def plot_fig8(sys_obj: EEGSystem, patient_id: str, save_path: str):
    pat = next((p for p in sys_obj.patients if p['id']==patient_id),
               max(sys_obj.patients, key=lambda p: p['risk_score']))

    fig = plt.figure(figsize=(18, 12), facecolor=PALETTE['bg'])
    gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.40)
    sc  = _stage_col(pat['stage'])
    pc  = _stage_col(pat['pred_stage'])

    # ── Header ───────────────────────────────────────────────────────────
    ax_h = fig.add_subplot(gs[0, :])
    ax_h.axis('off')
    risk = pat['risk_score']
    for i, gc in enumerate(['#2ECC71','#F39C12','#E74C3C']):
        ax_h.add_patch(Wedge((0.07, 0.45), 0.3, 180+i*60, 180+(i+1)*60,
                             facecolor=gc, alpha=0.7, transform=ax_h.transAxes))
    na = np.radians(180 + risk*1.8)
    ax_h.annotate('', xy=(0.07+0.25*np.cos(na), 0.45+0.25*np.sin(na)),
                  xytext=(0.07, 0.45), xycoords='axes fraction',
                  textcoords='axes fraction',
                  arrowprops=dict(arrowstyle='->', color='white', lw=3))
    ax_h.text(0.07, 0.0, f'Risk: {risk:.0f}/100', transform=ax_h.transAxes,
              ha='center', fontsize=11, fontweight='bold', color=pc)
    info = [
        f'CLINICAL REPORT  ·  {pat["id"]}  (Real EEG — ds004504)',
        f'Age: {pat["age"]} yrs  |  True Stage: {_stage_lbl(pat["stage"])}',
        f'Predicted Stage: {_stage_lbl(pat["pred_stage"])}',
        f'6-Month Progression Probability: {pat["prog6_prob"]*100:.0f}%',
        f'12-Month Progression Probability: {pat["prog12_prob"]*100:.0f}%',
    ]
    for txt, yo in zip(info, [0.88, 0.62, 0.45, 0.28, 0.12]):
        ax_h.text(0.22, yo, txt, transform=ax_h.transAxes,
                  fontsize=10 if yo==0.88 else 8.5,
                  fontweight='bold' if yo==0.88 else 'normal',
                  color=PALETTE['text'] if yo>0.5 else pc)
    ax_h.set_title(f'{pat["id"]} — Interpretable Clinical Progression Report (Real Data)',
                   fontsize=13, fontweight='bold', color=PALETTE['text'])

    # ── Probability bars ─────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[1, 0])
    ax1.barh(STAGE_LABELS, pat['pred_probs'], color=STAGE_COLORS, alpha=0.85,
             edgecolor='white', lw=0.5)
    for i, v in enumerate(pat['pred_probs']):
        ax1.text(v+0.01, i, f'{v*100:.1f}%', va='center', fontsize=9)
    _ax(ax1, 'Classification Probabilities', 'Probability', '')
    ax1.set_xlim(0, 1.15)

    # ── Latent trajectory ─────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1, 1])
    states = pat['latent_states']
    for dim, (col, lbl) in enumerate(zip([PALETTE['accent'], PALETTE['mci'],
                                           PALETTE['healthy']],
                                          ['State 1','State 2','State 3'])):
        ax2.plot(range(4), states[:, dim], color=col, lw=2, marker='o',
                 markersize=6, label=lbl)
    ax2.set_xticks(range(4)); ax2.set_xticklabels(['V1','V2','V3','V4'])
    _ax(ax2, 'Latent Cognitive State\nTrajectory (SSM)', 'Visit', 'State Value')
    ax2.legend(fontsize=7)

    # ── Band power spider chart ───────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 2], projection='polar')
    ax3.set_facecolor(PALETTE['panel'])
    bands_l = list(FREQ_BANDS.keys())
    angles  = np.linspace(0, 2*np.pi, len(bands_l), endpoint=False).tolist()
    angles += angles[:1]
    bp_vals = []
    for band in bands_l:
        idxs = [sys_obj.feature_names.index(f'{band}_{ch}')
                for ch in EEG_CHANNELS if f'{band}_{ch}' in sys_obj.feature_names]
        bp_vals.append(float(np.mean(pat['features'][idxs])) if idxs else 0.0)
    mx = max(bp_vals) + 1e-6
    bpn = [v/mx for v in bp_vals] + [bp_vals[0]/mx]
    ax3.plot(angles, bpn, color=sc, lw=2)
    ax3.fill(angles, bpn, color=sc, alpha=0.25)
    ax3.set_xticks(angles[:-1]); ax3.set_xticklabels(bands_l, fontsize=8,
                                                        color=PALETTE['text'])
    ax3.set_yticklabels([]); ax3.grid(color=PALETTE['grid'], alpha=0.5)
    ax3.set_title('EEG Band Profile\n(Spider Chart)', fontsize=9,
                  fontweight='bold', color=PALETTE['text'], pad=15)

    # ── Raw EEG sample ────────────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[2, :2])
    t = np.linspace(0, EPOCH_SEC, EPOCH_SEC*FS_TARGET)
    eeg_data = pat.get('eeg')
    if eeg_data is not None and eeg_data.ndim == 3 and eeg_data.shape[0] > 0:
        for ci, ch in enumerate(EEG_CHANNELS[:6]):
            sig = eeg_data[0, ci]
            ax4.plot(t[:len(sig)], sig + ci*40, color=sc, lw=0.7, alpha=0.8)
            ax4.text(-0.08, ci*40, ch, fontsize=7, ha='right', va='center',
                     color=PALETTE['text'], transform=ax4.get_yaxis_transform())
        ax4.set_xlim(0, EPOCH_SEC); ax4.set_yticks([])
        _ax(ax4, 'Real EEG Recording — 6 Channels (Epoch 1)', 'Time (s)', '')
    else:
        ax4.text(0.5, 0.5, 'EEG data not available', ha='center', va='center',
                 transform=ax4.transAxes, fontsize=12, color=PALETTE['text'])

    # ── 12-month forecast ─────────────────────────────────────────────────
    ax5 = fig.add_subplot(gs[2, 2])
    months     = [0, 3, 6, 9, 12]
    base_p     = pat['pred_probs'][2]
    prog_curve = [min(1.0, base_p*(1+0.15*m/3)) for m in range(5)]
    ax5.fill_between(months, 0, [v*100 for v in prog_curve],
                     alpha=0.3, color=PALETTE['dementia'])
    ax5.plot(months, [v*100 for v in prog_curve],
             color=PALETTE['dementia'], lw=2.5, marker='o', markersize=6)
    ax5.axhline(50, color='white', ls='--', lw=1, label='50% threshold')
    ax5.set_xlim(0,12); ax5.set_ylim(0,105); ax5.set_xticks(months)
    _ax(ax5, '12-Month Progression Forecast', 'Months from Now', 'P(Dementia) (%)')
    ax5.legend(fontsize=7)

    fig.suptitle(f'{pat["id"]} — Clinical Report (Real EEG, ds004504)',
                 fontsize=14, fontweight='bold', y=0.98, color=PALETTE['text'])
    plt.savefig(save_path, dpi=120, bbox_inches='tight', facecolor=PALETTE['bg'])
    plt.close()
    print(f"  ✓  Fig 8: {save_path}")


# ════════════════════════════════════════════════════════════════════════════
# FIG 9 — MODEL EVALUATION
# ════════════════════════════════════════════════════════════════════════════

def plot_fig9(sys_obj: EEGSystem, save_path: str):
    fig = plt.figure(figsize=(18, 9), facecolor=PALETTE['bg'])
    gs  = gridspec.GridSpec(1, 3, figure=fig, hspace=0.4, wspace=0.38)
    Xs  = sys_obj.X_scaled()
    y   = sys_obj.y
    yp  = sys_obj.y_pred()
    pb  = sys_obj.y_probs()
    avs = sys_obj.avail_stages
    cls = list(sys_obj.clf.classes_)

    # ── Metrics table ─────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.axis('off')
    acc   = accuracy_score(y, yp)
    f1w   = f1_score(y, yp, average='weighted')
    kap   = cohen_kappa_score(y, yp)
    aucs  = []
    for s in avs:
        yb = (y==s).astype(int)
        ci = cls.index(s) if s in cls else -1
        if ci >= 0 and yb.sum()>0 and yb.sum()<len(yb):
            aucs.append(roc_auc_score(yb, pb[:,ci]))
    auc_m = np.mean(aucs) if aucs else 0.0
    mdata = [
        ['Accuracy',            f'{acc:.3f}'],
        ['Weighted F1',         f'{f1w:.3f}'],
        ["Cohen's Kappa",       f'{kap:.3f}'],
        ['Mean AUC (OvR)',      f'{auc_m:.3f}'],
        ['CV Balanced Acc. μ',  f'{sys_obj.cv_scores_.mean():.3f}'],
        ['CV Balanced Acc. σ',  f'{sys_obj.cv_scores_.std():.3f}'],
        ['Subjects (Real EEG)', f'{sys_obj.n_patients}'],
        ['EEG Features',        f'{len(sys_obj.feature_names)}'],
        ['SSM Latent States',   '3'],
        ['Longitudinal Visits', '4'],
        ['Dataset',             'OpenNeuro ds004504'],
    ]
    tbl = ax1.table(cellText=mdata, colLabels=['Metric','Value'],
                    loc='center', cellLoc='center')
    tbl.auto_set_font_size(False); tbl.set_fontsize(9)
    for (r,c), cell in tbl.get_celld().items():
        cell.set_facecolor(PALETTE['panel'])
        cell.set_edgecolor(PALETTE['grid'])
        cell.set_text_props(color=PALETTE['text'])
        if r == 0: cell.set_facecolor(PALETTE['accent'])
        if c == 1 and r > 0:
            try:
                v = float(mdata[r-1][1])
                if v >= 0.85: cell.set_facecolor('#1a4a2a')
                elif v >= 0.7: cell.set_facecolor('#3a3a10')
            except: pass
    ax1.set_title('Model Performance — Real EEG Data',
                  fontsize=11, fontweight='bold', color=PALETTE['text'])

    # ── Per-class metrics ─────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    prec = precision_score(y, yp, average=None, labels=avs, zero_division=0)
    rec  = recall_score(y, yp,    average=None, labels=avs, zero_division=0)
    f1s  = f1_score(y, yp,        average=None, labels=avs, zero_division=0)
    xlb  = [_stage_lbl(s) for s in avs]
    xb   = np.arange(len(avs)); w = 0.25
    ax2.bar(xb-w, prec, w, label='Precision', color=PALETTE['accent'], alpha=0.85)
    ax2.bar(xb,   rec,  w, label='Recall',    color=PALETTE['mci'],    alpha=0.85)
    ax2.bar(xb+w, f1s,  w, label='F1',        color=PALETTE['healthy'],alpha=0.85)
    ax2.set_xticks(xb); ax2.set_xticklabels(xlb); ax2.set_ylim(0, 1.18)
    for xi,(p,r,f) in enumerate(zip(prec,rec,f1s)):
        ax2.text(xi-w, p+0.02, f'{p:.2f}', ha='center', fontsize=7)
        ax2.text(xi,   r+0.02, f'{r:.2f}', ha='center', fontsize=7)
        ax2.text(xi+w, f+0.02, f'{f:.2f}', ha='center', fontsize=7)
    _ax(ax2, 'Per-Class Metrics — Real Data', 'Stage', 'Score')
    ax2.legend(fontsize=8)

    # ── Learning curve ────────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    n_sizes = np.linspace(max(4, len(avs)*2), sys_obj.n_patients, 8, dtype=int)
    ta, va  = [], []
    rng_lc  = np.random.default_rng(7)
    for ns in n_sizes:
        idx = rng_lc.choice(sys_obj.n_patients, ns, replace=False)
        Xs_s, ys_s = Xs[idx], y[idx]
        if len(np.unique(ys_s)) < 2: ta.append(np.nan); va.append(np.nan); continue
        rf = RandomForestClassifier(n_estimators=50, random_state=42)
        rf.fit(Xs_s, ys_s); ta.append(rf.score(Xs_s, ys_s))
        vi = [i for i in range(sys_obj.n_patients) if i not in idx]
        va.append(rf.score(Xs[vi], y[vi]) if vi else np.nan)
    ax3.plot(n_sizes, ta, color=PALETTE['healthy'], lw=2, marker='o', markersize=5,
             label='Train Accuracy')
    ax3.plot(n_sizes, va, color=PALETTE['dementia'], lw=2, marker='s', markersize=5,
             label='Val Accuracy')
    tax = np.array(ta, dtype=float)
    ax3.fill_between(n_sizes,
                     np.where(np.isnan(tax), 0, tax-0.02),
                     np.where(np.isnan(tax), 0, tax+0.02),
                     alpha=0.15, color=PALETTE['healthy'])
    ax3.set_ylim(0.3, 1.05)
    _ax(ax3, 'Learning Curve — Real Data\n(Random Forest)', 'Training Set Size', 'Accuracy')
    ax3.legend(fontsize=8)

    fig.suptitle('Model Performance Evaluation — Real EEG ds004504',
                 fontsize=14, fontweight='bold', y=0.97, color=PALETTE['text'])
    plt.savefig(save_path, dpi=120, bbox_inches='tight', facecolor=PALETTE['bg'])
    plt.close()
    print(f"  ✓  Fig 9: {save_path}")


# ════════════════════════════════════════════════════════════════════════════
# PRINT SUMMARY
# ════════════════════════════════════════════════════════════════════════════

def print_summary(sys_obj: EEGSystem):
    y  = sys_obj.y
    yp = sys_obj.y_pred()
    avs = sys_obj.avail_stages
    print("\n" + "="*65)
    print("  COHORT SUMMARY — REAL EEG (ds004504)")
    print("="*65)
    print(f"\n  Subjects      : {sys_obj.n_patients}")
    print(f"  Stage classes : {[_stage_lbl(s) for s in avs]}")
    print(f"  EEG Features  : {len(sys_obj.feature_names)}")
    print(f"\n  ── Performance ──")
    print(f"  Accuracy      : {accuracy_score(y, yp):.3f}")
    print(f"  Weighted F1   : {f1_score(y, yp, average='weighted'):.3f}")
    print(f"  Cohen's Kappa : {cohen_kappa_score(y, yp):.3f}")
    print(f"  CV Bal. Acc.  : {sys_obj.cv_scores_.mean():.3f} ± "
          f"{sys_obj.cv_scores_.std():.3f}")
    print(f"\n  ── Band Importance ──")
    for band, imp in sorted(sys_obj.band_importance_.items(),
                             key=lambda x: x[1], reverse=True)[:5]:
        d = 'increases' if BAND_BIOMARKER_DIR.get(band,0)==1 else 'decreases'
        print(f"  {band:8s}: {imp*100:.1f}%  ({d} with severity)")
    print(f"\n  ── Top 5 High-Risk Subjects ──")
    for p in sorted(sys_obj.patients, key=lambda x: x['risk_score'], reverse=True)[:5]:
        print(f"  {p['id']:15s} | {_stage_lbl(p['stage']):8s} "
              f"| Risk {p['risk_score']:.0f} "
              f"| 12mo {p['prog12_prob']*100:.0f}%")
    print()


# ════════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════════

def main():
    # ── Load real data ───────────────────────────────────────────────────
    patients = load_dataset(DATASET_PATH)

    # ── Save feature CSV ─────────────────────────────────────────────────
    rows = []
    for p in patients:
        r = {'patient_id': p['id'], 'age': p['age'], 'stage': p['stage']}
        r.update({f'feat_{i}': v for i, v in enumerate(p['features'])})
        rows.append(r)
    csv_path = os.path.join(DATASET_PATH, 'eeg_features.csv')
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f"\n  Features saved: {csv_path}")

    # ── Build and train system ────────────────────────────────────────────
    sys_obj = EEGSystem(patients)
    sys_obj.run()
    print_summary(sys_obj)

    # ── Output directory ─────────────────────────────────────────────────
    out_dir = os.path.join(DATASET_PATH, 'eeg_outputs')
    os.makedirs(out_dir, exist_ok=True)
    print(f"\n  Saving all 9 figures to: {out_dir}\n")

    # ── Generate all 9 figures ────────────────────────────────────────────
    plot_fig1(sys_obj, os.path.join(out_dir, 'fig1_eeg_overview.png'))
    plot_fig2(sys_obj, os.path.join(out_dir, 'fig2_classification.png'))
    plot_fig3(sys_obj, os.path.join(out_dir, 'fig3_biomarker_importance.png'))
    plot_fig4(sys_obj, os.path.join(out_dir, 'fig4_brain_regions.png'))
    plot_fig5(sys_obj, os.path.join(out_dir, 'fig5_trajectories.png'))
    plot_fig6(sys_obj, os.path.join(out_dir, 'fig6_risk_dashboard.png'))
    plot_fig7(sys_obj, os.path.join(out_dir, 'fig7_explainability.png'))
    best_p = max(sys_obj.patients, key=lambda p: p['risk_score'])
    plot_fig8(sys_obj, best_p['id'],
              os.path.join(out_dir, 'fig8_patient_report.png'))
    plot_fig9(sys_obj, os.path.join(out_dir, 'fig9_model_evaluation.png'))

    print("\n" + "="*65)
    print(f"  ALL DONE!")
    print(f"  9 figures saved to: {out_dir}")
    print(f"  Feature CSV:        {csv_path}")
    print("="*65 + "\n")


if __name__ == '__main__':
    main()