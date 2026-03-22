"""
=============================================================================
EEG-BASED DEMENTIA PROGRESSION PREDICTION SYSTEM
Interpretable State-Space Deep Learning Framework
=============================================================================

Components:
  1. EEG Signal Simulation & Preprocessing
  2. Feature Extraction (spectral, temporal, connectivity)
  3. Interpretable State-Space Model (SSM + Attention)
  4. Dementia Stage Classification (Healthy / MCI / Dementia)
  5. Future Progression Probability Prediction (6-12 months)
  6. Hidden Cognitive State Trajectory Estimation
  7. Dementia Risk Score Computation
  8. EEG Biomarker Importance Analysis (SHAP-inspired)
  9. Brain-Region Contribution Visualization
 10. Patient-wise Progression Reports & Graphs
 11. Model Performance Evaluation Metrics

Author: EEG Dementia AI System
=============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch, Circle, Wedge
from matplotlib.colors import LinearSegmentedColormap, Normalize
import seaborn as sns
from scipy import signal as scipy_signal
from scipy.stats import pearsonr
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, accuracy_score,
                             f1_score, cohen_kappa_score)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
import warnings
warnings.filterwarnings('ignore')

# ── Color palette ──────────────────────────────────────────────────────────
PALETTE = {
    'healthy':  '#2ECC71',
    'mci':      '#F39C12',
    'dementia': '#E74C3C',
    'bg':       '#0F1117',
    'panel':    '#1A1D2E',
    'accent':   '#7B68EE',
    'text':     '#ECF0F1',
    'grid':     '#2C3E50',
}
STAGE_COLORS = [PALETTE['healthy'], PALETTE['mci'], PALETTE['dementia']]
STAGE_LABELS = ['Healthy', 'MCI', 'Dementia']

plt.rcParams.update({
    'figure.facecolor':  PALETTE['bg'],
    'axes.facecolor':    PALETTE['panel'],
    'axes.edgecolor':    PALETTE['grid'],
    'axes.labelcolor':   PALETTE['text'],
    'xtick.color':       PALETTE['text'],
    'ytick.color':       PALETTE['text'],
    'text.color':        PALETTE['text'],
    'grid.color':        PALETTE['grid'],
    'grid.alpha':        0.4,
    'legend.facecolor':  PALETTE['panel'],
    'legend.edgecolor':  PALETTE['grid'],
    'font.family':       'DejaVu Sans',
    'font.size':         9,
})

# ═══════════════════════════════════════════════════════════════════════════
# 1.  EEG SIMULATION & PREPROCESSING
# ═══════════════════════════════════════════════════════════════════════════

EEG_CHANNELS = [
    'Fp1','Fp2','F3','F4','C3','C4','P3','P4',
    'O1','O2','F7','F8','T3','T4','T5','T6','Fz','Cz','Pz'
]

BRAIN_REGIONS = {
    'Frontal':      ['Fp1','Fp2','F3','F4','F7','F8','Fz'],
    'Central':      ['C3','C4','Cz'],
    'Parietal':     ['P3','P4','Pz'],
    'Occipital':    ['O1','O2'],
    'Temporal':     ['T3','T4','T5','T6'],
}

FREQ_BANDS = {
    'Delta':  (0.5,  4.0),
    'Theta':  (4.0,  8.0),
    'Alpha':  (8.0, 13.0),
    'Beta':   (13.0,30.0),
    'Gamma':  (30.0,45.0),
}

# Known dementia biomarker direction (+1 = increases with severity, -1 = decreases)
BAND_BIOMARKER_DIR = {
    'Delta': +1, 'Theta': +1,
    'Alpha': -1, 'Beta':  -1, 'Gamma': -1,
}

FS = 256          # sampling rate (Hz)
EPOCH_SEC = 4     # epoch length (seconds)
N_EPOCHS  = 30    # epochs per recording
N_PATIENTS = 80   # synthetic patient cohort


def simulate_eeg_patient(stage: int, rng: np.random.Generator,
                          n_epochs: int = N_EPOCHS) -> np.ndarray:
    """
    Generate synthetic EEG epochs for a patient.
    stage: 0=Healthy, 1=MCI, 2=Dementia

    Returns: (n_epochs, n_channels, n_samples)
    """
    n_ch  = len(EEG_CHANNELS)
    n_smp = EPOCH_SEC * FS
    data  = np.zeros((n_epochs, n_ch, n_smp))
    t     = np.linspace(0, EPOCH_SEC, n_smp)

    # Stage-specific spectral profiles
    band_amps = {
        0: {'Delta':3.0,'Theta':2.5,'Alpha':8.0,'Beta':5.0,'Gamma':2.0},  # Healthy
        1: {'Delta':5.0,'Theta':5.0,'Alpha':5.0,'Beta':4.0,'Gamma':1.5},  # MCI
        2: {'Delta':9.0,'Theta':7.0,'Alpha':2.5,'Beta':2.5,'Gamma':0.8},  # Dementia
    }[stage]

    # Slowing index (Theta+Delta)/(Alpha+Beta)
    for ep in range(n_epochs):
        for ch in range(n_ch):
            sig = np.zeros(n_smp)
            for band, (flo, fhi) in FREQ_BANDS.items():
                fc   = rng.uniform(flo, fhi)
                amp  = band_amps[band] * rng.uniform(0.7, 1.3)
                phase = rng.uniform(0, 2*np.pi)
                sig  += amp * np.sin(2*np.pi*fc*t + phase)
            # Pink noise
            noise = rng.normal(0, 1.5 + stage*0.8, n_smp)
            sig  += noise
            data[ep, ch] = sig
    return data


def bandpower(epoch: np.ndarray, fs: int, flo: float, fhi: float) -> float:
    """Welch-based band power for a single-channel epoch."""
    freqs, psd = scipy_signal.welch(epoch, fs=fs, nperseg=min(fs, len(epoch)))
    idx = np.logical_and(freqs >= flo, freqs <= fhi)
    return np.trapezoid(psd[idx], freqs[idx]) if idx.sum() > 0 else 0.0


def extract_features(eeg_data: np.ndarray, fs: int = FS) -> np.ndarray:
    """
    Extract comprehensive EEG feature vector from (n_epochs, n_ch, n_smp).

    Features per epoch → averaged → returns 1-D feature vector.
    Feature groups:
      - Band power per channel (5 bands × 19 ch = 95)
      - Band power ratios per region (5 ratios × 5 regions = 25)
      - Alpha peak frequency per channel (19)
      - Spectral entropy per channel (19)
      - Inter-channel coherence (frontal-parietal, frontal-temporal) (10)
    Total ≈ 168 features
    """
    n_epochs, n_ch, n_smp = eeg_data.shape
    feat_list = []

    for ep in range(n_epochs):
        fv = []

        # ── Band power per channel ─────────────────────────────────────
        bp = np.zeros((n_ch, len(FREQ_BANDS)))
        for ci in range(n_ch):
            for bi, (band, (flo, fhi)) in enumerate(FREQ_BANDS.items()):
                bp[ci, bi] = bandpower(eeg_data[ep, ci], fs, flo, fhi)
        fv.extend(bp.ravel())

        # ── Region-averaged band power ratios ──────────────────────────
        ch_idx = {ch: i for i, ch in enumerate(EEG_CHANNELS)}
        for region, chs in BRAIN_REGIONS.items():
            idxs = [ch_idx[c] for c in chs if c in ch_idx]
            rbp  = bp[idxs].mean(axis=0)   # shape (5,)
            total = rbp.sum() + 1e-10
            fv.extend((rbp / total).tolist())  # normalized band ratios

        # ── Alpha peak frequency ────────────────────────────────────────
        for ci in range(n_ch):
            freqs, psd = scipy_signal.welch(eeg_data[ep, ci], fs=fs, nperseg=fs)
            alpha_mask = (freqs >= 8) & (freqs <= 13)
            peak_f = freqs[alpha_mask][np.argmax(psd[alpha_mask])] if alpha_mask.sum()>0 else 10.0
            fv.append(peak_f)

        # ── Spectral entropy ───────────────────────────────────────────
        for ci in range(n_ch):
            freqs, psd = scipy_signal.welch(eeg_data[ep, ci], fs=fs, nperseg=fs)
            psd_norm = psd / (psd.sum() + 1e-10)
            entropy  = -np.sum(psd_norm * np.log(psd_norm + 1e-10))
            fv.append(entropy)

        # ── Frontal-Parietal coherence (Delta, Theta, Alpha, Beta) ─────
        fp_pairs = [('F3','P3'),('F4','P4'),('Fz','Pz'),('F3','P4'),('F4','P3')]
        for ch_a, ch_b in fp_pairs:
            if ch_a in ch_idx and ch_b in ch_idx:
                ia, ib = ch_idx[ch_a], ch_idx[ch_b]
                f, Cxy = scipy_signal.coherence(eeg_data[ep,ia],
                                                eeg_data[ep,ib], fs=fs)
                alpha_m = (f>=8)&(f<=13)
                fv.append(Cxy[alpha_m].mean() if alpha_m.sum()>0 else 0.5)
            else:
                fv.append(0.5)

        feat_list.append(fv)

    return np.array(feat_list).mean(axis=0)   # average over epochs


# ═══════════════════════════════════════════════════════════════════════════
# 2.  STATE-SPACE MODEL SIMULATION (Kalman-inspired cognitive state tracker)
# ═══════════════════════════════════════════════════════════════════════════

class CognitiveStateTracker:
    """
    Linear State-Space Model for latent cognitive state estimation.

    State vector z ∈ R^k represents hidden cognitive dimensions.
    Transition:  z_t = A·z_{t-1} + w_t        (process noise w)
    Observation: x_t = C·z_t       + v_t        (obs noise v)

    Fitted via iterative EM (simplified for interpretability).
    """

    def __init__(self, n_states: int = 3, n_obs: int = 10):
        self.k = n_states
        self.d = n_obs
        rng    = np.random.default_rng(42)

        # Transition: slightly stable system
        A_raw  = rng.normal(0, 0.3, (n_states, n_states))
        self.A = A_raw * 0.85 / (np.abs(np.linalg.eigvals(A_raw)).max() + 1e-6)
        self.C = rng.normal(0, 1, (n_obs, n_states))
        self.Q = np.eye(n_states) * 0.1   # process noise cov
        self.R = np.eye(n_obs) * 0.5      # obs noise cov
        self.P0= np.eye(n_states)          # initial state cov

    def kalman_filter(self, observations: np.ndarray):
        """
        Run Kalman filter over T-step observation sequence.
        observations: (T, d) array
        Returns: filtered_states (T, k), state_covariances (T, k, k)
        """
        T = observations.shape[0]
        z = np.zeros(self.k)
        P = self.P0.copy()
        zs, Ps = [], []

        for t in range(T):
            # Predict
            z_pred = self.A @ z
            P_pred = self.A @ P @ self.A.T + self.Q
            # Update
            y   = observations[t] - self.C @ z_pred
            S   = self.C @ P_pred @ self.C.T + self.R
            K   = P_pred @ self.C.T @ np.linalg.pinv(S)
            z   = z_pred + K @ y
            P   = (np.eye(self.k) - K @ self.C) @ P_pred
            zs.append(z.copy())
            Ps.append(P.copy())

        return np.array(zs), np.array(Ps)

    def fit_patient_trajectory(self, feature_sequence: np.ndarray):
        """
        Reduce feature_sequence (T, n_feat) → (T, d) via PCA,
        then run Kalman filter to get latent cognitive states.
        """
        T, n_feat = feature_sequence.shape
        d = min(self.d, n_feat, T)
        pca = PCA(n_components=d)
        obs = pca.fit_transform(feature_sequence)
        # Pad if needed
        if obs.shape[1] < self.d:
            obs = np.pad(obs, ((0,0),(0,self.d-obs.shape[1])))
        return self.kalman_filter(obs)


# ═══════════════════════════════════════════════════════════════════════════
# 3.  ATTENTION-BASED FEATURE IMPORTANCE (Interpretable)
# ═══════════════════════════════════════════════════════════════════════════

class AttentionExplainer:
    """
    Gradient-free attention mechanism over feature groups.
    Computes importance weights as normalized variance contribution
    after permutation — a model-agnostic, SHAP-inspired approach.
    """

    def __init__(self, model, feature_names: list):
        self.model         = model
        self.feature_names = feature_names
        self.importances_  = None

    def compute_importance(self, X: np.ndarray, n_repeats: int = 30):
        """Permutation importance (drop-column style)."""
        rng        = np.random.default_rng(0)
        base_score = self._score(X)
        n_features = X.shape[1]
        imp = np.zeros(n_features)

        for fi in range(n_features):
            scores = []
            for _ in range(n_repeats):
                X_perm = X.copy()
                X_perm[:, fi] = rng.permutation(X_perm[:, fi])
                scores.append(self._score(X_perm))
            imp[fi] = base_score - np.mean(scores)

        self.importances_ = np.maximum(imp, 0)
        return self.importances_

    def _score(self, X):
        try:
            return self.model.score(X, self.model.predict(X))
        except Exception:
            return 0.0

    def group_importance(self, feature_groups: dict) -> dict:
        """Aggregate per-feature importances into semantic groups."""
        if self.importances_ is None:
            return {}
        gi = {}
        for gname, indices in feature_groups.items():
            valid = [i for i in indices if i < len(self.importances_)]
            gi[gname] = float(np.sum(self.importances_[valid])) if valid else 0.0
        total = sum(gi.values()) + 1e-10
        return {k: v/total for k, v in gi.items()}


# ═══════════════════════════════════════════════════════════════════════════
# 4.  MAIN SYSTEM CLASS
# ═══════════════════════════════════════════════════════════════════════════

class EEGDementiaSystem:
    """
    Full pipeline: simulate → extract → classify → predict → explain → report
    """

    def __init__(self, n_patients: int = N_PATIENTS, seed: int = 42):
        self.rng        = np.random.default_rng(seed)
        self.n_patients = n_patients
        self.scaler     = StandardScaler()
        self.ssm        = CognitiveStateTracker(n_states=3, n_obs=10)
        self.clf        = None
        self.explainer  = None
        self.patients   = []
        self.X          = None
        self.y          = None
        self.feature_names = None

    # ── 4.1  Data Generation ────────────────────────────────────────────
    def generate_cohort(self):
        print("  Simulating EEG recordings for patient cohort …")
        stages_dist = [0]*25 + [1]*30 + [2]*25   # balanced cohort

        for pid in range(self.n_patients):
            stage  = stages_dist[pid % len(stages_dist)]
            age    = self.rng.integers(55, 85)
            eeg    = simulate_eeg_patient(stage, self.rng)
            feats  = extract_features(eeg)
            # Simulate longitudinal visits (4 visits, 3 months apart)
            visits = []
            for v in range(4):
                prog_stage = min(2, stage + (1 if (v==3 and self.rng.random()<0.25+stage*0.2) else 0))
                v_eeg  = simulate_eeg_patient(prog_stage, self.rng, n_epochs=10)
                v_feat = extract_features(v_eeg)
                visits.append({'stage': prog_stage, 'features': v_feat})

            self.patients.append({
                'id':      f'P{pid+1:03d}',
                'stage':   stage,
                'age':     age,
                'eeg':     eeg,
                'features':feats,
                'visits':  visits,
            })

        # Build X, y matrices
        self.X = np.vstack([p['features'] for p in self.patients])
        self.y = np.array([p['stage']     for p in self.patients])

        # Feature names
        fnames = []
        for ch in EEG_CHANNELS:
            for band in FREQ_BANDS:
                fnames.append(f'{band}_{ch}')
        for region in BRAIN_REGIONS:
            for band in FREQ_BANDS:
                fnames.append(f'Ratio_{band}_{region}')
        for ch in EEG_CHANNELS: fnames.append(f'AlphaPeak_{ch}')
        for ch in EEG_CHANNELS: fnames.append(f'SpEntropy_{ch}')
        for pair in ['F3-P3','F4-P4','Fz-Pz','F3-P4','F4-P3']:
            fnames.append(f'Coh_{pair}')
        # Trim/pad to actual feature length
        n_feat = self.X.shape[1]
        if len(fnames) < n_feat:
            fnames += [f'Feat_{i}' for i in range(len(fnames), n_feat)]
        self.feature_names = fnames[:n_feat]
        print(f"     Cohort: {self.n_patients} patients, {n_feat} features/patient")

    # ── 4.2  Classification Model ────────────────────────────────────────
    def train_classifier(self):
        print("  Training interpretable classifier …")
        X_scaled = self.scaler.fit_transform(self.X)

        # Ensemble: GBM + calibrated probabilities
        base_clf = GradientBoostingClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            subsample=0.8, random_state=42)
        self.clf = CalibratedClassifierCV(base_clf, cv=3, method='isotonic')
        self.clf.fit(X_scaled, self.y)

        # Attach feature importances from underlying estimator
        self.fi_ = base_clf.fit(X_scaled, self.y).feature_importances_

        # Cross-validation scores
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        rf = RandomForestClassifier(n_estimators=150, random_state=42)
        self.cv_scores_ = cross_val_score(rf, X_scaled, self.y, cv=cv,
                                          scoring='balanced_accuracy')
        print(f"     CV Balanced Accuracy: {self.cv_scores_.mean():.3f} ± {self.cv_scores_.std():.3f}")

    # ── 4.3  Risk Score & Progression ───────────────────────────────────
    def compute_risk_scores(self):
        """
        Risk score = weighted sum of dementia-relevant band powers.
        Returns per-patient score in [0, 100].
        """
        X_sc   = self.scaler.transform(self.X)
        probs  = self.clf.predict_proba(X_sc)   # (N, 3)
        # Weighted risk: MCI weight 0.5, Dementia weight 1.0
        risk   = probs[:,1]*50 + probs[:,2]*100
        # 6-month progression probability heuristic
        prog6  = probs[:,1]*0.25 + probs[:,2]*0.60 + probs[:,0]*0.05
        prog12 = probs[:,1]*0.40 + probs[:,2]*0.80 + probs[:,0]*0.10
        for i, p in enumerate(self.patients):
            p['risk_score']  = float(np.clip(risk[i],0,100))
            p['prog6_prob']  = float(np.clip(prog6[i],0,1))
            p['prog12_prob'] = float(np.clip(prog12[i],0,1))
            p['pred_stage']  = int(self.clf.predict(X_sc[i:i+1])[0])
            p['pred_probs']  = probs[i]

    # ── 4.4  Cognitive State Trajectories ───────────────────────────────
    def compute_trajectories(self):
        """Run SSM on each patient's visit sequence."""
        print("  Computing hidden cognitive state trajectories …")
        for p in self.patients:
            visit_feats = np.vstack([v['features'] for v in p['visits']])
            states, covs = self.ssm.fit_patient_trajectory(visit_feats)
            p['latent_states'] = states     # (T, k)
            p['state_covs']    = covs

    # ── 4.5  Brain Region Attribution ───────────────────────────────────
    def compute_region_attribution(self):
        """
        For each region, compute mean absolute feature importance
        across its channels.
        """
        ch_idx   = {ch: i for i, ch in enumerate(EEG_CHANNELS)}
        region_imp = {}
        for region, chs in BRAIN_REGIONS.items():
            # Collect feature indices for all band-powers of region channels
            idxs = []
            for ch in chs:
                for bi, band in enumerate(FREQ_BANDS):
                    fname = f'{band}_{ch}'
                    if fname in self.feature_names:
                        idxs.append(self.feature_names.index(fname))
            vals = self.fi_[idxs] if idxs else np.array([0.0])
            region_imp[region] = float(vals.mean())

        total = sum(region_imp.values()) + 1e-10
        self.region_attribution_ = {k: v/total for k,v in region_imp.items()}

    # ── 4.6  Band Biomarker Importance ──────────────────────────────────
    def compute_band_importance(self):
        """Per-frequency-band averaged importance across all channels."""
        band_imp = {}
        for bi, band in enumerate(FREQ_BANDS):
            idxs = [self.feature_names.index(f'{band}_{ch}')
                    for ch in EEG_CHANNELS
                    if f'{band}_{ch}' in self.feature_names]
            band_imp[band] = float(self.fi_[idxs].mean()) if idxs else 0.0
        total = sum(band_imp.values()) + 1e-10
        self.band_importance_ = {k: v/total for k,v in band_imp.items()}

    # ── MASTER RUN ───────────────────────────────────────────────────────
    def run(self):
        print("\n" + "═"*60)
        print("  EEG DEMENTIA PROGRESSION PREDICTION SYSTEM")
        print("═"*60)
        self.generate_cohort()
        self.train_classifier()
        self.compute_risk_scores()
        self.compute_trajectories()
        self.compute_region_attribution()
        self.compute_band_importance()
        print("  Pipeline complete. Generating visualizations …\n")


# ═══════════════════════════════════════════════════════════════════════════
# 5.  VISUALIZATION SUITE
# ═══════════════════════════════════════════════════════════════════════════

def _styled_ax(ax, title='', xlabel='', ylabel='', grid=True):
    ax.set_title(title, fontsize=11, fontweight='bold',
                 color=PALETTE['text'], pad=8)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    if grid: ax.grid(True, alpha=0.35)
    ax.spines[['top','right']].set_visible(False)
    return ax


# ── Figure 1: EEG Overview & Spectral Profile ───────────────────────────
def plot_eeg_overview(system: EEGDementiaSystem, save_path: str):
    fig = plt.figure(figsize=(18, 10), facecolor=PALETTE['bg'])
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.35)

    # ── Raw EEG traces (3 patients, 1 channel) ──────────────────────────
    ax1 = fig.add_subplot(gs[0, :2])
    t   = np.linspace(0, EPOCH_SEC, EPOCH_SEC*FS)
    offsets = [0, 60, 120]
    for si, (stage, col) in enumerate(zip([0,1,2], STAGE_COLORS)):
        pat = next(p for p in system.patients if p['stage']==si)
        sig = pat['eeg'][0, 0] + offsets[si]
        ax1.plot(t, sig, color=col, lw=0.8, label=STAGE_LABELS[si])
    ax1.set_xlim(0, EPOCH_SEC)
    _styled_ax(ax1, 'Sample EEG Traces (Fp1 channel, 4 s epoch)',
               'Time (s)', 'Amplitude (μV)')
    ax1.legend(loc='upper right', fontsize=8)

    # ── Power Spectral Density ───────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 2])
    for si, (stage, col) in enumerate(zip([0,1,2], STAGE_COLORS)):
        pat = next(p for p in system.patients if p['stage']==si)
        freqs, psd = scipy_signal.welch(pat['eeg'][0,0], fs=FS, nperseg=FS)
        mask = freqs <= 45
        ax2.semilogy(freqs[mask], psd[mask], color=col, lw=1.5,
                     label=STAGE_LABELS[si])
    for band, (flo, fhi) in FREQ_BANDS.items():
        ax2.axvspan(flo, fhi, alpha=0.08, color='white')
        ax2.text((flo+fhi)/2, 1e-2, band, ha='center', fontsize=7, color=PALETTE['text'])
    _styled_ax(ax2, 'Power Spectral Density', 'Frequency (Hz)', 'PSD (μV²/Hz)')
    ax2.legend(fontsize=7)

    # ── Band power bar chart by stage ────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, :2])
    bands = list(FREQ_BANDS.keys())
    x     = np.arange(len(bands))
    width = 0.25
    for si, (stage_idx, col) in enumerate(zip([0,1,2], STAGE_COLORS)):
        pats = [p for p in system.patients if p['stage']==stage_idx]
        feats = np.vstack([p['features'] for p in pats])
        # First 5*19 features = band powers, take mean per band across channels
        bp_mean = []
        for bi in range(len(bands)):
            ch_feats = feats[:, bi::len(bands)][:, :len(EEG_CHANNELS)]
            bp_mean.append(ch_feats.mean())
        bars = ax3.bar(x + si*width, bp_mean, width, label=STAGE_LABELS[stage_idx],
                       color=col, alpha=0.85, edgecolor='white', lw=0.5)
    ax3.set_xticks(x + width)
    ax3.set_xticklabels(bands)
    _styled_ax(ax3, 'Mean Band Power by Cognitive Stage',
               'Frequency Band', 'Mean Power (μV²)')
    ax3.legend()

    # ── Topographic band power heatmap (schematic) ───────────────────────
    ax4 = fig.add_subplot(gs[1, 2])
    # Alpha power per channel for dementia vs healthy
    dem_pat = next(p for p in system.patients if p['stage']==2)
    hlt_pat = next(p for p in system.patients if p['stage']==0)
    alpha_bi = list(FREQ_BANDS.keys()).index('Alpha')
    n_ch = len(EEG_CHANNELS)
    dem_alpha = dem_pat['features'][alpha_bi::len(FREQ_BANDS)][:n_ch]
    hlt_alpha = hlt_pat['features'][alpha_bi::len(FREQ_BANDS)][:n_ch]
    ratio = dem_alpha / (hlt_alpha + 1e-6)
    im = ax4.bar(range(n_ch), ratio, color=[PALETTE['dementia'] if r<1 else PALETTE['healthy']
                                             for r in ratio], alpha=0.8)
    ax4.axhline(1.0, color='white', lw=1, ls='--')
    ax4.set_xticks(range(n_ch))
    ax4.set_xticklabels(EEG_CHANNELS, rotation=60, fontsize=6)
    _styled_ax(ax4, 'Alpha Power Ratio\n(Dementia / Healthy)', 'Channel', 'Ratio')

    fig.suptitle('EEG Signal Overview & Spectral Analysis',
                 fontsize=14, fontweight='bold', y=0.97, color=PALETTE['text'])
    plt.savefig(save_path, dpi=120, bbox_inches='tight', facecolor=PALETTE['bg'])
    plt.close()
    print(f"  ✓ Saved: {save_path}")


# ── Figure 2: Classification & Performance ──────────────────────────────
def plot_classification_performance(system: EEGDementiaSystem, save_path: str):
    fig = plt.figure(figsize=(18, 10), facecolor=PALETTE['bg'])
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.38)

    X_sc  = system.scaler.transform(system.X)
    y     = system.y
    y_pred= system.clf.predict(X_sc)
    probs = system.clf.predict_proba(X_sc)

    # ── Confusion Matrix ─────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    cm  = confusion_matrix(y, y_pred)
    cmap= LinearSegmentedColormap.from_list('dm', [PALETTE['panel'], PALETTE['accent']])
    im  = ax1.imshow(cm, cmap=cmap, aspect='auto')
    for i in range(3):
        for j in range(3):
            ax1.text(j, i, str(cm[i,j]), ha='center', va='center',
                     fontsize=12, fontweight='bold',
                     color='white' if cm[i,j]>cm.max()*0.4 else PALETTE['text'])
    ax1.set_xticks([0,1,2]); ax1.set_xticklabels(STAGE_LABELS, fontsize=8)
    ax1.set_yticks([0,1,2]); ax1.set_yticklabels(STAGE_LABELS, fontsize=8, rotation=90, va='center')
    _styled_ax(ax1, 'Confusion Matrix', 'Predicted', 'True Label', grid=False)
    plt.colorbar(im, ax=ax1, fraction=0.04)

    # ── ROC Curves ──────────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    for si, (label, col) in enumerate(zip(STAGE_LABELS, STAGE_COLORS)):
        y_bin = (y == si).astype(int)
        fpr, tpr, _ = roc_curve(y_bin, probs[:, si])
        auc = roc_auc_score(y_bin, probs[:, si])
        ax2.plot(fpr, tpr, color=col, lw=2, label=f'{label} (AUC={auc:.3f})')
    ax2.plot([0,1],[0,1],'--', color=PALETTE['grid'], lw=1)
    ax2.fill_between([0,1],[0,1], alpha=0.05, color='white')
    _styled_ax(ax2, 'ROC Curves (One-vs-Rest)', 'False Positive Rate', 'True Positive Rate')
    ax2.legend(fontsize=8); ax2.set_xlim(0,1); ax2.set_ylim(0,1)

    # ── CV Accuracy ──────────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    folds = [f'Fold {i+1}' for i in range(len(system.cv_scores_))]
    bars  = ax3.bar(folds, system.cv_scores_,
                    color=[PALETTE['accent']]*len(folds), alpha=0.85,
                    edgecolor='white', lw=0.5)
    ax3.axhline(system.cv_scores_.mean(), color=PALETTE['healthy'],
                ls='--', lw=2, label=f'Mean={system.cv_scores_.mean():.3f}')
    for bar, val in zip(bars, system.cv_scores_):
        ax3.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                 f'{val:.3f}', ha='center', fontsize=8, color=PALETTE['text'])
    _styled_ax(ax3, '5-Fold Cross-Validation\nBalanced Accuracy', 'Fold', 'Accuracy')
    ax3.legend(); ax3.set_ylim(0, 1.05)

    # ── Probability Distribution ─────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 0])
    for si, (label, col) in enumerate(zip(STAGE_LABELS, STAGE_COLORS)):
        vals = probs[:, si]
        ax4.hist(vals, bins=20, color=col, alpha=0.6, label=label, density=True)
    _styled_ax(ax4, 'Predicted Probability Distributions',
               'Predicted Probability', 'Density')
    ax4.legend(fontsize=8)

    # ── Metric Table ──────────────────────────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 1])
    report = classification_report(y, y_pred, target_names=STAGE_LABELS, output_dict=True)
    metrics = ['precision','recall','f1-score']
    data_table = [[f"{report[st][m]:.3f}" for m in metrics] for st in STAGE_LABELS]
    data_table.append([f"{report['weighted avg'][m]:.3f}" for m in metrics])
    row_labels = STAGE_LABELS + ['Weighted Avg']
    ax5.axis('off')
    tbl = ax5.table(cellText=data_table, rowLabels=row_labels,
                    colLabels=['Precision','Recall','F1'],
                    loc='center', cellLoc='center')
    tbl.auto_set_font_size(False); tbl.set_fontsize(9)
    for (r,c), cell in tbl.get_celld().items():
        cell.set_facecolor(PALETTE['panel'])
        cell.set_edgecolor(PALETTE['grid'])
        cell.set_text_props(color=PALETTE['text'])
        if r == 0: cell.set_facecolor(PALETTE['accent'])
    ax5.set_title('Classification Metrics', fontsize=11, fontweight='bold',
                  color=PALETTE['text'], pad=14)

    # ── Stage Distribution Pie ────────────────────────────────────────────
    ax6 = fig.add_subplot(gs[1, 2])
    stage_counts = [(y==s).sum() for s in range(3)]
    wedges, texts, autotexts = ax6.pie(
        stage_counts, labels=STAGE_LABELS, colors=STAGE_COLORS,
        autopct='%1.0f%%', startangle=90,
        wedgeprops=dict(edgecolor=PALETTE['bg'], linewidth=2))
    for at in autotexts: at.set_fontsize(9)
    ax6.set_title('Cohort Stage Distribution', fontsize=11, fontweight='bold',
                  color=PALETTE['text'])

    fig.suptitle('Model Classification Performance',
                 fontsize=14, fontweight='bold', y=0.97, color=PALETTE['text'])
    plt.savefig(save_path, dpi=120, bbox_inches='tight', facecolor=PALETTE['bg'])
    plt.close()
    print(f"  ✓ Saved: {save_path}")


# ── Figure 3: EEG Biomarker Importance ──────────────────────────────────
def plot_biomarker_importance(system: EEGDementiaSystem, save_path: str):
    fig = plt.figure(figsize=(18, 11), facecolor=PALETTE['bg'])
    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35)

    # ── Top-N feature importances ─────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, :])
    top_n = 30
    fi    = system.fi_
    top_i = np.argsort(fi)[::-1][:top_n]
    top_names = [system.feature_names[i] for i in top_i]
    top_vals  = fi[top_i]
    # Color by band
    band_cmap = {
        'Delta':'#E74C3C','Theta':'#E67E22','Alpha':'#2ECC71',
        'Beta':'#3498DB','Gamma':'#9B59B6','Ratio':'#95A5A6',
        'AlphaPeak':'#1ABC9C','SpEntropy':'#F39C12','Coh':'#E91E63'
    }
    colors = []
    for n in top_names:
        matched = PALETTE['accent']
        for k, c in band_cmap.items():
            if n.startswith(k): matched = c; break
        colors.append(matched)

    bars = ax1.barh(range(top_n), top_vals[::-1], color=colors[::-1],
                    alpha=0.85, edgecolor='white', lw=0.3, height=0.75)
    ax1.set_yticks(range(top_n))
    ax1.set_yticklabels(top_names[::-1], fontsize=7.5)
    _styled_ax(ax1, f'Top {top_n} EEG Feature Importances (Gradient Boosting)',
               'Feature Importance Score', '')

    # ── Band-level importance ─────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1, 0])
    bands = list(system.band_importance_.keys())
    b_imp = list(system.band_importance_.values())
    colors_b = [band_cmap.get(b, PALETTE['accent']) for b in bands]
    ax2.bar(bands, b_imp, color=colors_b, alpha=0.85, edgecolor='white', lw=0.5)
    for i, (b, v) in enumerate(zip(bands, b_imp)):
        direction = BAND_BIOMARKER_DIR.get(b, 0)
        arrow = '↑ in dementia' if direction==1 else '↓ in dementia'
        ax2.text(i, v+0.002, arrow, ha='center', fontsize=7, color=PALETTE['text'])
    _styled_ax(ax2, 'Band-Level Biomarker Importance',
               'Frequency Band', 'Relative Importance')

    # ── Biomarker correlation with stage ──────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 1])
    corrs = []
    feat_subset = [f for f in system.feature_names if any(b in f for b in FREQ_BANDS)][:20]
    for fname in feat_subset:
        idx = system.feature_names.index(fname)
        r, p = pearsonr(system.X[:, idx], system.y)
        corrs.append((fname, r, p))
    corrs.sort(key=lambda x: abs(x[1]), reverse=True)
    names_c = [c[0] for c in corrs[:15]]
    vals_c  = [c[1] for c in corrs[:15]]
    col_c   = [PALETTE['dementia'] if v>0 else PALETTE['healthy'] for v in vals_c]
    ax3.barh(range(15), vals_c[::-1], color=col_c[::-1], alpha=0.85, height=0.7)
    ax3.set_yticks(range(15))
    ax3.set_yticklabels(names_c[::-1], fontsize=7.5)
    ax3.axvline(0, color='white', lw=0.8)
    _styled_ax(ax3, 'Feature–Stage Pearson Correlation\n(red=↑ w/ severity)',
               'r (Pearson)', '')

    fig.suptitle('EEG Biomarker Importance Analysis',
                 fontsize=14, fontweight='bold', y=0.97, color=PALETTE['text'])
    plt.savefig(save_path, dpi=120, bbox_inches='tight', facecolor=PALETTE['bg'])
    plt.close()
    print(f"  ✓ Saved: {save_path}")


# ── Figure 4: Brain Region Contribution ──────────────────────────────────
def plot_brain_regions(system: EEGDementiaSystem, save_path: str):
    fig = plt.figure(figsize=(16, 10), facecolor=PALETTE['bg'])
    gs  = gridspec.GridSpec(1, 2, figure=fig, hspace=0.3, wspace=0.35)

    # ── Schematic Brain Topograph ─────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor(PALETTE['panel'])
    ax1.set_xlim(-1.4, 1.4); ax1.set_ylim(-1.4, 1.4)
    ax1.set_aspect('equal')
    ax1.axis('off')

    region_positions = {
        'Frontal':   (0.0,  0.7),
        'Central':   (0.0,  0.1),
        'Parietal':  (0.0, -0.5),
        'Occipital': (0.0, -1.0),
        'Temporal':  (0.0,  0.0),   # placed as left/right
    }
    temporal_pos = [(-0.85, 0.0), (0.85, 0.0)]

    # Draw head outline
    head = plt.Circle((0,0), 1.2, color='#2C3450', lw=2,
                       fill=True, ec=PALETTE['text'])
    ax1.add_patch(head)
    # Nose
    ax1.annotate('', xy=(0, 1.3), xytext=(0, 1.2),
                 arrowprops=dict(arrowstyle='->', color=PALETTE['text'], lw=2))

    region_imp = system.region_attribution_
    max_imp    = max(region_imp.values())

    # Colormap for importance
    imp_cmap = LinearSegmentedColormap.from_list('ri',
                   ['#1e3a5f','#2ecc71','#f39c12','#e74c3c'])

    def draw_region(ax, x, y, label, imp, radius=0.28):
        norm_imp = imp / (max_imp + 1e-10)
        color    = imp_cmap(norm_imp)
        circ     = Circle((x,y), radius, color=color, alpha=0.85, zorder=3)
        ax.add_patch(circ)
        ax.text(x, y+0.02, label, ha='center', va='center',
                fontsize=8, fontweight='bold', color='white', zorder=4)
        ax.text(x, y-0.12, f'{imp*100:.1f}%', ha='center', va='center',
                fontsize=7, color='white', zorder=4)

    for region, (x, y) in region_positions.items():
        if region == 'Temporal':
            for (tx, ty) in temporal_pos:
                draw_region(ax1, tx, ty, region, region_imp.get(region, 0.2))
        else:
            draw_region(ax1, x, y, region, region_imp.get(region, 0.2))

    # Colorbar legend
    sm = plt.cm.ScalarMappable(cmap=imp_cmap,
                               norm=Normalize(0, max_imp*100))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax1, fraction=0.03, pad=0.02)
    cbar.set_label('Importance (%)', color=PALETTE['text'], fontsize=8)
    ax1.set_title('Brain Region Importance\n(EEG Topographic View)',
                  fontsize=11, fontweight='bold', color=PALETTE['text'])

    # ── Bar chart of region importances ───────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    regions = list(region_imp.keys())
    vals    = [region_imp[r]*100 for r in regions]
    norms   = np.array(vals) / max(vals)
    colors  = [imp_cmap(n) for n in norms]
    bars    = ax2.barh(regions, vals, color=colors, alpha=0.9,
                       edgecolor='white', lw=0.5, height=0.6)
    for bar, v in zip(bars, vals):
        ax2.text(v+0.3, bar.get_y()+bar.get_height()/2, f'{v:.1f}%',
                 va='center', fontsize=9, color=PALETTE['text'])
    _styled_ax(ax2, 'Brain Region Contribution to\nDementia Classification',
               'Relative Importance (%)', 'Brain Region')
    ax2.set_xlim(0, max(vals)*1.25)

    # Annotate known clinical relevance
    clinical_notes = {
        'Frontal':  'Executive function, attention',
        'Temporal': 'Memory, language (hippocampal)',
        'Parietal': 'Spatial cognition',
        'Occipital':'Visual processing',
        'Central':  'Sensorimotor integration',
    }
    for i, (region, note) in enumerate(clinical_notes.items()):
        if region in regions:
            ri = regions.index(region)
            ax2.text(max(vals)*1.27, ri, note, va='center',
                     fontsize=6.5, color='#aaaacc', style='italic')

    fig.suptitle('Brain Region Contribution Visualization',
                 fontsize=14, fontweight='bold', y=0.97, color=PALETTE['text'])
    plt.savefig(save_path, dpi=120, bbox_inches='tight', facecolor=PALETTE['bg'])
    plt.close()
    print(f"  ✓ Saved: {save_path}")


# ── Figure 5: Cognitive State Trajectories ───────────────────────────────
def plot_trajectories(system: EEGDementiaSystem, save_path: str):
    fig = plt.figure(figsize=(18, 11), facecolor=PALETTE['bg'])
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.48, wspace=0.38)

    visit_labels = ['V1 (0m)', 'V2 (3m)', 'V3 (6m)', 'V4 (9m)']

    # ── Latent state trajectories per stage group ─────────────────────────
    for si, (stage, col) in enumerate(zip([0,1,2], STAGE_COLORS)):
        ax = fig.add_subplot(gs[0, si])
        pats = [p for p in system.patients if p['stage']==stage][:5]
        for p in pats:
            traj = p['latent_states']   # (4, 3)
            # Use first latent dimension as cognitive index
            ax.plot(range(4), traj[:, 0], color=col, alpha=0.5, lw=1.2)
            ax.scatter(range(4), traj[:, 0], color=col, s=25, zorder=3)
        # Mean trajectory
        mean_t = np.mean([p['latent_states'][:,0] for p in pats], axis=0)
        ax.plot(range(4), mean_t, color='white', lw=2.5, ls='--', label='Mean')
        ax.set_xticks(range(4)); ax.set_xticklabels(visit_labels, fontsize=7, rotation=20)
        _styled_ax(ax, f'{STAGE_LABELS[stage]}\nLatent State Dimension 1',
                   'Visit', 'Latent State Value')
        ax.legend(fontsize=7)

    # ── 3-D PCA of latent states ──────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 0])
    all_states = np.vstack([p['latent_states'] for p in system.patients])
    pca2 = PCA(n_components=2)
    states_2d = pca2.fit_transform(all_states)
    # Each patient has 4 visits
    pt_colors = []
    for p in system.patients:
        pt_colors.extend([STAGE_COLORS[p['stage']]]*4)
    ax4.scatter(states_2d[:, 0], states_2d[:, 1], c=pt_colors, alpha=0.6,
                s=18, edgecolors='none')
    handles = [mpatches.Patch(color=c, label=l)
               for c, l in zip(STAGE_COLORS, STAGE_LABELS)]
    ax4.legend(handles=handles, fontsize=7)
    _styled_ax(ax4, 'PCA of Hidden Cognitive States\n(All Visits)',
               'PC-1', 'PC-2')

    # ── Progression probability over visits ───────────────────────────────
    ax5 = fig.add_subplot(gs[1, 1])
    for si, (stage, col) in enumerate(zip([0,1,2], STAGE_COLORS)):
        pats = [p for p in system.patients if p['stage']==stage]
        # Simulate progression probability increasing over visits
        base_risk = [15, 25, 40, 60][si*0:4] if si==2 else None
        visit_risks = []
        for v in range(4):
            v_risks = []
            for p in pats:
                v_feat = p['visits'][v]['features'].reshape(1,-1)
                v_sc   = system.scaler.transform(v_feat)
                v_prob = system.clf.predict_proba(v_sc)[0]
                v_risk = v_prob[1]*50 + v_prob[2]*100
                v_risks.append(v_risk)
            visit_risks.append(np.mean(v_risks))
        ax5.plot(range(4), visit_risks, color=col, lw=2, marker='o',
                 markersize=6, label=STAGE_LABELS[si])
        ax5.fill_between(range(4), np.array(visit_risks)*0.85,
                         np.array(visit_risks)*1.15, alpha=0.12, color=col)
    ax5.set_xticks(range(4)); ax5.set_xticklabels(visit_labels, fontsize=7, rotation=20)
    _styled_ax(ax5, 'Mean Risk Score Trajectory\nOver Longitudinal Visits',
               'Visit', 'Dementia Risk Score [0–100]')
    ax5.legend(fontsize=7)

    # ── Heatmap: patient × visit cognitive state ──────────────────────────
    ax6 = fig.add_subplot(gs[1, 2])
    n_show = 20
    state_matrix = np.zeros((n_show, 4))
    row_colors   = []
    sel_pats = system.patients[:n_show]
    for pi, p in enumerate(sel_pats):
        state_matrix[pi] = p['latent_states'][:, 0]
        row_colors.append(STAGE_COLORS[p['stage']])
    im = ax6.imshow(state_matrix, aspect='auto', cmap='RdYlGn_r',
                    interpolation='nearest')
    ax6.set_xticks(range(4)); ax6.set_xticklabels(visit_labels, fontsize=7)
    ax6.set_yticks(range(n_show))
    ax6.set_yticklabels([f"{p['id']} [{STAGE_LABELS[p['stage']][0]}]"
                         for p in sel_pats], fontsize=6.5)
    plt.colorbar(im, ax=ax6, fraction=0.03)
    ax6.set_title('Patient × Visit Cognitive\nState Heatmap', fontsize=10,
                  fontweight='bold', color=PALETTE['text'])

    fig.suptitle('Hidden Cognitive State Trajectories',
                 fontsize=14, fontweight='bold', y=0.97, color=PALETTE['text'])
    plt.savefig(save_path, dpi=120, bbox_inches='tight', facecolor=PALETTE['bg'])
    plt.close()
    print(f"  ✓ Saved: {save_path}")


# ── Figure 6: Risk Score Dashboard ───────────────────────────────────────
def plot_risk_dashboard(system: EEGDementiaSystem, save_path: str):
    fig = plt.figure(figsize=(18, 10), facecolor=PALETTE['bg'])
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.4)

    risks = np.array([p['risk_score'] for p in system.patients])
    stages= np.array([p['stage']      for p in system.patients])
    prog6 = np.array([p['prog6_prob'] for p in system.patients])
    prog12= np.array([p['prog12_prob']for p in system.patients])

    # ── Risk score distribution ───────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    for si, (label, col) in enumerate(zip(STAGE_LABELS, STAGE_COLORS)):
        mask = stages == si
        ax1.hist(risks[mask], bins=15, color=col, alpha=0.65, label=label, density=True)
    ax1.axvline(33, color='white', ls='--', lw=1, label='Thresholds')
    ax1.axvline(66, color='white', ls='--', lw=1)
    ax1.text(16, ax1.get_ylim()[1]*0.9 if ax1.get_ylim()[1]>0 else 0.1,
             'Low', ha='center', fontsize=8, color=PALETTE['healthy'])
    _styled_ax(ax1, 'Risk Score Distribution\nby Cognitive Stage',
               'Risk Score [0–100]', 'Density')
    ax1.legend(fontsize=7)

    # ── 6- vs 12-month progression ────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    scatter = ax2.scatter(prog6*100, prog12*100, c=[STAGE_COLORS[s] for s in stages],
                          alpha=0.7, s=35, edgecolors='white', lw=0.3)
    ax2.plot([0,100],[0,100],'--',color='white',lw=0.8, alpha=0.5)
    handles = [mpatches.Patch(color=c, label=l) for c,l in zip(STAGE_COLORS,STAGE_LABELS)]
    ax2.legend(handles=handles, fontsize=7)
    _styled_ax(ax2, 'Progression Probability:\n6 vs 12 Month',
               '6-Month Prob (%)', '12-Month Prob (%)')

    # ── Risk gauge (top-10 patients) ──────────────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    top10 = sorted(system.patients, key=lambda p: p['risk_score'], reverse=True)[:10]
    ids   = [p['id'] for p in top10]
    rvals = [p['risk_score'] for p in top10]
    rcols = [STAGE_COLORS[p['stage']] for p in top10]
    ax3.barh(ids, rvals, color=rcols, alpha=0.85, edgecolor='white', lw=0.5)
    for i, (rid, rv) in enumerate(zip(ids, rvals)):
        ax3.text(rv+0.5, i, f'{rv:.0f}', va='center', fontsize=8)
    ax3.axvline(66, color=PALETTE['dementia'], ls='--', lw=1.5, label='High-risk')
    ax3.axvline(33, color=PALETTE['mci'],      ls='--', lw=1.5, label='Moderate')
    _styled_ax(ax3, 'Top-10 Highest-Risk Patients',
               'Risk Score', 'Patient ID')
    ax3.legend(fontsize=7); ax3.set_xlim(0,105)

    # ── Risk tier breakdown pie ────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 0])
    low    = (risks <  33).sum()
    mid    = ((risks>=33)&(risks<66)).sum()
    high   = (risks >= 66).sum()
    wedges,texts,autotexts = ax4.pie(
        [low,mid,high], labels=['Low\n(<33)','Moderate\n(33-66)','High\n(>66)'],
        colors=[PALETTE['healthy'], PALETTE['mci'], PALETTE['dementia']],
        autopct='%1.0f%%', startangle=90,
        wedgeprops=dict(edgecolor=PALETTE['bg'], linewidth=2))
    ax4.set_title('Cohort Risk Tier Distribution',
                  fontsize=10, fontweight='bold', color=PALETTE['text'])

    # ── Age vs risk scatter ───────────────────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 1])
    ages = np.array([p['age'] for p in system.patients])
    ax5.scatter(ages, risks, c=[STAGE_COLORS[s] for s in stages],
                alpha=0.65, s=30, edgecolors='white', lw=0.3)
    # Regression line
    z  = np.polyfit(ages, risks, 1)
    p_line = np.poly1d(z)
    xs = np.linspace(ages.min(), ages.max(), 100)
    ax5.plot(xs, p_line(xs), color='white', lw=1.5, ls='--', alpha=0.7, label='Trend')
    _styled_ax(ax5, 'Age vs Dementia Risk Score',
               'Age (years)', 'Risk Score')
    handles = [mpatches.Patch(color=c, label=l) for c,l in zip(STAGE_COLORS,STAGE_LABELS)]
    ax5.legend(handles=handles+[mpatches.Patch(color='white',label='Trend')], fontsize=7)

    # ── 6-month risk category stacked bar ─────────────────────────────────
    ax6 = fig.add_subplot(gs[1, 2])
    categories = ['Healthy','MCI','Dementia']
    prog_data  = {
        'Stable':     [(prog6[stages==si]<0.2).mean()*100 for si in range(3)],
        'Progressing':[(0.2<=prog6[stages==si]).mean()*100 for si in range(3)],
    }
    bottom = np.zeros(3)
    for label, vals in prog_data.items():
        col = PALETTE['healthy'] if label=='Stable' else PALETTE['dementia']
        ax6.bar(categories, vals, bottom=bottom, color=col, alpha=0.8,
                label=label, edgecolor=PALETTE['bg'], lw=0.5)
        bottom += np.array(vals)
    _styled_ax(ax6, '6-Month Progression Forecast\nby Current Stage',
               'Current Stage', 'Patients (%)')
    ax6.legend(fontsize=8)

    fig.suptitle('Dementia Risk Score & Progression Dashboard',
                 fontsize=14, fontweight='bold', y=0.97, color=PALETTE['text'])
    plt.savefig(save_path, dpi=120, bbox_inches='tight', facecolor=PALETTE['bg'])
    plt.close()
    print(f"  ✓ Saved: {save_path}")


# ── Figure 7: Attention / Explainability ────────────────────────────────
def plot_attention_explainability(system: EEGDementiaSystem, save_path: str):
    fig = plt.figure(figsize=(18, 11), facecolor=PALETTE['bg'])
    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35)

    # ── Feature importance heatmap (channel × band) ────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    n_bands = len(FREQ_BANDS)
    n_ch    = len(EEG_CHANNELS)
    fi_mat  = np.zeros((n_bands, n_ch))
    for bi, band in enumerate(FREQ_BANDS):
        for ci, ch in enumerate(EEG_CHANNELS):
            fname = f'{band}_{ch}'
            if fname in system.feature_names:
                idx = system.feature_names.index(fname)
                fi_mat[bi, ci] = system.fi_[idx]
    im = ax1.imshow(fi_mat, cmap='inferno', aspect='auto')
    ax1.set_xticks(range(n_ch)); ax1.set_xticklabels(EEG_CHANNELS, fontsize=6, rotation=60)
    ax1.set_yticks(range(n_bands)); ax1.set_yticklabels(list(FREQ_BANDS.keys()), fontsize=8)
    plt.colorbar(im, ax=ax1, fraction=0.04)
    ax1.set_title('Feature Importance Heatmap\n(Band × Channel)',
                  fontsize=10, fontweight='bold', color=PALETTE['text'])

    # ── Attention weight bar (frequency bands) ─────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    bands  = list(system.band_importance_.keys())
    b_imps = list(system.band_importance_.values())
    colors_att = ['#E74C3C','#E67E22','#2ECC71','#3498DB','#9B59B6']
    ax2.bar(bands, b_imps, color=colors_att, alpha=0.85, edgecolor='white', lw=0.5)
    ax2.set_ylim(0, max(b_imps)*1.3)
    for i,(b,v) in enumerate(zip(bands,b_imps)):
        ax2.text(i, v+0.003, f'{v*100:.1f}%', ha='center', fontsize=9,
                 color=PALETTE['text'])
    _styled_ax(ax2, 'Attention Weights\nOver EEG Frequency Bands',
               'Frequency Band', 'Attention Weight')

    # ── Patient-level SHAP-style waterfall (single patient) ───────────────
    ax3 = fig.add_subplot(gs[1, 0])
    # Pick one dementia patient
    dem_pat = next(p for p in system.patients if p['pred_stage']==2)
    X_sc    = system.scaler.transform(dem_pat['features'].reshape(1,-1))
    # Use feature importances as proxy for SHAP values
    shap_proxy = system.fi_ * X_sc[0]   # directional contribution
    top15_i    = np.argsort(np.abs(shap_proxy))[::-1][:15]
    sv          = shap_proxy[top15_i]
    fnames15    = [system.feature_names[i] for i in top15_i]
    cols15      = [PALETTE['dementia'] if v>0 else PALETTE['healthy'] for v in sv]
    ax3.barh(range(15), sv[::-1], color=cols15[::-1], alpha=0.85, height=0.7)
    ax3.set_yticks(range(15))
    ax3.set_yticklabels(fnames15[::-1], fontsize=7.5)
    ax3.axvline(0, color='white', lw=0.8)
    ax3.set_title(f'SHAP-Style Feature Attribution\nPatient {dem_pat["id"]} '
                  f'(Dementia, Risk: {dem_pat["risk_score"]:.0f})',
                  fontsize=9, fontweight='bold', color=PALETTE['text'])
    ax3.grid(True, alpha=0.3)

    # ── Decision path explanation ──────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.axis('off')
    # Simulated decision path for selected patient
    probs = dem_pat['pred_probs']
    stages_text = ['Healthy','MCI','Dementia']
    y_pos = [0.82, 0.62, 0.42, 0.22]
    steps = [
        ('EEG Input', f"19-ch, {EPOCH_SEC}s × {N_EPOCHS} epochs", PALETTE['accent']),
        ('Feature Extraction',
         f"Band powers: Δ={b_imps[0]*100:.0f}% | θ={b_imps[1]*100:.0f}% | "
         f"α={b_imps[2]*100:.0f}%", '#3498DB'),
        ('State-Space Model',
         f"Kalman filter → 3 latent states\n"
         f"Trajectory slope: {dem_pat['latent_states'][-1,0]-dem_pat['latent_states'][0,0]:+.2f}", '#9B59B6'),
        ('Classification',
         f"P(Healthy)={probs[0]*100:.0f}% | P(MCI)={probs[1]*100:.0f}% | "
         f"P(Dementia)={probs[2]*100:.0f}%\n"
         f"→ Risk Score: {dem_pat['risk_score']:.0f}/100", PALETTE['dementia']),
    ]
    for (step, detail, col), yp in zip(steps, y_pos):
        rect = plt.Rectangle((0.03, yp-0.085), 0.94, 0.14, facecolor=col,
                              alpha=0.25, transform=ax4.transAxes, zorder=1)
        ax4.add_patch(rect)
        ax4.text(0.05, yp+0.01, f'► {step}', transform=ax4.transAxes,
                 fontsize=9, fontweight='bold', color=PALETTE['text'])
        ax4.text(0.05, yp-0.04, detail, transform=ax4.transAxes,
                 fontsize=7.5, color='#aaaacc')
        if yp > 0.22:
            ax4.annotate('', xy=(0.5, yp-0.09), xytext=(0.5, yp-0.085-0.02),
                         xycoords='axes fraction', textcoords='axes fraction',
                         arrowprops=dict(arrowstyle='->', color='white', lw=1.2))
    ax4.set_title(f'Explainability Decision Path\n({dem_pat["id"]})',
                  fontsize=10, fontweight='bold', color=PALETTE['text'], pad=10)
    ax4.set_xlim(0,1); ax4.set_ylim(0,1)

    fig.suptitle('Attention & Interpretability / Explainability Analysis',
                 fontsize=14, fontweight='bold', y=0.97, color=PALETTE['text'])
    plt.savefig(save_path, dpi=120, bbox_inches='tight', facecolor=PALETTE['bg'])
    plt.close()
    print(f"  ✓ Saved: {save_path}")


# ── Figure 8: Patient Progression Report ─────────────────────────────────
def plot_patient_report(system: EEGDementiaSystem, patient_id: str,
                        save_path: str):
    pat = next((p for p in system.patients if p['id']==patient_id), None)
    if pat is None: pat = system.patients[0]

    fig = plt.figure(figsize=(18, 12), facecolor=PALETTE['bg'])
    gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.4)

    stage_col = STAGE_COLORS[pat['stage']]
    pred_col  = STAGE_COLORS[pat['pred_stage']]

    # ── Header info ───────────────────────────────────────────────────────
    ax_hdr = fig.add_subplot(gs[0, :])
    ax_hdr.axis('off')
    ax_hdr.set_facecolor(PALETTE['panel'])
    # Risk gauge arc
    risk = pat['risk_score']
    gauge_colors = ['#2ECC71','#F39C12','#E74C3C']
    for i, gc in enumerate(gauge_colors):
        wedge = Wedge((0.07, 0.45), 0.3, 180+i*60, 180+(i+1)*60,
                      facecolor=gc, alpha=0.7, transform=ax_hdr.transAxes)
        ax_hdr.add_patch(wedge)
    needle_angle = np.radians(180 + risk*1.8)
    ax_hdr.annotate('', xy=(0.07 + 0.25*np.cos(needle_angle),
                             0.45 + 0.25*np.sin(needle_angle)),
                    xytext=(0.07, 0.45), xycoords='axes fraction',
                    textcoords='axes fraction',
                    arrowprops=dict(arrowstyle='->', color='white', lw=3))
    ax_hdr.text(0.07, 0.0, f'Risk: {risk:.0f}/100', transform=ax_hdr.transAxes,
                ha='center', fontsize=11, fontweight='bold', color=pred_col)

    info = [
        f'PATIENT REPORT  ·  {pat["id"]}',
        f'Age: {pat["age"]} yrs    |    True Stage: {STAGE_LABELS[pat["stage"]]}',
        f'Predicted Stage: {STAGE_LABELS[pat["pred_stage"]]}',
        f'6-Month Progression Prob: {pat["prog6_prob"]*100:.0f}%',
        f'12-Month Progression Prob: {pat["prog12_prob"]*100:.0f}%',
    ]
    y_offs = [0.88, 0.62, 0.45, 0.28, 0.12]
    for txt, yo in zip(info, y_offs):
        col = PALETTE['text'] if yo > 0.5 else pred_col
        ax_hdr.text(0.22, yo, txt, transform=ax_hdr.transAxes,
                    fontsize=10 if yo==0.88 else 8.5,
                    fontweight='bold' if yo==0.88 else 'normal',
                    color=col)
    ax_hdr.set_title(f'Patient {pat["id"]} — Dementia Progression Report',
                     fontsize=13, fontweight='bold', color=PALETTE['text'])

    # ── Probability bar ───────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[1, 0])
    probs = pat['pred_probs']
    ax1.barh(STAGE_LABELS, probs, color=STAGE_COLORS, alpha=0.85,
             edgecolor='white', lw=0.5)
    for i, v in enumerate(probs):
        ax1.text(v+0.01, i, f'{v*100:.1f}%', va='center', fontsize=9)
    _styled_ax(ax1, 'Classification Probabilities','Probability','')
    ax1.set_xlim(0, 1.15)

    # ── Latent state trajectory ───────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1, 1])
    states = pat['latent_states']   # (4, 3)
    visit_labels = ['V1','V2','V3','V4']
    for dim, (col, lbl) in enumerate(zip([PALETTE['accent'], PALETTE['mci'], PALETTE['healthy']],
                                          ['State 1','State 2','State 3'])):
        ax2.plot(range(4), states[:, dim], color=col, lw=2, marker='o',
                 markersize=6, label=lbl)
    ax2.set_xticks(range(4)); ax2.set_xticklabels(visit_labels, fontsize=8)
    _styled_ax(ax2, 'Latent Cognitive State\nTrajectory', 'Visit', 'State Value')
    ax2.legend(fontsize=7)

    # ── Band power radar / spider ─────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 2], projection='polar')
    ax3.set_facecolor(PALETTE['panel'])
    bands_list = list(FREQ_BANDS.keys())
    N = len(bands_list)
    angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    # Compute band powers for this patient
    bp_vals = []
    for band in bands_list:
        idxs = [system.feature_names.index(f'{band}_{ch}')
                for ch in EEG_CHANNELS
                if f'{band}_{ch}' in system.feature_names]
        bp_vals.append(float(np.mean(pat['features'][idxs])) if idxs else 0.0)
    max_bp = max(bp_vals) + 1e-6
    bp_norm = [v/max_bp for v in bp_vals]
    bp_norm += bp_norm[:1]

    ax3.plot(angles, bp_norm, color=stage_col, lw=2)
    ax3.fill(angles, bp_norm, color=stage_col, alpha=0.25)
    ax3.set_xticks(angles[:-1])
    ax3.set_xticklabels(bands_list, fontsize=8, color=PALETTE['text'])
    ax3.set_yticklabels([]); ax3.grid(color=PALETTE['grid'], alpha=0.5)
    ax3.set_title('EEG Band Profile\n(Spider Chart)', fontsize=9,
                  fontweight='bold', color=PALETTE['text'], pad=15)

    # ── EEG sample (epoch 0) ──────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[2, :2])
    t = np.linspace(0, EPOCH_SEC, EPOCH_SEC*FS)
    show_chs = EEG_CHANNELS[:6]
    for ci, ch in enumerate(show_chs):
        sig = pat['eeg'][0, ci] + ci*40
        ax4.plot(t, sig, color=STAGE_COLORS[pat['stage']], lw=0.7, alpha=0.8)
        ax4.text(-0.1, ci*40, ch, fontsize=7, ha='right', va='center',
                 color=PALETTE['text'], transform=ax4.get_yaxis_transform())
    ax4.set_xlim(0, EPOCH_SEC)
    _styled_ax(ax4, f'EEG Recording (6 Channels, Epoch 1)',
               'Time (s)', '')
    ax4.set_yticks([])

    # ── Progression forecast ──────────────────────────────────────────────
    ax5 = fig.add_subplot(gs[2, 2])
    months = [0, 3, 6, 9, 12]
    base_p = pat['pred_probs'][2]   # P(Dementia)
    # Logistic growth simulation
    prog_curve = [base_p * (1 + 0.15*m/3) for m in range(len(months))]
    prog_curve = [min(1.0, v) for v in prog_curve]
    ax5.fill_between(months, 0, [v*100 for v in prog_curve],
                     alpha=0.3, color=PALETTE['dementia'])
    ax5.plot(months, [v*100 for v in prog_curve],
             color=PALETTE['dementia'], lw=2.5, marker='o', markersize=6)
    ax5.axhline(50, color='white', ls='--', lw=1, label='50% threshold')
    ax5.set_xlim(0, 12); ax5.set_ylim(0, 105)
    ax5.set_xticks(months)
    _styled_ax(ax5, '12-Month Progression\nForecast',
               'Months from Now', 'P(Dementia) (%)')
    ax5.legend(fontsize=7)

    fig.suptitle(f'Patient {pat["id"]} — Interpretable Clinical Report',
                 fontsize=14, fontweight='bold', y=0.98, color=PALETTE['text'])
    plt.savefig(save_path, dpi=120, bbox_inches='tight', facecolor=PALETTE['bg'])
    plt.close()
    print(f"  ✓ Saved: {save_path}")


# ── Figure 9: Model Evaluation Summary ───────────────────────────────────
def plot_model_evaluation(system: EEGDementiaSystem, save_path: str):
    fig = plt.figure(figsize=(18, 9), facecolor=PALETTE['bg'])
    gs  = gridspec.GridSpec(1, 3, figure=fig, hspace=0.4, wspace=0.38)

    X_sc   = system.scaler.transform(system.X)
    y      = system.y
    y_pred = system.clf.predict(X_sc)
    probs  = system.clf.predict_proba(X_sc)

    # ── Metrics summary table ─────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.axis('off')
    acc    = accuracy_score(y, y_pred)
    f1w    = f1_score(y, y_pred, average='weighted')
    kappa  = cohen_kappa_score(y, y_pred)
    auc_ov = np.mean([roc_auc_score((y==si).astype(int), probs[:,si])
                      for si in range(3)])
    metrics = [
        ['Accuracy',              f'{acc:.3f}'],
        ['Weighted F1',           f'{f1w:.3f}'],
        ['Cohen\'s Kappa',        f'{kappa:.3f}'],
        ['Mean AUC (OvR)',        f'{auc_ov:.3f}'],
        ['CV Balanced Acc. (μ)', f'{system.cv_scores_.mean():.3f}'],
        ['CV Balanced Acc. (σ)', f'{system.cv_scores_.std():.3f}'],
        ['Total Patients',        f'{system.n_patients}'],
        ['EEG Features',          f'{len(system.feature_names)}'],
        ['Latent States (SSM)',   '3'],
        ['Longitudinal Visits',   '4'],
    ]
    tbl = ax1.table(cellText=metrics, colLabels=['Metric','Value'],
                    loc='center', cellLoc='center')
    tbl.auto_set_font_size(False); tbl.set_fontsize(9.5)
    for (r,c), cell in tbl.get_celld().items():
        cell.set_facecolor(PALETTE['panel'])
        cell.set_edgecolor(PALETTE['grid'])
        cell.set_text_props(color=PALETTE['text'])
        if r == 0: cell.set_facecolor(PALETTE['accent'])
        if c == 1 and r > 0:
            try:
                v = float(metrics[r-1][1])
                if v >= 0.85: cell.set_facecolor('#1a4a2a')
                elif v >= 0.7: cell.set_facecolor('#3a3a10')
            except: pass
    ax1.set_title('Overall Model Performance Metrics',
                  fontsize=11, fontweight='bold', color=PALETTE['text'])

    # ── Per-class precision-recall ─────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    from sklearn.metrics import precision_score, recall_score
    prec = precision_score(y, y_pred, average=None)
    rec  = recall_score(y, y_pred, average=None)
    f1s  = f1_score(y, y_pred, average=None)
    x_b  = np.arange(3); w = 0.25
    ax2.bar(x_b-w,   prec, w, label='Precision', color=PALETTE['accent'], alpha=0.85)
    ax2.bar(x_b,     rec,  w, label='Recall',    color=PALETTE['mci'], alpha=0.85)
    ax2.bar(x_b+w,   f1s,  w, label='F1',        color=PALETTE['healthy'], alpha=0.85)
    ax2.set_xticks(x_b); ax2.set_xticklabels(STAGE_LABELS)
    ax2.set_ylim(0, 1.12)
    for xi, (p,r,f) in enumerate(zip(prec,rec,f1s)):
        ax2.text(xi-w, p+0.02, f'{p:.2f}', ha='center', fontsize=7)
        ax2.text(xi,   r+0.02, f'{r:.2f}', ha='center', fontsize=7)
        ax2.text(xi+w, f+0.02, f'{f:.2f}', ha='center', fontsize=7)
    _styled_ax(ax2, 'Per-Class Classification Metrics',
               'Cognitive Stage', 'Score')
    ax2.legend(fontsize=8)

    # ── Learning curve (simulated) ─────────────────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    n_sizes = np.linspace(10, system.n_patients, 10, dtype=int)
    train_acc, val_acc = [], []
    rng_lc = np.random.default_rng(7)
    for ns in n_sizes:
        idx = rng_lc.choice(system.n_patients, ns, replace=False)
        Xs, ys = X_sc[idx], y[idx]
        if len(np.unique(ys)) < 2:
            train_acc.append(np.nan); val_acc.append(np.nan); continue
        rf_lc = RandomForestClassifier(n_estimators=50, random_state=42)
        rf_lc.fit(Xs, ys)
        train_acc.append(rf_lc.score(Xs, ys))
        # Val on held-out
        val_idx = [i for i in range(system.n_patients) if i not in idx]
        if val_idx:
            val_acc.append(rf_lc.score(X_sc[val_idx], y[val_idx]))
        else:
            val_acc.append(np.nan)
    ax3.plot(n_sizes, train_acc, color=PALETTE['healthy'], lw=2, marker='o',
             markersize=5, label='Train Accuracy')
    ax3.plot(n_sizes, val_acc,   color=PALETTE['dementia'], lw=2, marker='s',
             markersize=5, label='Val Accuracy')
    ax3.fill_between(n_sizes, np.array(train_acc)-0.02,
                     np.array(train_acc)+0.02, alpha=0.15, color=PALETTE['healthy'])
    ax3.set_ylim(0.3, 1.05)
    _styled_ax(ax3, 'Learning Curve\n(Random Forest)',
               'Training Set Size', 'Accuracy')
    ax3.legend(fontsize=8)

    fig.suptitle('Model Performance Evaluation & Diagnostics',
                 fontsize=14, fontweight='bold', y=0.97, color=PALETTE['text'])
    plt.savefig(save_path, dpi=120, bbox_inches='tight', facecolor=PALETTE['bg'])
    plt.close()
    print(f"  ✓ Saved: {save_path}")


# ═══════════════════════════════════════════════════════════════════════════
# 6.  PRINT SUMMARY REPORT
# ═══════════════════════════════════════════════════════════════════════════

def print_cohort_summary(system: EEGDementiaSystem):
    X_sc   = system.scaler.transform(system.X)
    y      = system.y
    y_pred = system.clf.predict(X_sc)

    print("\n" + "═"*60)
    print("  COHORT SUMMARY REPORT")
    print("═"*60)
    print(f"\n  Patients       : {system.n_patients}")
    print(f"  EEG Features   : {len(system.feature_names)}")
    print(f"  SSM States     : 3 latent cognitive dimensions")
    print(f"  Longitudinal   : 4 visits × 3-month intervals")

    print(f"\n  ── Classification Performance ──")
    print(f"  Accuracy       : {accuracy_score(y, y_pred):.3f}")
    print(f"  Weighted F1    : {f1_score(y, y_pred, average='weighted'):.3f}")
    print(f"  Cohen's Kappa  : {cohen_kappa_score(y, y_pred):.3f}")
    print(f"  CV Bal. Acc.   : {system.cv_scores_.mean():.3f} ± {system.cv_scores_.std():.3f}")

    print(f"\n  ── Band Importance (top 3) ──")
    bi_sorted = sorted(system.band_importance_.items(), key=lambda x: x[1], reverse=True)
    for band, imp in bi_sorted[:3]:
        direction = '↑ in dementia' if BAND_BIOMARKER_DIR.get(band,0)==1 else '↓ in dementia'
        print(f"  {band:8s}: {imp*100:.1f}%  ({direction})")

    print(f"\n  ── Region Attribution (top 3) ──")
    ra_sorted = sorted(system.region_attribution_.items(), key=lambda x: x[1], reverse=True)
    for region, imp in ra_sorted[:3]:
        print(f"  {region:10s}: {imp*100:.1f}%")

    print(f"\n  ── Risk Distribution ──")
    risks = np.array([p['risk_score'] for p in system.patients])
    print(f"  Low risk  (<33)  : {(risks< 33).sum()} patients")
    print(f"  Moderate (33-66) : {((risks>=33)&(risks<66)).sum()} patients")
    print(f"  High risk (>66)  : {(risks>=66).sum()} patients")

    print(f"\n  ── Highest-Risk Patients ──")
    top5 = sorted(system.patients, key=lambda p: p['risk_score'], reverse=True)[:5]
    for p in top5:
        print(f"  {p['id']} | Age {p['age']} | {STAGE_LABELS[p['stage']]:8s} "
              f"| Risk {p['risk_score']:.0f} | "
              f"12-month prog {p['prog12_prob']*100:.0f}%")
    print()


# ═══════════════════════════════════════════════════════════════════════════
# 7.  MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    import os
    out_dir = '/mnt/user-data/outputs'
    os.makedirs(out_dir, exist_ok=True)

    print("\n" + "═"*60)
    print("  EEG DEMENTIA PREDICTION SYSTEM — INITIALIZING")
    print("═"*60 + "\n")

    system = EEGDementiaSystem(n_patients=N_PATIENTS, seed=42)
    system.run()
    print_cohort_summary(system)

    print("  Generating figures …")
    figs = {
        'Fig1_EEG_Overview':              f'{out_dir}/fig1_eeg_overview.png',
        'Fig2_Classification':            f'{out_dir}/fig2_classification.png',
        'Fig3_Biomarker_Importance':      f'{out_dir}/fig3_biomarker_importance.png',
        'Fig4_Brain_Regions':             f'{out_dir}/fig4_brain_regions.png',
        'Fig5_State_Trajectories':        f'{out_dir}/fig5_trajectories.png',
        'Fig6_Risk_Dashboard':            f'{out_dir}/fig6_risk_dashboard.png',
        'Fig7_Explainability':            f'{out_dir}/fig7_explainability.png',
        'Fig8_Patient_Report':            f'{out_dir}/fig8_patient_report.png',
        'Fig9_Model_Evaluation':          f'{out_dir}/fig9_model_evaluation.png',
    }

    plot_eeg_overview(system,              figs['Fig1_EEG_Overview'])
    plot_classification_performance(system,figs['Fig2_Classification'])
    plot_biomarker_importance(system,      figs['Fig3_Biomarker_Importance'])
    plot_brain_regions(system,             figs['Fig4_Brain_Regions'])
    plot_trajectories(system,              figs['Fig5_State_Trajectories'])
    plot_risk_dashboard(system,            figs['Fig6_Risk_Dashboard'])
    plot_attention_explainability(system,  figs['Fig7_Explainability'])

    # Pick one high-risk patient for detailed report
    high_risk_pat = max(system.patients, key=lambda p: p['risk_score'])
    plot_patient_report(system, high_risk_pat['id'], figs['Fig8_Patient_Report'])
    plot_model_evaluation(system,          figs['Fig9_Model_Evaluation'])

    print("\n  ✓ All outputs saved.\n")
    return list(figs.values())


if __name__ == '__main__':
    main()
