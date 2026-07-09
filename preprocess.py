import ast
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mne
import numpy as np

import utils

mne.set_log_level("WARNING")

INPUT_DIR = Path(r"D:\Yuval\ANPHY_sleep_data")
PREPROCESSED_DIR = Path(r"D:\Yuval\ANPHY_sleep_labeling\Preprocessed")

NOTCH = 60
BAND_PASS = [0.5, 35]

TARGET_SFREQ = 250
ICA_N_COMPONENTS = 20
CORRELATION_THRESHOLD = 0.4
K_NEAREST_CHANNELS = 5  # neighbours per channel for bad-channel feature computation
SELECT_BAD_ICS = True # If false, it just creates the ICA, else if asks to select the bad ones

START_PATIENT_ID = 17  # Patient ID (e.g. 5 for "EPCTL05") to start from, inclusive. If None, processes all patients.


def _find_nearest_channels(ch_names: list[str], k: int) -> np.ndarray:
    """
    Return an (n_channels, k) array of neighbour indices using 10-10 montage positions.
    Channels absent from the montage fall back to index-adjacent neighbours.
    """
    montage = mne.channels.make_standard_montage('standard_1020')
    pos_lookup = {name.upper(): np.array(pos)
                  for name, pos in montage.get_positions()['ch_pos'].items()}

    n = len(ch_names)
    k = min(k, n - 1)

    positions = np.full((n, 3), np.nan)
    for i, ch in enumerate(ch_names):
        p = pos_lookup.get(ch.upper())
        if p is not None:
            positions[i] = p

    neighbours = np.zeros((n, k), dtype=int)
    for i in range(n):
        if not np.isnan(positions[i]).any():
            dists = np.full(n, np.inf)
            for j in range(n):
                if i != j and not np.isnan(positions[j]).any():
                    dists[j] = np.linalg.norm(positions[i] - positions[j])
        else:
            dists = np.array([abs(i - j) if j != i else np.inf for j in range(n)],
                             dtype=float)
        neighbours[i] = np.argsort(dists)[:k]

    return neighbours


def compute_bad_channel_features(raw: mne.io.BaseRaw, k: int) -> tuple[np.ndarray, list[str]]:
    """
    Compute three detection features per EEG channel:
      - variance
      - standard deviation
      - mean Pearson correlation to the k nearest neighbours (10-10 montage)
    Returns (features array [n_channels x 3], channel name list).
    """
    eeg_picks = mne.pick_types(raw.info, eeg=True, eog=False, emg=False, ecg=False)
    ch_names = [raw.ch_names[i] for i in eeg_picks]
    data = raw.get_data(picks=eeg_picks)          # (n_channels, n_times)

    neighbours = _find_nearest_channels(ch_names, k)

    variances = np.var(data, axis=1)
    stds = np.std(data, axis=1)

    n_channels = len(ch_names)
    print(f"    Computing pairwise correlations for {n_channels} channels...")
    mean_corrs = np.zeros(n_channels)
    for i in range(n_channels):
        corrs = []
        for j in neighbours[i]:
            r = np.corrcoef(data[i], data[j])[0, 1]
            if not np.isnan(r):
                corrs.append(r)
        mean_corrs[i] = float(np.mean(corrs)) if corrs else 0.0

    features = np.column_stack([variances, stds, mean_corrs])
    return features, ch_names


def plot_bad_channel_detection(
    raw: mne.io.BaseRaw,
    features: np.ndarray,
    ch_names: list[str],
    out_dir: Path,
    file_name: str,
) -> None:
    """
    Save a two-panel PNG:
      Top   — filtered EEG traces (first 30 s, butterfly-offset per channel)
      Bottom — heatmap: channels (Y) × [variance, std, mean_corr_k_nearest] (X)
    """
    eeg_picks = mne.pick_types(raw.info, eeg=True, eog=False, emg=False, ecg=False)
    data = raw.get_data(picks=eeg_picks)
    sfreq = raw.info['sfreq']
    n_plot = min(int(30 * sfreq), data.shape[1])
    times = raw.times[:n_plot]

    n_ch = len(ch_names)
    fig, axes = plt.subplots(2, 1, figsize=(18, max(10, n_ch * 0.25 + 6)))

    # --- Top: EEG traces ---
    ax = axes[0]
    offset_scale = np.std(data[:, :n_plot]) * 4
    for i in range(n_ch):
        offset = (n_ch - 1 - i) * offset_scale
        ax.plot(times, data[i, :n_plot] + offset, lw=0.35, color='k')
    ax.set_yticks([(n_ch - 1 - i) * offset_scale for i in range(n_ch)])
    ax.set_yticklabels(ch_names, fontsize=max(4, min(7, 150 // n_ch)))
    ax.set_xlabel('Time (s)')
    ax.set_xlim(times[0], times[-1])
    ax.set_title('Filtered EEG — first 30 s')

    # --- Bottom: feature heatmap (z-scored per column) ---
    ax2 = axes[1]
    feat_norm = (features - features.mean(axis=0)) / (features.std(axis=0) + 1e-12)
    im = ax2.imshow(feat_norm, aspect='auto', cmap='RdYlGn', interpolation='nearest')
    col_labels = ['Variance', 'Std Dev', f'Mean Corr ({K_NEAREST_CHANNELS} nearest)']
    ax2.set_xticks(range(len(col_labels)))
    ax2.set_xticklabels(col_labels, fontsize=9)
    ax2.set_yticks(range(n_ch))
    ax2.set_yticklabels(ch_names, fontsize=max(4, min(7, 150 // n_ch)))
    ax2.set_title('Bad-channel detection features (z-scored per feature)')
    plt.colorbar(im, ax=ax2, fraction=0.02, pad=0.04, label='z-score')

    fig.tight_layout()
    fig_path = out_dir / f"{file_name}_bad_channel_detection.png"
    fig.savefig(str(fig_path), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Bad-channel detection figure saved: {fig_path}")


def set_channel_types(raw: mne.io.BaseRaw) -> None:
    """Assign EOG/EMG/ECG types based on channel name patterns (EDF files type everything as EEG by default)."""
    mapping = {}
    for ch in raw.ch_names:
        ch_upper = ch.upper()
        if 'EOG' in ch_upper:
            mapping[ch] = 'eog'
        elif 'EMG' in ch_upper:
            mapping[ch] = 'emg'
        elif 'ECG' in ch_upper or 'EKG' in ch_upper:
            mapping[ch] = 'ecg'
    if mapping:
        raw.set_channel_types(mapping)


_POS_POSITIONS_CACHE: dict[str, np.ndarray] | None = None


def _get_pos_positions() -> dict[str, np.ndarray]:
    """Lazily load and cache the co-registered .pos channel positions (see temp.py)."""
    global _POS_POSITIONS_CACHE
    if _POS_POSITIONS_CACHE is None:
        _POS_POSITIONS_CACHE = utils.load_pos_positions(utils.POS_FILE)
        print(f"  Loaded {len(_POS_POSITIONS_CACHE)} channel positions from {utils.POS_FILE.name}.")
    return _POS_POSITIONS_CACHE


def ensure_montage(raw: mne.io.BaseRaw) -> None:
    """If raw has no valid montage yet, build one from the .pos co-registered positions
    (using temp.py's parsing/matching logic) and attach it in place."""
    utils.clean_channel_names(raw)

    montage = raw.get_montage()
    if montage is not None:
        ch_pos = montage.get_positions()['ch_pos']
        if ch_pos and not any(np.isnan(v).any() for v in ch_pos.values()):
            print("  Montage already present — skipping montage creation.")
            return
        print("  Existing montage has missing positions — rebuilding.")
        raw.set_montage(None)

    positions = _get_pos_positions()
    ch_pos = {}
    matched, unmatched = [], []
    for ch in raw.ch_names:
        xyz = positions.get(utils._normalize(ch))
        if xyz is not None:
            ch_pos[ch] = xyz
            matched.append(ch)
        else:
            unmatched.append(ch)

    if not ch_pos:
        raise ValueError("No channels matched the .pos file — cannot build montage.")

    print(f"  No montage found — building one from .pos positions. "
          f"Matched {len(matched)} channels; {len(unmatched)} without position: {unmatched}")
    montage = mne.channels.make_dig_montage(ch_pos=ch_pos, coord_frame="head")
    raw.set_montage(montage, on_missing="ignore")


def plot_ic_artifact_detail(
    ica: mne.preprocessing.ICA,
    raw: mne.io.BaseRaw,
    ic_sources: np.ndarray,
    ic_idx: int,
    ch_name: str,
    score: float,
    out_dir: Path,
    file_name: str,
) -> None:
    """
    Save a diagnostic PNG for one (IC, non-EEG channel) pair whose correlation
    crossed CORRELATION_THRESHOLD:
      - PSD of the IC (log-log, with a fitted 1/f slope) — "spectral slope"
      - Topomap of the IC
      - Raw channel trace stacked above the IC source trace (first 30 s)
    """
    sfreq = raw.info['sfreq']
    n_plot = min(int(30 * sfreq), raw.n_times)
    times = raw.times[:n_plot]

    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.2, 0.8, 0.8])
    ax_psd = fig.add_subplot(gs[0, 0])
    ax_topo = fig.add_subplot(gs[0, 1])
    ax_raw = fig.add_subplot(gs[1, :])
    ax_ic = fig.add_subplot(gs[2, :], sharex=ax_raw)

    # --- Spectral slope: PSD of the IC time series in log-log space ---
    psds, freqs = mne.time_frequency.psd_array_welch(
        ic_sources[ic_idx][np.newaxis, :], sfreq=sfreq,
        fmin=0.5, fmax=min(BAND_PASS[1], sfreq / 2 - 1), verbose=False,
    )
    psd = psds[0]
    valid = (freqs > 0) & (psd > 0)
    slope, intercept = np.polyfit(np.log10(freqs[valid]), np.log10(psd[valid]), 1)
    ax_psd.loglog(freqs, psd, color='tab:blue', lw=1)
    ax_psd.loglog(freqs[valid], 10 ** (intercept + slope * np.log10(freqs[valid])),
                  color='k', ls='--', lw=1, label=f'slope = {slope:.2f}')
    ax_psd.set_xlabel('Frequency (Hz)')
    ax_psd.set_ylabel('PSD')
    ax_psd.set_title('Spectral slope')
    ax_psd.legend(loc='upper right', fontsize=8)

    # --- Topomap of the IC ---
    topo_fig = ica.plot_components(picks=[ic_idx], show=False)
    if isinstance(topo_fig, list):
        topo_fig = topo_fig[0]
    topo_fig.canvas.draw()
    topo_img = np.asarray(topo_fig.canvas.buffer_rgba())
    plt.close(topo_fig)
    ax_topo.imshow(topo_img)
    ax_topo.axis('off')
    ax_topo.set_title(f'IC{ic_idx:03d} topomap')

    # --- Raw channel (top) vs IC source (bottom), first 30 s ---
    raw_data = raw.get_data(picks=[ch_name])[0]
    ax_raw.plot(times, raw_data[:n_plot], color='tab:blue', lw=0.6)
    ax_raw.set_ylabel(ch_name)
    ax_raw.set_title(f'Raw channel: {ch_name}')
    plt.setp(ax_raw.get_xticklabels(), visible=False)

    ax_ic.plot(times, ic_sources[ic_idx][:n_plot], color='tab:red', lw=0.6)
    ax_ic.set_ylabel(f'IC{ic_idx:03d}')
    ax_ic.set_xlabel('Time (s)')
    ax_ic.set_xlim(times[0], times[-1])

    fig.suptitle(
        f'IC{ic_idx:03d} vs {ch_name} — |r| = {abs(score):.2f} '
        f'(threshold {CORRELATION_THRESHOLD})',
        fontsize=13,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig_path = out_dir / f"{file_name}_IC{ic_idx:03d}_vs_{ch_name}_detail.png"
    fig.savefig(str(fig_path), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  IC artifact detail figure saved: {fig_path}")


def run_ica(raw: mne.io.BaseRaw, out_dir: Path, file_name: str) -> None:
    """
    Fit ICA on EEG channels only, identify artifact components correlated with
    non-EEG channels (EOG, ECG, EMG), and save diagnostic plots to out_dir/ICA_plots
    for manual evaluation. Then prompts for a list of ICs to exclude, applies ICA
    to raw in-place (rebuilding the signal), and saves the result to
    out_dir/{file_name}_after_ica.fif.
    """
    eeg_picks = mne.pick_types(raw.info, eeg=True, eog=False, emg=False, ecg=False)
    if len(eeg_picks) < 2:
        print("  Too few EEG channels for ICA — skipping.")
        return

    ica_path = out_dir / f"{file_name}-ica.fif"
    if ica_path.exists():
        print(f"  Loading ICA from {ica_path}")
        ica = mne.preprocessing.read_ica(str(ica_path))
        before = list(ica.ch_names)
        utils.sync_ica_channel_names(ica, save_path=ica_path)
        if ica.ch_names != before:
            print(f"  Synced stale '-Ref' channel name(s) in cached ICA: {ica_path.name}")
    else:
        n_components = min(len(eeg_picks) - 1, ICA_N_COMPONENTS)
        ica = mne.preprocessing.ICA(n_components=n_components, random_state=42, max_iter='auto')
        print(f"  Fitting ICA ({n_components} components on {len(eeg_picks)} EEG channels)...")
        ica.fit(raw, picks=eeg_picks)
        ica.save(str(ica_path), overwrite=False)
        print(f"  ICA fitted and saved to {ica_path}")

    # comp_idx -> list of artifact type strings
    artifact_components: dict[int, list[str]] = {}

    # --- EOG: use MNE built-in method ---
    eog_chs = mne.pick_types(raw.info, eog=True)
    if len(eog_chs) > 0:
        try:
            eog_indices, _ = ica.find_bads_eog(raw)
            print(f"  EOG artifact components (built-in): {eog_indices}")
            for idx in eog_indices:
                artifact_components.setdefault(idx, []).append('EOG')
        except Exception as e:
            print(f"  EOG detection failed: {e}")
    else:
        print("  No EOG channels found — skipping EOG detection.")

    # --- ECG: use MNE built-in method ---
    ecg_chs = mne.pick_types(raw.info, ecg=True)
    if len(ecg_chs) > 0:
        try:
            ecg_indices, _ = ica.find_bads_ecg(raw)
            print(f"  ECG artifact components: {ecg_indices}")
            for idx in ecg_indices:
                artifact_components.setdefault(idx, []).append('ECG')
        except Exception as e:
            print(f"  ECG detection failed: {e}")
    else:
        print("  No ECG channels found — skipping ECG detection.")

    # --- EOG/ECG/EMG: Pearson correlation with each non-EEG channel ---
    corr_scores: dict[str, np.ndarray] = {}
    for kind_kwarg, kind_label in [('eog', 'EOG'), ('ecg', 'ECG'), ('emg', 'EMG')]:
        chs = mne.pick_types(raw.info, **{kind_kwarg: True})
        if len(chs) == 0:
            print(f"  No {kind_label} channels found — skipping {kind_label} correlation check.")
            continue
        for ch_idx in chs:
            ch_name = raw.ch_names[ch_idx]
            try:
                scores = ica.score_sources(raw, target=ch_name, score_func='pearsonr')
                corr_scores[ch_name] = scores
                flagged = np.where(np.abs(scores) > CORRELATION_THRESHOLD)[0].tolist()
                if flagged:
                    print(f"  {kind_label} ({ch_name}) artifact components (|r|>{CORRELATION_THRESHOLD}): {flagged}")
                for idx in flagged:
                    artifact_components.setdefault(idx, []).append(f'{kind_label}({ch_name})')
            except Exception as e:
                print(f"  {kind_label} correlation check for {ch_name} failed: {e}")

    # --- Output folder for all ICA plots ---
    ica_plots_dir = out_dir / "ICA_plots"
    os.makedirs(ica_plots_dir, exist_ok=True)

    # --- Figure 1: ICA components and topo (sources + component topomaps) ---
    raw_eeg_2_plot = raw.copy().pick("eeg")
    fig_sources = ica.plot_sources(raw_eeg_2_plot, start=1000, show_scrollbars=False, show=False)
    figs_components = ica.plot_components(show=False)
    if not isinstance(figs_components, list):
        figs_components = [figs_components]

    explained_var = ica.get_explained_variance_ratio(raw, ch_type='eeg')['eeg']

    panel_images = []
    for f in [fig_sources] + figs_components:
        f.canvas.draw()
        panel_images.append(np.asarray(f.canvas.buffer_rgba()))
        plt.close(f)

    row_heights = [img.shape[0] / img.shape[1] for img in panel_images]
    fig1, axes1 = plt.subplots(
        len(panel_images), 1, figsize=(16, 16 * sum(row_heights)),
        gridspec_kw={'height_ratios': row_heights},
    )
    axes1 = np.atleast_1d(axes1)
    for ax, img in zip(axes1, panel_images):
        ax.imshow(img)
        ax.axis('off')

    fig1.suptitle(
        f'ICA components and topo — explained variance (EEG): {explained_var * 100:.1f}%',
        fontsize=14,
    )
    fig1.tight_layout(rect=[0, 0, 1, 0.97])
    fig1_path = ica_plots_dir / f"{file_name}_ICA_components_and_topo.png"
    fig1.savefig(str(fig1_path), dpi=150, bbox_inches='tight')
    plt.close(fig1)
    print(f"  ICA components and topo figure saved: {fig1_path}")

    # --- Figure 2: 6 EEG channels + EOG/ECG/EMG, auto-scaled per channel type ---
    eeg_names_for_plot = [raw.ch_names[i] for i in eeg_picks][:6]
    non_eeg_picks = mne.pick_types(raw.info, eeg=False, eog=True, emg=True, ecg=True)
    non_eeg_names = [raw.ch_names[i] for i in non_eeg_picks]
    picks_fig2 = eeg_names_for_plot + non_eeg_names

    fig2 = raw.plot(
        picks=picks_fig2,
        n_channels=len(picks_fig2),
        scalings='auto',
        show_scrollbars=False,
        show=False,
    )
    fig2.suptitle('6 EEG channels + EOG/ECG/EMG (auto-scaled)')
    fig2_path = ica_plots_dir / f"{file_name}_EEG_EOG_ECG_EMG.png"
    fig2.savefig(str(fig2_path), dpi=150, bbox_inches='tight')
    plt.close(fig2)
    print(f"  EEG + EOG/ECG/EMG figure saved: {fig2_path}")

    # --- Barplot of channel-IC correlations (only if any IC crosses the threshold) ---
    corr_flagged = {ch: np.where(np.abs(s) > CORRELATION_THRESHOLD)[0]
                    for ch, s in corr_scores.items()}
    if any(len(idx) > 0 for idx in corr_flagged.values()):
        n_ch = len(corr_scores)
        fig3, axes3 = plt.subplots(n_ch, 1, figsize=(12, 4 * n_ch), squeeze=False)
        for ax, (ch_name, scores) in zip(axes3[:, 0], corr_scores.items()):
            flagged_idx = corr_flagged[ch_name]
            colors = ['red' if i in flagged_idx else 'steelblue' for i in range(len(scores))]
            ax.bar(range(len(scores)), np.abs(scores), color=colors)
            ax.axhline(CORRELATION_THRESHOLD, color='k', linestyle='--', lw=1,
                       label=f'threshold = {CORRELATION_THRESHOLD}')
            flagged_str = ", ".join(f'IC{i:03d}' for i in sorted(flagged_idx)) if len(flagged_idx) else 'none'
            ax.set_xlabel('IC index')
            ax.set_ylabel('|Pearson r|')
            ax.set_title(f'Channel: {ch_name}  |  above threshold: {flagged_str}')
            ax.set_xticks(range(len(scores)))
            ax.set_xticklabels([str(i) for i in range(len(scores))], fontsize=7)
            ax.legend(loc='upper right', fontsize=8)

        fig3.tight_layout()
        fig3_path = ica_plots_dir / f"{file_name}_channel_IC_correlation.png"
        fig3.savefig(str(fig3_path), dpi=150, bbox_inches='tight')
        plt.close(fig3)
        print(f"  Channel-IC correlation barplot saved: {fig3_path}")
    else:
        print("  No IC crossed the correlation threshold for any EOG/ECG/EMG channel — skipping barplot.")

    # --- Detail figure per (IC, channel) pair above threshold: spectral slope, topo, raw-vs-IC traces ---
    if any(len(idx) > 0 for idx in corr_flagged.values()):
        ic_sources = ica.get_sources(raw).get_data()
        for ch_name, flagged_idx in corr_flagged.items():
            for ic_idx in flagged_idx:
                plot_ic_artifact_detail(
                    ica, raw, ic_sources, int(ic_idx), ch_name,
                    corr_scores[ch_name][ic_idx], ica_plots_dir, file_name,
                )

    if SELECT_BAD_ICS:
        # --- Ask the user which ICs to exclude, then apply ICA and rebuild the signal ---
        if artifact_components:
            print(f"  Components flagged by automatic detection: "
                + ", ".join(f"IC{i:03d}={'+'.join(v)}" for i, v in sorted(artifact_components.items())))
        else:
            print("  No components were flagged by automatic detection.")

        user_input = input(
            "Enter the list of ICs to exclude, e.g. [1,5,7] (or [] to exclude none): "
        ).strip()
        try:
            exclude_list = [int(i) for i in ast.literal_eval(user_input)] if user_input else []
        except (ValueError, SyntaxError) as e:
            raise ValueError(f"Could not parse excluded IC list '{user_input}': {e}")

        ica.exclude = exclude_list
        print(f"  Excluding components {exclude_list} and reconstructing the signal...")
        ica.apply(raw)
        print("  ICA applied — signal rebuilt.")

        after_ica_path = out_dir / f"{file_name}_after_ica.fif"
        if after_ica_path.exists():
            print(f"  Post-ICA file already exists — skipping save: {after_ica_path}")
        else:
            raw.save(str(after_ica_path), overwrite=False)
            print(f"  Post-ICA reconstructed data saved: {after_ica_path}")


def preprocess_file(edf_path: Path, run_artifact_detection=True) -> None:
    """Preprocess a single EDF file and save as FIF. Skips if already done."""
    file_name = edf_path.stem
    out_dir = PREPROCESSED_DIR / file_name
    out_path = out_dir / f"{file_name}.fif"

    if out_path.exists():
        print(f"[SKIP] base preprocess {file_name} — preprocessed file already exists.")
        raw = mne.io.read_raw_fif(str(out_path), preload=True)
        ensure_montage(raw)
    else:
        print(f'Load raw data of {file_name} and start preprocessing...')
        # Load only the metadata
        raw = mne.io.read_raw_edf(str(edf_path), preload=False)

        # Pick channels (exclude LEG)
        chs_to_pick = [ch for ch in raw.ch_names if 'LEG' not in ch]
        print(chs_to_pick)

        # Load with all selected channels — keep EOG/EMG/ECG for ICA artifact detection
        raw = mne.io.read_raw_edf(str(edf_path), preload=True, include=chs_to_pick)

        # Set channel types so MNE can distinguish EEG from EOG/EMG/ECG
        set_channel_types(raw)

        # Attach electrode positions if the recording doesn't already have a montage
        ensure_montage(raw)

        # Filter bandpass and notch
        print(f"  Notch filtering at {NOTCH} Hz...")
        raw.notch_filter(freqs=NOTCH)

        print(f"  Bandpass filtering {BAND_PASS[0]}–{BAND_PASS[1]} Hz...")
        raw.filter(l_freq=BAND_PASS[0], h_freq=BAND_PASS[1])

        # Resample
        sfreq = int(raw.info["sfreq"])
        if sfreq % TARGET_SFREQ != 0:
            raise ValueError(
                f"{file_name}: sampling frequency {sfreq} Hz is not divisible by "
                f"{TARGET_SFREQ} Hz. Cannot downsample by an integer factor."
            )
        print(f"  Resampling from {sfreq} Hz to {TARGET_SFREQ} Hz...")
        raw.resample(sfreq=TARGET_SFREQ)

        os.makedirs(out_dir, exist_ok=True)

        # Re-reference EEG to average
        raw.set_eeg_reference(ref_channels='average', projection=False)
        print("  Re-referenced to average.")

        n_eeg = len(raw.ch_names)
        print(f"  Saving preprocessed data ({n_eeg} EEG channels)...")
        raw.save(str(out_path), overwrite=False)

    if run_artifact_detection:
    # Bad-channel detection features + figure (for manual evaluation)
        print(f"  Computing bad-channel features (k={K_NEAREST_CHANNELS} nearest)...")
        features, eeg_ch_names = compute_bad_channel_features(raw, K_NEAREST_CHANNELS)
        plot_bad_channel_detection(raw, features, eeg_ch_names, out_dir, file_name)

        # ICA: fit, detect artifact components, save plots — does NOT modify raw
        print("  Starting ICA artifact detection...")
        run_ica(raw, out_dir, file_name)

    # Drop non-EEG channels and save the re-referenced, filtered recording
    # raw.pick_types(eeg=True)
    duration_hours = raw.times[-1] / 3600

    print(f"[DONE] {file_name} | Duration: {duration_hours:.2f} h")

    # Clear memory
    del raw


def _extract_patient_id(edf_path: Path) -> int | None:
    """Extract the numeric patient ID from an EDF file name, e.g. 'EPCTL05' -> 5."""
    match = re.search(r'(\d+)', edf_path.stem)
    return int(match.group(1)) if match else None


def preprocess_all(input_dir: Path) -> None:
    """Preprocess all EDF files found in input_dir, starting from START_PATIENT_ID if set."""
    edf_files = sorted(input_dir.rglob("*.edf"))

    if not edf_files:
        raise FileNotFoundError(f"No EDF files found in {input_dir}")

    if START_PATIENT_ID is not None:
        edf_files = [f for f in edf_files
                     if (patient_id := _extract_patient_id(f)) is not None
                     and patient_id >= START_PATIENT_ID]
        print(f'Starting from patient ID {START_PATIENT_ID}.')

    print(f'Found {len(edf_files)} EDF files, starting to preprocess...')

    for edf_path in edf_files:
        preprocess_file(edf_path, run_artifact_detection=True)


if __name__ == "__main__":
    preprocess_all(INPUT_DIR)
