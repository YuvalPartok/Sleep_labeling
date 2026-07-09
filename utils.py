import re
from pathlib import Path

import mne
import numpy as np

mne.set_log_level("WARNING")

PREPROCESSED_DIR = Path(r"D:\Yuval\ANPHY_sleep_labeling\Preprocessed")
POS_FILE = Path(r"D:\Yuval\ANPHY_sleep_data\Additional info\Co-registered average positions.pos")

# The .pos coordinates use axes where +x is anterior and +y is left, in centimetres.
# MNE's "head" frame expects +x = right, +y = anterior, +z = up, in metres.
POS_UNIT_TO_METRES = 1e-2

_REF_SUFFIX_RE = re.compile(r"-ref$", re.IGNORECASE)


def _normalize(name: str) -> str:
    """Case-insensitive channel key, ignoring a trailing dash (e.g. 'C1-' -> 'C1')."""
    return name.upper().rstrip("-")


def clean_channel_names(raw: mne.io.BaseRaw) -> None:
    """Strip a trailing '-Ref' suffix (case-insensitive) from channel names in place,
    e.g. 'Fp1-Ref' -> 'Fp1'. Some EDF exports append this suffix; the .pos file
    (and standard 10-10 naming) does not use it, so leaving it on prevents position
    matching in `_normalize`."""
    mapping = {ch: _REF_SUFFIX_RE.sub("", ch) for ch in raw.ch_names}
    mapping = {old: new for old, new in mapping.items() if old != new}
    if mapping:
        raw.rename_channels(mapping)


def sync_ica_channel_names(ica: mne.preprocessing.ICA, save_path: Path | None = None) -> None:
    """Strip a trailing '-Ref' suffix (case-insensitive) from an already-fit ICA's
    channel names in place, keeping it in sync with raw data cleaned via
    `clean_channel_names`. Without this, a cached ICA fit before a rename (or before
    this suffix-stripping fix existed) keeps stale names like 'F6-Ref', and
    find_bads_eog/apply then fail to find that channel in the renamed raw.
    If save_path is given and any names changed, re-saves the ICA there."""
    mapping = {ch: _REF_SUFFIX_RE.sub("", ch) for ch in ica.ch_names}
    mapping = {old: new for old, new in mapping.items() if old != new}
    if mapping:
        ica.info.rename_channels(mapping)
        ica.ch_names = [mapping.get(ch, ch) for ch in ica.ch_names]
        if save_path is not None:
            ica.save(str(save_path), overwrite=True)


def load_pos_positions(pos_file: Path) -> dict[str, np.ndarray]:
    """
    Parse the .pos file into {normalized_channel_name: xyz_in_MNE_head_frame_metres}.

    File format: first line is the channel count, then one line per channel:
        index  name  x  y  z
    """
    lines = pos_file.read_text().splitlines()
    n_expected = int(lines[0].split()[0])

    positions: dict[str, np.ndarray] = {}
    for line in lines[1:]:
        parts = line.split()
        if not parts:
            continue
        name = parts[1]
        x, y, z = (float(parts[2]), float(parts[3]), float(parts[4]))
        # Reorient to MNE head frame: right = -left, anterior = anterior, up = up.
        xyz = np.array([-y, x, z]) * POS_UNIT_TO_METRES
        positions[_normalize(name)] = xyz

    if len(positions) != n_expected:
        raise ValueError(
            f"{pos_file.name}: header declares {n_expected} channels but parsed "
            f"{len(positions)} position rows."
        )
    return positions


def set_channel_types(raw: mne.io.BaseRaw) -> None:
    """Assign EOG/EMG/ECG types based on channel name patterns so non-EEG channels
    are excluded from EEG-only operations such as topomaps."""
    mapping = {}
    for ch in raw.ch_names:
        ch_upper = ch.upper()
        if "EOG" in ch_upper:
            mapping[ch] = "eog"
        elif "EMG" in ch_upper:
            mapping[ch] = "emg"
        elif "ECG" in ch_upper or "EKG" in ch_upper:
            mapping[ch] = "ecg"
    if mapping:
        raw.set_channel_types(mapping)


def apply_montage_to_file(fif_path: Path, positions: dict[str, np.ndarray]) -> None:
    """Load a preprocessed .fif, attach a montage built from the .pos positions,
    and overwrite the original file with the positions included."""
    print(f"\nProcessing {fif_path}...")
    raw = mne.io.read_raw_fif(str(fif_path), preload=True)

    # Strip any '-Ref' suffix (e.g. 'Fp1-Ref' -> 'Fp1') so names match the .pos file.
    renamed = list(raw.ch_names)
    clean_channel_names(raw)
    if raw.ch_names != renamed:
        print(f"  Cleaned {sum(1 for a, b in zip(renamed, raw.ch_names) if a != b)} "
              f"channel name(s) (stripped '-Ref' suffix).")

    # Make sure EOG/EMG/ECG channels are typed as non-EEG (they have no position).
    set_channel_types(raw)

    # Drop any existing montage first so a stale/incomplete one (e.g. built before
    # names were cleaned) doesn't linger for channels the new montage won't cover.
    raw.set_montage(None)

    # Map each raw channel to a position when the .pos file provides one.
    ch_pos = {}
    matched, unmatched = [], []
    for ch in raw.ch_names:
        xyz = positions.get(_normalize(ch))
        if xyz is not None:
            ch_pos[ch] = xyz
            matched.append(ch)
        else:
            unmatched.append(ch)

    if not ch_pos:
        raise ValueError(f"{fif_path.name}: no channels matched the .pos file.")

    print(f"  Matched {len(matched)} channels to positions; "
          f"{len(unmatched)} without position: {unmatched}")

    montage = mne.channels.make_dig_montage(ch_pos=ch_pos, coord_frame="head")
    # on_missing='ignore' keeps the non-EEG channels that have no position.
    raw.set_montage(montage, on_missing="ignore")

    print(f"  Overwriting {fif_path} with montage positions...")
    raw.save(str(fif_path), overwrite=True)

    # Keep a co-located ICA solution's channel names in sync, if present.
    ica_path = fif_path.parent / f"{fif_path.stem}-ica.fif"
    if renamed != raw.ch_names and ica_path.exists():
        ica = mne.preprocessing.read_ica(str(ica_path))
        before = list(ica.ch_names)
        sync_ica_channel_names(ica, save_path=ica_path)
        if ica.ch_names != before:
            print(f"  Updated ICA channel names in {ica_path.name}")

    print(f"[DONE] {fif_path.name}")

    del raw


def apply_montage_all() -> None:
    """Attach the .pos montage to every main preprocessed .fif recording."""
    positions = load_pos_positions(POS_FILE)
    print(f"Loaded {len(positions)} channel positions from {POS_FILE.name}.")

    # Each recording lives at Preprocessed/<name>/<name>.fif.
    # This excludes split continuations (<name>-1.fif) and ICA files (<name>-ica.fif).
    fif_files = sorted(
        p for p in PREPROCESSED_DIR.glob("*/*.fif") if p.stem == p.parent.name
    )
    if not fif_files:
        raise FileNotFoundError(f"No preprocessed .fif recordings found in {PREPROCESSED_DIR}")

    print(f"Found {len(fif_files)} recordings to process.")
    for fif_path in fif_files:
        apply_montage_to_file(fif_path, positions)


if __name__ == "__main__":
    apply_montage_all()
