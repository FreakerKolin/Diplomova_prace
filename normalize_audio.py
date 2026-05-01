"""
Normalizuje všechny WAV soubory v listening_test_audio/ na -18 dBFS RMS.

Proč: v poslechovém testu nesmí hlasitostní rozdíl ovlivnit hodnocení
      kvality — respondent by jinak vybíral hlasitější, ne věrnější vzorek.

Použití: python normalize_audio.py
         (spouštět z C:/Users/vacla/Desktop/Diplomka_kod)
"""

import os, sys
import numpy as np
import soundfile as sf

sys.stdout.reconfigure(encoding="utf-8", errors="replace") if hasattr(sys.stdout, "reconfigure") else None

TARGET_DBFS = -18.0          # cílová RMS úroveň [dBFS]
AUDIO_ROOT  = "listening_test_audio"


def rms_normalize(x, target_dbfs=TARGET_DBFS):
    """Odstraní DC offset, normalizuje RMS na target_dbfs."""
    x = x - x.mean(axis=0)                          # DC offset
    rms = np.sqrt(np.mean(x ** 2) + 1e-12)
    scale = (10 ** (target_dbfs / 20.0)) / rms
    return (x * scale).astype(np.float32)


def rms_dbfs(x):
    """Vypočte aktuální RMS úroveň v dBFS."""
    rms = np.sqrt(np.mean(x ** 2) + 1e-12)
    return 20 * np.log10(rms + 1e-12)


def process_all():
    wav_files = []
    for root, _, files in os.walk(AUDIO_ROOT):
        for f in files:
            if f.lower().endswith(".wav"):
                wav_files.append(os.path.join(root, f))

    wav_files.sort()
    print(f"Nalezeno {len(wav_files)} WAV souborů v {AUDIO_ROOT}/\n")

    ok = 0
    errors = []

    for path in wav_files:
        try:
            audio, sr = sf.read(path, dtype="float32")
            before = rms_dbfs(audio)
            audio_norm = rms_normalize(audio)
            after = rms_dbfs(audio_norm)
            sf.write(path, audio_norm, sr)
            rel = os.path.relpath(path, AUDIO_ROOT)
            print(f"  ✓  {rel:<50}  {before:+6.1f} dBFS → {after:+6.1f} dBFS")
            ok += 1
        except Exception as ex:
            print(f"  ✗  {path}  →  {ex}")
            errors.append((path, str(ex)))

    print(f"\n{'═'*65}")
    print(f"  Normalizováno: {ok} souborů  /  Chyb: {len(errors)}")
    if errors:
        print("\n  Chyby:")
        for p, e in errors:
            print(f"    {p}: {e}")
    print(f"\n  Hotovo. Všechny soubory normalizovány na {TARGET_DBFS} dBFS RMS.")


if __name__ == "__main__":
    process_all()
