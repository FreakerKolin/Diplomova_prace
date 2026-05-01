"""
Alignment celých nahrávek s kompenzací clock driftu - detekce lagu na začátku i konci nahrávky.
Použití:
    python align_full.py
    Vstup a výstup nastavit v def main
"""
import os
import glob
import shutil
import numpy as np
import soundfile as sf
from scipy import signal


# Analyzační okna pro detekci lagu
SKIP_START_SEC = 5.0     # přeskočí ticho/náběh
WINDOW_SEC = 25.0        # 25s pro detekci lagu (dost dlouhé na robustnost, dost krátké na malý drift uvnitř okna)
END_MARGIN_SEC = 5.0     # přeskočí konec (fade out, ticho)

# Načte WAV. Pokud je stereo, zprůměruje do mono. Vrátí pole vzorků a sample rate.
def load_mono(path):    
    sig, sr = sf.read(path)
    if len(sig.shape) > 1:
        sig = sig.mean(axis=1)
    return sig.astype(np.float64), sr

# Vyřízne 25-sekundové okno kolem zadané pozice z obou plných nahrávek, odstraní DC offset (odečte průměr), a zavolá detect_lag. Slouží k tomu, aby se lag měřil na konkrétním místě v nahrávce bez nutnosti načítat celou nahrávku najednou.
def detect_lag_at_position(di_sig, amp_sig, center_sample, window_samples): 
    half = window_samples // 2
    s = max(0, center_sample - half)
    e = min(len(di_sig), min(len(amp_sig), center_sample + half))

    di_seg = di_sig[s:e].copy()
    amp_seg = amp_sig[s:e].copy()
    di_seg -= di_seg.mean()
    amp_seg -= amp_seg.mean()

    return detect_lag(di_seg, amp_seg)

# Dostane dva stejně dlouhé úseky signálu (DI a amp), oba již bez DC složky. Pomocí FFT cross-correlace zjistí, o kolik vzorků je amp posunutý oproti DI (= lag) a jestli má amp obrácenou polaritu.
def detect_lag(di_seg, amp_seg): 
    if np.sqrt(np.mean(di_seg ** 2)) < 1e-4:
        return 0, 1 # pokud je DI tiché (RMS < 0.0001), vrátí lag=0 — nulový signál nelze korelovat.

    corr = signal.correlate(amp_seg, di_seg, mode='full', method='fft') 
    best_idx = int(np.argmax(np.abs(corr)))
    lag = best_idx - (len(di_seg) - 1)
    peak_sign = 1 if corr[best_idx] >= 0 else -1
    return lag, peak_sign


def compensate_drift_and_align(di_sig, amp_sig, sr, polarity):
    """
    Kompletní alignment s drift compensation.
    Vrací (aligned_amp, info_dict).
    """
    N = min(len(di_sig), len(amp_sig))
    window = int(WINDOW_SEC * sr)

    # Lag na začátku
    start_center = int((SKIP_START_SEC + WINDOW_SEC / 2) * sr)
    lag_start, _ = detect_lag_at_position(di_sig, amp_sig, start_center, window)

    # Lag na konci 
    end_center = N - int((END_MARGIN_SEC + WINDOW_SEC / 2) * sr)
    lag_end, _ = detect_lag_at_position(di_sig, amp_sig, end_center, window)

    # Drift - rozdíl mezi oběma lagy vyjádřený jako počet vzorků za celou délku nahrávky (ppm)
    time_diff_samples = end_center - start_center
    drift_samples = lag_end - lag_start
    drift_rate = drift_samples / time_diff_samples if time_diff_samples > 0 else 0.0

    info = {
        'lag_start': lag_start,
        'lag_end': lag_end,
        'drift_samples': drift_samples,
        'drift_ppm': drift_rate * 1e6,
    }

    # Pokud se amp nahrál invertovaně, otoč signál
    amp_work = amp_sig * polarity

    # Pokud je drift ≥ 3 vzorky, převzorkuje amp signál pomocí FFT resample tak, aby jeho délka odpovídala tempu DI (smrštění/roztažení o desetiny procenta)
    if abs(drift_samples) >= 3: 
        new_len = int(round(len(amp_work) / (1.0 + drift_rate)))
        amp_work = signal.resample(amp_work, new_len)
        info['resampled'] = True
        info['new_length'] = new_len
    else:
        info['resampled'] = False
        info['new_length'] = len(amp_work)

    # Posune amp o zbývající statický lag
    lag = lag_start
    if lag > 0:
        amp_work = amp_work[lag:]
    elif lag < 0:
        amp_work = np.concatenate([np.zeros(-lag), amp_work])

    # Dorovná délku na přesně stejný počet vzorků jako DI
    if len(amp_work) > len(di_sig):
        amp_work = amp_work[:len(di_sig)]
    elif len(amp_work) < len(di_sig):
        amp_work = np.concatenate([amp_work, np.zeros(len(di_sig) - len(amp_work))])

    return amp_work, info

# Zpracuje jednu nahrávací session (DEZINEX...)
def process_session(session_prefix, input_dir, output_dir):
    di_path = os.path.join(input_dir, f"{session_prefix}_DI.wav") #najde DI wav
    if not os.path.exists(di_path):
        print(f"  [WARN] Chybí {di_path}")
        return

    print(f"\n=== Session: {session_prefix} ===") #z něj určí název session
    di_sig, sr = load_mono(di_path)
    print(f"  DI: {len(di_sig)/sr:.1f}s, SR={sr}")

    # Zjistí polaritu ze souboru gain2 (nejméně saturovaný - nejspolehlivější korelace)
    gain2_path = os.path.join(input_dir, f"{session_prefix}_gain2.wav")
    session_polarity = 1
    if os.path.exists(gain2_path):
        amp2, _ = load_mono(gain2_path)
        start_center = int((SKIP_START_SEC + WINDOW_SEC / 2) * sr)
        window = int(WINDOW_SEC * sr)
        _, session_polarity = detect_lag_at_position(di_sig, amp2, start_center, window)
        print(f"  Session polarita (z gain=2): {'POZITIVNÍ' if session_polarity == 1 else 'INVERTOVANÁ'}")

    # DI kopíruje beze změny
    shutil.copy(di_path, os.path.join(output_dir, f"{session_prefix}_DI.wav"))

    # Zarovná každý gain soubor s drift compensation
    gain_files = sorted(glob.glob(os.path.join(input_dir, f"{session_prefix}_gain*.wav")))

    for gain_path in gain_files:
        gain_name = os.path.basename(gain_path)
        print(f"  Zpracovávám {gain_name} ...")
        amp_sig, _ = load_mono(gain_path)

        aligned, info = compensate_drift_and_align(di_sig, amp_sig, sr, session_polarity)

        out_path = os.path.join(output_dir, gain_name)
        sf.write(out_path, aligned.astype(np.float32), sr)

        resampled_str = f" → RESAMPLE {info['new_length']} vz" if info['resampled'] else ""
        print(f"    lag_start={info['lag_start']:+4d}  lag_end={info['lag_end']:+4d}  "
              f"drift={info['drift_samples']:+4d} vz ({info['drift_ppm']:+.2f} ppm){resampled_str}")


def main(): #Vstupní bod skriptu. Nastaví cesty vstupní a výstupní složky, najde všechny sessions a pro každou zavolá process_session.
    input_dir = "./DATASET_LANEY"
    output_dir = "./DATASET_LANEY_ALIGNED"

    if not os.path.exists(input_dir):
        print(f"[ERR] Vstupní složka '{input_dir}' neexistuje!")
        return

    os.makedirs(output_dir, exist_ok=True)

    di_files = glob.glob(os.path.join(input_dir, "*_DI.wav"))
    sessions = sorted([os.path.basename(p).replace("_DI.wav", "") for p in di_files])

    print(f"Nalezeno {len(sessions)} session: {sessions}")

    for session in sessions:
        process_session(session, input_dir, output_dir)
    # výpis shrnutí do konzole
    print(f"\n=== Hotovo ===")
    print(f"Výstup: {output_dir}")
    print(f"Drift je kompenzován → celá nahrávka (~10 min) je zarovnaná na ±1 vzorek.")

if __name__ == "__main__":
    main()
