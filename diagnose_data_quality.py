"""
Diagnostika kvality datasetu pro trénink neuronového amp modelu.
Kontroluje RMS úrovně, korelaci DI↔amp a zbytkový lag po zarovnání.

Spuštění:
    python diagnose_data_quality.py --data_dir {doplň} --plot

Interpretace:
    - xcorr > 0.5             : data OK
    - xcorr < 0.2             : dekorelace → chyba zarovnání nebo extrémně saturovaný signál
    - best_lag != 0           : zbytková chyba zarovnání (ideálně 0–5 vzorků v okně ±200)
    - amp_rms_relative > 6    : amp je 6× hlasitější než DI → extrémní gain, zvaž vynechání
"""

import argparse
import os
import numpy as np
import soundfile as sf

try:
    import matplotlib
    matplotlib.use('Agg')  # backend bez GUI — běží i na serveru bez displeje
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    print("[WARN] matplotlib není nainstalováno — grafy nebudou generovány.")


def load_mono(path):  # Načte WAV a downmixuje na mono (1D numpy array).
    data, sr = sf.read(path, dtype='float32', always_2d=True)
    audio = data.T
    if audio.shape[0] > 1:
        audio = audio.mean(axis=0)
    else:
        audio = audio[0]
    return audio, sr


def rms_dbfs(signal):  # Vrátí RMS úroveň signálu v dBFS.
    rms = np.sqrt(np.mean(signal ** 2) + 1e-12)
    return 20 * np.log10(rms + 1e-12)


def peak_dbfs(signal):  # Peak úroveň v dBFS (maximum absolutní hodnoty).
    return 20 * np.log10(np.max(np.abs(signal)) + 1e-12)


def cross_correlation_peak(di, amp, max_lag=200):
    """Normalizovaná cross-korelace DI↔amp v okně ±max_lag vzorků.
    Vrací (peak_xcorr, lag_at_peak, xcorr_at_lag0).

    Klíč k rozlišení reálné chyby vs. harmonický sidelobe:
      - xcorr_lag0 ≈ peak  → zarovnání je OK, peak mimo 0 je jen harmonický sidelobe
      - xcorr_lag0 << peak → skutečný fyzický lag, data jsou špatně zarovnaná

    U saturovaného signálu (gain=9,10) bývá xcorr 0.1–0.4 i při perfektním zarovnání — normální.
    """
    skip = int(5 * 48000)  # přeskočí náběh na začátku nahrávky
    seg_len = min(len(di) - skip, int(5 * 48000))  # analyzuje 5s uprostřed
    if seg_len < 4800:
        return 0.0, 0, 0.0

    di_seg = di[skip:skip + seg_len].astype(np.float64)
    amp_seg = amp[skip:skip + seg_len].astype(np.float64)

    di_seg -= np.mean(di_seg)  # DC removal — jinak zkresluje korelaci
    amp_seg -= np.mean(amp_seg)

    norm_di = np.sqrt(np.sum(di_seg ** 2)) + 1e-10
    norm_amp = np.sqrt(np.sum(amp_seg ** 2)) + 1e-10

    xcorr_lag0 = float(np.dot(di_seg, amp_seg) / (norm_di * norm_amp))  # přímá kontrola zarovnání

    lags = range(-max_lag, max_lag + 1)
    corrs = []
    for lag in lags:
        if lag >= 0:
            c = np.dot(di_seg[:seg_len - lag], amp_seg[lag:]) / (norm_di * norm_amp)
        else:
            c = np.dot(di_seg[-lag:], amp_seg[:seg_len + lag]) / (norm_di * norm_amp)
        corrs.append(c)

    corrs = np.array(corrs)
    best_idx = np.argmax(np.abs(corrs))
    best_lag = list(lags)[best_idx]
    peak_val = float(corrs[best_idx])
    return peak_val, best_lag, xcorr_lag0


def compute_esr_after_normalization(di, amp, skip_sec=5.0, sr=48000):  # Simuluje RMS normalizaci z _add_pair() a spočítá výsledný relativní gain amp/DI.
    TARGET_RMS = 10 ** (-18.0 / 20.0)  # stejný cíl jako v dataset.py (-18 dBFS)
    skip = int(skip_sec * sr)
    di_a = di[skip:].astype(np.float64)
    amp_a = amp[skip:].astype(np.float64)

    rms_di = np.sqrt(np.mean(di_a ** 2) + 1e-12)
    scale = TARGET_RMS / rms_di  # amp se škáluje stejným faktorem jako DI → zachová gain-staging

    di_norm = di_a * scale
    amp_norm = amp_a * scale

    amp_peak_after = np.max(np.abs(amp_norm))
    amp_rms_relative = np.sqrt(np.mean(amp_norm ** 2)) / np.sqrt(np.mean(di_norm ** 2) + 1e-12)

    return {
        'di_rms_after_dbfs': rms_dbfs(di_norm),
        'amp_peak_after': float(amp_peak_after),
        'amp_rms_relative': float(amp_rms_relative),
        'scale': float(scale),
    }


def plot_waveforms(di, amp, sr, title, out_path):  # Uloží PNG s waveformy DI vs amp na 3 místech nahrávky (15 %, 50 %, 85 % délky).
    fig, axes = plt.subplots(3, 1, figsize=(14, 9))
    total = min(len(di), len(amp))
    positions = [int(total * 0.15), int(total * 0.50), int(total * 0.85)]
    window = int(0.05 * sr)  # 50 ms okno — dost na vidění několika period

    for ax, pos in zip(axes, positions):
        start = max(0, pos - window // 2)
        end = min(total, start + window)
        t = np.arange(end - start) / sr * 1000  # čas v ms

        ax.plot(t, di[start:end], label='DI', alpha=0.8, linewidth=0.8)
        ax.plot(t, amp[start:end], label='AMP', alpha=0.7, linewidth=0.8)
        ax.set_title(f"Pozice {pos/sr:.1f}s")
        ax.set_xlabel("Čas [ms]")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=100)
    plt.close()


def diagnose_dir(data_dir, make_plots=False, plot_dir="diag_plots"):  # Hlavní diagnostická smyčka: projde všechny DI↔gain páry ve složce a vypíše tabulku metrik.
    print(f"\n{'='*70}")
    print(f"  DIAGNÓZA DATASETU: {data_dir}")
    print(f"{'='*70}\n")

    files = sorted(os.listdir(data_dir))
    wav_files = [f for f in files if f.lower().endswith('.wav')]

    di_files = sorted([f for f in wav_files if f.upper().endswith('_DI.WAV')])
    if not di_files:
        print("[CHYBA] Žádný *_DI.wav soubor nenalezen!")
        return

    if make_plots and HAS_MPL:
        os.makedirs(plot_dir, exist_ok=True)

    all_ok = True

    for di_filename in di_files:
        prefix = di_filename.replace('_DI.wav', '').replace('_DI.WAV', '')
        gain_files = sorted([f for f in wav_files
                             if f.startswith(prefix + '_gain') or f.startswith(prefix + '_GAIN')])

        print(f"DI soubor:  {di_filename}  ({len(gain_files)} gain souborů)")
        print(f"{'─'*70}")

        di_path = os.path.join(data_dir, di_filename)
        di_audio, sr = load_mono(di_path)

        print(f"  DI:  RMS={rms_dbfs(di_audio):.1f} dBFS,  "
              f"peak={peak_dbfs(di_audio):.1f} dBFS,  "
              f"délka={len(di_audio)/sr:.1f}s,  sr={sr}Hz")

        print(f"\n  {'Soubor':<22} {'DI-RMS':>8} {'AMP-RMS':>8} {'AMP-peak':>9} "
              f"{'xcorr':>7} {'best_lag':>9} {'amp/DI×':>8}  Hodnocení")
        print(f"  {'─'*100}")

        for gf in gain_files:
            amp_path = os.path.join(data_dir, gf)
            amp_audio, amp_sr = load_mono(amp_path)

            if amp_sr != sr:
                print(f"  [SKIP] {gf}: sr neshoda ({amp_sr} != {sr})")
                continue

            min_len = min(len(di_audio), len(amp_audio))  # zkrácení na společnou délku (amp bývá o kousek kratší)
            di_s = di_audio[:min_len]
            amp_s = amp_audio[:min_len]

            xcorr, best_lag, xcorr0 = cross_correlation_peak(di_s, amp_s)
            norm_stats = compute_esr_after_normalization(di_s, amp_s, sr=sr)

            # Reálná chyba zarovnání = lag>5 vz A ZÁROVEŇ xcorr0 výrazně nižší než peak.
            # Pokud xcorr0 ≈ peak, je peak mimo 0 jen harmonický sidelobe a data jsou OK.
            lag_is_real_error = (abs(best_lag) > 5) and (abs(xcorr) - abs(xcorr0) > 0.08)

            issues = []
            if abs(xcorr0) < 0.10:
                issues.append("NÍZKÁ KORELACE i při lag0")
            if lag_is_real_error:
                issues.append(f"REÁLNÝ LAG={best_lag}vz (lag0={xcorr0:+.3f} << peak={xcorr:+.3f})")
            if norm_stats['amp_rms_relative'] > 8.0:
                issues.append("EXTRÉMNÍ GAIN")
            if norm_stats['di_rms_after_dbfs'] < -22.0:
                issues.append("DI PŘÍLIŠ TICHÉ")

            status = "VAROVÁNÍ: " + ", ".join(issues) if issues else "OK"
            if issues:
                all_ok = False

            print(f"  {gf:<22} "
                  f"{rms_dbfs(di_s):>7.1f} "
                  f"{rms_dbfs(amp_s):>7.1f} "
                  f"{peak_dbfs(amp_s):>8.1f} "
                  f"xcorr(0)={xcorr0:+.3f} "
                  f"peak={xcorr:+.3f}při{best_lag:+d}vz "
                  f"amp/DI={norm_stats['amp_rms_relative']:.1f}×  "
                  f"{status}")

            if make_plots and HAS_MPL:
                try:
                    gf_stem = os.path.splitext(gf)[0]
                    out_png = os.path.join(plot_dir, f"{gf_stem}.png")
                    plot_waveforms(di_s, amp_s, sr,
                                   title=f"DI vs AMP  —  {gf}  (xcorr={xcorr:.3f}, lag={best_lag}vz)",
                                   out_path=out_png)
                    print(f"  → Graf uložen: {out_png}")
                except Exception as e:
                    print(f"  [WARN] Graf selhal: {e}")

        print()

    print(f"\n{'='*70}")
    if all_ok:
        print("  VÝSLEDEK: Všechny páry vypadají OK.")
    else:
        print("  VÝSLEDEK: Nalezeny potenciální problémy (viz VAROVÁNÍ výše).")
    print(f"{'='*70}\n")

    # Legenda pro interpretaci xcorr hodnot v tabulce výše
    #print("INTERPRETACE xcorr (cross-korelace DI↔AMP po skippování chirpu):")
    #print("  xcorr > 0.5 : signály jsou korelované — data jsou v pořádku")
    #print("  xcorr 0.2–0.5: střední korelace — možná saturace, trénink by měl fungovat")
    #print("  xcorr < 0.2 : nízká korelace — pravděpodobně chyba zarovnání nebo extrémní gain")
    #print("  xcorr < 0   : invertovaný signál (polarita řešena už při zarovnání)")
    #print()
    #print("POZNÁMKA: Pro gain=9,10 je xcorr < 0.3 NORMÁLNÍ — silně saturovaný signál")
    #print("  má nízkou lineární korelaci s DI, ale model se ho stále dokáže naučit.")
    #print("  Pokud je xcorr < 0.3 i pro gain=2 nebo 3, jde o vážný problém.")


def main():
    parser = argparse.ArgumentParser(description="Diagnostika kvality datasetu")
    parser.add_argument('--data_dir', required=True,
                        help='Složka s TRAIN_DI.wav a TRAIN_gain*.wav')
    parser.add_argument('--plot', action='store_true',
                        help='Generovat PNG grafy DI vs amp (potřebuje matplotlib)')
    parser.add_argument('--plot_dir', default='diag_plots',
                        help='Složka pro výstupní PNG grafy (default: diag_plots)')
    args = parser.parse_args()

    if not os.path.isdir(args.data_dir):
        print(f"[CHYBA] Složka nenalezena: {args.data_dir}")
        return

    diagnose_dir(args.data_dir, make_plots=args.plot, plot_dir=args.plot_dir)


if __name__ == '__main__':
    main()