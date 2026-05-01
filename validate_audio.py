"""
Sluchová validace natrénovaného modelu — renderuje audio a počítá metriky.

Pro daný checkpoint + DI soubor + gain úroveň uloží:
  - {prefix}_di.wav        (vstup po RMS normalizaci)
  - {prefix}_target.wav    (skutečná amp nahrávka, škálovaná stejným faktorem jako DI)
  - {prefix}_predicted.wav (výstup modelu)

A vypíše ESR + STFT loss mezi predicted a target.

Použití:
    python validate_audio.py --checkpoint model_weights/best_model_LANEY_5L_FINAL.pth ^
                             --di_file DATASET_LANEY_ALIGNED/DEZINEX_DI.wav ^
                             --target_file DATASET_LANEY_ALIGNED/DEZINEX_gain6.wav ^
                             --gain 0.6 --start_sec 10 --duration_sec 15
"""
import argparse
import os
import torch
import numpy as np
import soundfile as sf
import auraloss

from model import HybridAmpModel

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu") #načte GPU


def load_mono(path, start_sec=0.0, duration_sec=None):  # Načte WAV, downmixuje na mono, vrátí výřez [start_sec, start_sec+duration_sec].
    sig, sr = sf.read(path, dtype='float32', always_2d=True)
    if sig.shape[1] > 1:
        sig = sig.mean(axis=1, keepdims=True)
    sig = sig[:, 0]

    start = int(start_sec * sr)
    end = len(sig) if duration_sec is None else min(len(sig), start + int(duration_sec * sr))
    return sig[start:end], sr


def rms_normalize(x, target_rms_dbfs=-18.0):  # Odstraní DC offset a normalizuje RMS na cílový dBFS. Vrací (signál, scale faktor).
    x = x - x.mean()
    rms = np.sqrt(np.mean(x ** 2) + 1e-12)
    target_rms = 10 ** (target_rms_dbfs / 20.0)
    scale = target_rms / rms
    return x * scale, scale


def main(args):
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"[INFO] Device: {DEVICE}")
    print(f"[INFO] Checkpoint: {args.checkpoint}")

    model = HybridAmpModel(
        num_layers=args.layers, hidden_ch=args.hidden_ch,
        cond_dim=1, l1_kernel_size=args.l1_kernel_size,
    ).to(DEVICE)
    model.load_state_dict(torch.load(args.checkpoint, map_location=DEVICE))
    model.eval()

    print(f"[INFO] DI: {args.di_file}")
    print(f"[INFO] Target: {args.target_file}")
    di, sr     = load_mono(args.di_file,     args.start_sec, args.duration_sec)
    target, _  = load_mono(args.target_file, args.start_sec, args.duration_sec)

    min_len = min(len(di), len(target))
    di, target = di[:min_len], target[:min_len]
    print(f"[INFO] Audio: {min_len/sr:.2f}s @ {sr}Hz")

    # Normalizace stejným způsobem jako v _add_pair() datasetu:
    # DI se škáluje na -18 dBFS, target stejným faktorem → zachová gain-staging vztah
    di_norm, di_scale = rms_normalize(di)
    target_norm = (target - target.mean()) * di_scale

    x = torch.from_numpy(di_norm).float().unsqueeze(0).unsqueeze(0).to(DEVICE)  # (1, 1, L)
    p = torch.tensor([[args.gain]], dtype=torch.float32).to(DEVICE)              # (1, 1)

    print(f"[INFO] Inference (gain={args.gain}) ...")
    with torch.no_grad():
        pred_np = model(x, p).squeeze().cpu().numpy()

    # Metriky
    criterion_esr  = auraloss.time.ESRLoss().to(DEVICE)
    criterion_stft = auraloss.freq.MultiResolutionSTFTLoss().to(DEVICE)

    pred_t = torch.from_numpy(pred_np).float().unsqueeze(0).unsqueeze(0).to(DEVICE)
    tgt_t  = torch.from_numpy(target_norm).float().unsqueeze(0).unsqueeze(0).to(DEVICE)

    print(f"\n=== Metriky ===")
    print(f"  ESR:  {criterion_esr(pred_t, tgt_t).item():.4f}")
    print(f"  STFT: {criterion_stft(pred_t, tgt_t).item():.4f}")

    # Uložení v normalizované škále — DI, target i predicted jsou srovnatelně hlasité pro A/B poslech
    basename = os.path.splitext(os.path.basename(args.target_file))[0]
    sf.write(os.path.join(args.output_dir, f"{basename}_di.wav"),        di_norm,     sr)
    sf.write(os.path.join(args.output_dir, f"{basename}_target.wav"),    target_norm, sr)
    sf.write(os.path.join(args.output_dir, f"{basename}_predicted.wav"), pred_np,     sr)

    print(f"\n[OK] Uloženo do '{args.output_dir}/':")
    print(f"     {basename}_di.wav  /  _target.wav  /  _predicted.wav")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint',    type=str,   required=True)
    parser.add_argument('--di_file',       type=str,   required=True)
    parser.add_argument('--target_file',   type=str,   required=True)
    parser.add_argument('--gain',          type=float, required=True, help='Gain param 0.0–1.0 (gain6.wav → 0.6)')
    parser.add_argument('--output_dir',    type=str,   default='audio_validation')
    parser.add_argument('--start_sec',     type=float, default=10.0)
    parser.add_argument('--duration_sec',  type=float, default=15.0)
    parser.add_argument('--layers',        type=int,   default=7)
    parser.add_argument('--hidden_ch',     type=int,   default=32)
    parser.add_argument('--l1_kernel_size',type=int,   default=511)
    args = parser.parse_args()
    main(args)