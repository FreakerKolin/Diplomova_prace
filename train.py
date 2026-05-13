"""
Trénovací smyčka pro HybridAmpModel

Kombinuje dvě loss funkce:
  - ESR  (Error-to-Signal Ratio) — časová doména s pre-emphasis, citlivá na zvukovou podobnost
  - STFT (Multi-Resolution)      — frekvenční doména, hlídá spektrální charakter

Checkpoint se ukládá podle val_esr (ne val_loss) — val_loss je mix ESR+STFT
a při warmupovém nárůstu alpha by se zdál uměle nízký v raných epochách.
python train.py --run_name LANEY_5L_TESTIKOS --data_dir DATASET_LANEY_ALIGNED --layers 5 --epochs 50 --batch_size 64 --taps_per_file 1024 --lr 5e-5 --esr_weight 0.3 --pre_emphasis 0.4  --lr_patience 25 --early_stop_patience 80
Použití:
python train.py {všechny parametry v kódu dole}


"""

import argparse
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import auraloss
import os
import json
import time
import multiprocessing
from tqdm import tqdm

from model import HybridAmpModel
from dataset import AudioPotDataset

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu") #načtení GPU 

SEGMENT_LEN = 16384  # ~340 ms při 48 kHz — dost dlouhé pro zachycení basových frekvencí
HIDDEN_CH   = 32

# Výchozí váhy loss funkce — parametr --esr_weight umožňuje přepsat
TARGET_ALPHA_ESR  = 0.1   # váha ESR (time-domain)
TARGET_BETA_STFT  = 0.9   # váha STFT (freq-domain), vždy 1 - alpha

# Pre-emphasis koeficient: parametr --pre_emphasis umožňuje přepsat 
# Doporučení: 0.85 pro digital (VST efekty), 0.4 pro analog (HF šum by dominoval)
PRE_EMPHASIS_COEFF = 0.85


def apply_pre_emphasis(x, coeff):  # y[n] = x[n] - coeff·x[n-1] — zdůrazní vysoké frekvence před výpočtem ESR.
    return torch.cat([x[..., :1], x[..., 1:] - coeff * x[..., :-1]], dim=-1)

# Pojistka proti pádu PC - Uloží stav tréninku do JSON. Voláno každých 10 epoch i na konci
def save_history(json_path, best_val_loss, best_val_esr, best_epoch, total_time, epoch, history):
    with open(json_path, "w") as f:
        json.dump({
            "best_val_loss": best_val_loss,
            "best_val_esr": best_val_esr,
            "best_epoch": best_epoch,
            "total_time_sec": total_time,
            "avg_epoch_time_sec": total_time / (epoch + 1) if epoch >= 0 else 0,
            "epochs_completed": epoch + 1,
            "history": history,
        }, f)


def train(args):  # Hlavní trénovací funkce — inicializuje data, model, optimizer a spustí smyčku.
    global TARGET_ALPHA_ESR, TARGET_BETA_STFT
    if args.esr_weight is not None:
        TARGET_ALPHA_ESR = args.esr_weight
        TARGET_BETA_STFT = 1.0 - args.esr_weight
        print(f"[CONFIG] ESR weight = {TARGET_ALPHA_ESR}, STFT weight = {TARGET_BETA_STFT}")

    pre_emphasis_coeff = args.pre_emphasis if args.pre_emphasis is not None else PRE_EMPHASIS_COEFF
    print(f"[CONFIG] PRE_EMPHASIS_COEFF = {pre_emphasis_coeff}")
    print(f"[CONFIG] L1 kernel size = {args.l1_kernel_size}")

    os.makedirs("model_weights", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    # --- DATA ---
    # Chronologický split (80/20) v AudioPotDataset zabraňuje data leakage ze sousedních segmentů
    train_dataset = AudioPotDataset(
        root_dir=args.data_dir, segment_len=SEGMENT_LEN,
        taps_per_file=args.taps_per_file, split="train",
        max_audio_sec=args.max_audio_sec,
    )
    val_dataset = AudioPotDataset(
        root_dir=args.data_dir, segment_len=SEGMENT_LEN,
        taps_per_file=max(1, args.taps_per_file // 4),  # val stačí méně segmentů než train
        split="val", max_audio_sec=args.max_audio_sec,
    )

    num_workers = max(1, multiprocessing.cpu_count() - 2)  # zanechá 2 jádra OS, zbytek na loading

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_dataset,   batch_size=args.batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)

    # --- MODEL ---
    model = HybridAmpModel(
        num_layers=args.layers, hidden_ch=HIDDEN_CH,
        l1_kernel_size=args.l1_kernel_size,
        use_checkpointing=args.gradient_checkpointing,  # šetří VRAM za cenu ~30 % delšího tréninku
    ).to(DEVICE)

    criterion_stft = auraloss.freq.MultiResolutionSTFTLoss().to(DEVICE)
    criterion_esr  = auraloss.time.ESRLoss().to(DEVICE)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=args.lr_patience, factor=0.5,
        min_lr=5e-6  # pod 5e-6 se model v podstatě přestane učit
    )

    best_val_esr  = float('inf')
    best_val_loss = float('inf')  # jen pro JSON log, ukládá podle val_esr
    best_epoch    = -1
    epochs_without_improvement = 0
    history = {"train_loss": [], "val_loss": [], "val_esr": [], "lr": []}

    save_path = os.path.join("model_weights", f"best_model_{args.run_name}.pth")
    json_path = os.path.join("results",       f"results_{args.run_name}.json")

    # Resume: při přerušeném tréninku - načte váhy z checkpointu, optimizer se resetuje
    is_resume = args.resume_from is not None
    if is_resume:
        if os.path.exists(args.resume_from):
            model.load_state_dict(torch.load(args.resume_from, map_location=DEVICE))
            print(f"[RESUME] Načteny váhy z: {args.resume_from}")
            print(f"[RESUME] LR = {args.lr}, warmup VYPNUT (model je v cílové distribuci)")
        else:
            print(f"[CHYBA] Checkpoint nenalezen: {args.resume_from}")
            return

    warmup_epochs = 0 if is_resume else 10  # warmup jen pro cold-start: při resume by rozhodil natrénované váhy

    start_time = time.time()

    # --- TRÉNOVACÍ SMYČKA ---
    for epoch in range(args.epochs):
        # Postupné navyšování ESR alpha během warmup epoch — brání dominanci ESR na začátku tréninku
        current_alpha = TARGET_ALPHA_ESR * min(1.0, (epoch + 1) / warmup_epochs) if warmup_epochs > 0 else TARGET_ALPHA_ESR

        model.train()
        train_loss = 0
        pbar = tqdm(train_loader, desc=f"Epocha {epoch+1}/{args.epochs} [{args.run_name.upper()}] ESR_w={current_alpha:.3f}")

        for x, y, p in pbar:
            x, y, p = x.to(DEVICE), y.to(DEVICE), p.to(DEVICE)

            optimizer.zero_grad()
            y_hat = model(x, p)

            # Pre-emphasis jen pro ESR (time-domain) — STFT loss si frekvence řeší interně
            y_hat_pe  = apply_pre_emphasis(y_hat, pre_emphasis_coeff)
            y_pe      = apply_pre_emphasis(y,     pre_emphasis_coeff)
            loss_esr  = criterion_esr(y_hat_pe, y_pe)
            loss_stft = criterion_stft(y_hat, y)
            loss      = (current_alpha * loss_esr) + (TARGET_BETA_STFT * loss_stft)

            if not torch.isfinite(loss):
                continue  # přeskoč batch s NaN/Inf

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)  # ochrana proti gradient explozi
            optimizer.step()

            train_loss += loss.item()
            pbar.set_postfix(loss=loss.item())

        # --- VALIDACE ---
        model.eval()
        val_loss = 0
        val_esr_only = 0
        with torch.no_grad():
            for x, y, p in val_loader:
                x, y, p = x.to(DEVICE), y.to(DEVICE), p.to(DEVICE)
                y_hat = model(x, p)

                y_hat_pe = apply_pre_emphasis(y_hat, pre_emphasis_coeff)
                y_pe     = apply_pre_emphasis(y,     pre_emphasis_coeff)
                raw_esr  = criterion_esr(y_hat_pe, y_pe)
                val_esr_only += raw_esr.item()

                # val_loss počítá s fixní target alpha (ne warmup current_alpha) —
                # jinak by val_loss v epoch 1 vypadal uměle nízko a ukládal se špatný checkpoint
                val_loss += (TARGET_ALPHA_ESR * raw_esr + TARGET_BETA_STFT * criterion_stft(y_hat, y)).item()

        avg_train_loss = train_loss    / len(train_loader)
        avg_val_loss   = val_loss      / len(val_loader)
        avg_val_esr    = val_esr_only  / len(val_loader)
        current_lr     = optimizer.param_groups[0]['lr']

        print(f"Epocha {epoch+1}: Train={avg_train_loss:.6f} | Val={avg_val_loss:.6f} | ESR={avg_val_esr:.6f} | LR={current_lr:.2e}")

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["val_esr"].append(avg_val_esr)
        history["lr"].append(current_lr)

        # Checkpoint podle val_esr (primární metrika zvukové podobnosti)
        if avg_val_esr < best_val_esr:
            best_val_esr  = avg_val_esr
            best_val_loss = avg_val_loss
            best_epoch    = epoch + 1
            torch.save(model.state_dict(), save_path)
            epochs_without_improvement = 0
            print(f"  Nový best val_esr = {best_val_esr:.6f} (epoch {best_epoch}) → uloženo")
        else:
            epochs_without_improvement += 1

        scheduler.step(avg_val_esr)  # LR scheduler řízen val_esr — zabrání falešným dropům kvůli STFT fluktuacím

        if (epoch + 1) % 10 == 0:  # pojistka - periodický zápis každých 10 epoch 
            save_history(json_path, best_val_loss, best_val_esr, best_epoch,
                         time.time() - start_time, epoch, history)

        if epochs_without_improvement >= args.early_stop_patience:
            print(f"--- Early stop po {epoch+1} epochách ---")
            break

    # --- VÝSLEDKY ---
    total_time = time.time() - start_time
    save_history(json_path, best_val_loss, best_val_esr, best_epoch, total_time, epoch, history)
    print(f"Trénink dokončen → {json_path}")
    print(f"Nejlepší: epoch {best_epoch}, val_esr={best_val_esr:.6f}, val_loss={best_val_loss:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--run_name',               type=str,   default='hybrid_test')
    parser.add_argument('--layers',                 type=int,   default=7,     help='Počet TCN vrstev')
    parser.add_argument('--epochs',                 type=int,   default=500)
    parser.add_argument('--batch_size',             type=int,   default=64)
    parser.add_argument('--taps_per_file',          type=int,   default=1024)
    parser.add_argument('--lr',                     type=float, default=5e-5)
    parser.add_argument('--weight_decay',           type=float, default=1e-3)
    parser.add_argument('--lr_patience',            type=int,   default=30,    help='Epoch bez zlepšení před snížením LR')
    parser.add_argument('--early_stop_patience',    type=int,   default=100)
    parser.add_argument('--data_dir',               type=str,   default='DATASET_LANEY')
    parser.add_argument('--gradient_checkpointing', action='store_true',       help='Sníží VRAM výměnou za ~30 %% delší trénink')
    parser.add_argument('--esr_weight',             type=float, default=None,  help='Váha ESR loss (default 0.1, pro analog doporučeno 0.3)')
    parser.add_argument('--resume_from',            type=str,   default=None,  help='Cesta k .pth pro pokračování (optimizer se resetuje, warmup vypnut)')
    parser.add_argument('--pre_emphasis',           type=float, default=None,  help='Pre-emphasis koef (default 0.85, pro analog 0.4)')
    parser.add_argument('--max_audio_sec',          type=float, default=None,  help='Ořízne nahrávky na X sekund (proti clock driftu)')
    parser.add_argument('--l1_kernel_size',         type=int,   default=511,   help='L1 pre-filter kernel (511=10.6ms, musí sedět s --resume_from checkpointem)')
    parser.add_argument('--grad_clip',              type=float, default=1.0,   help='Max gradient norm (snížit na 0.5 při gradient explozi)')
    args = parser.parse_args()

    train(args)