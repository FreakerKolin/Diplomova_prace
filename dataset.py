"""
Dataset pro načítání spárovaných audio souborů (DI vstup + zesílený výstup) s parametrem Gain.
Očekávaný formát: {prefix}_DI.wav + {prefix}_gainX.wav (X = 2,4,6,8,10 → parametr 0.2–1.0).
Implementuje chronologické rozdělení Train/Val a RMS normalizaci.
"""
import os
import torch
import soundfile as sf
import random
from torch.utils.data import Dataset
from tqdm import tqdm


class AudioPotDataset(Dataset):
    """Načte audio páry do RAM a při každém getitem vrátí náhodný segment."""

    def __init__(self, root_dir, segment_len=16384, taps_per_file=256, split="train", split_ratio=0.8, max_audio_sec=None):
        self.segment_len = segment_len
        self.taps_per_file = taps_per_file  # kolik náhodných segmentů se vyřeže z jednoho souboru za epochu
        self.split = split
        self.split_ratio = split_ratio
        self.max_audio_sec = max_audio_sec  # ořízne dlouhé analog nahrávky kvůli clock driftu
        self.data_cache = []

        dirs_to_scan = self._collect_dirs(root_dir)  # zjistí, jestli jde o jeden dataset nebo MIX více složek

        for d in dirs_to_scan:
            all_files = [f for f in os.listdir(d) if f.endswith('.wav')]
            if any(f.endswith('_DI.wav') for f in all_files):
                self._load_audio_pairs(d, all_files)
            else:
                print(f"[WARN] Přeskakuji '{d}' — nejsou tam žádné *_DI.wav soubory.")

        if len(self.data_cache) == 0:
            raise FileNotFoundError(
                f"Žádné použitelné audio páry nenalezeny v '{root_dir}'. "
                "Adresář musí obsahovat '{prefix}_DI.wav' + '{prefix}_gain*.wav'."
            )

        print(f"[{split.upper()}] Celkem {len(self.data_cache)} párů (vstup, výstup) načteno do RAM.")

    def _collect_dirs(self, root_dir):  # Vrátí [root_dir] pokud v něm jsou WAV soubory přímo, jinak vrátí seznam podadresářů (MIX mód).
        root_wavs = [f for f in os.listdir(root_dir) if f.endswith('.wav')]
        if root_wavs:
            return [root_dir]

        subdirs = []
        for entry in sorted(os.listdir(root_dir)):
            full = os.path.join(root_dir, entry)
            if os.path.isdir(full):
                wavs = [f for f in os.listdir(full) if f.endswith('.wav')]
                if wavs:
                    subdirs.append(full)

        if subdirs:
            print(f"[INFO] MIX mód: nalezeno {len(subdirs)} podadresářů: {[os.path.basename(d) for d in subdirs]}")
        return subdirs

    def _load_audio_pairs(self, root_dir, all_files):  # Načte páry ve formátu {prefix}_DI.wav + {prefix}_gainX.wav. Podporuje více session (prefixů) v jedné složce.
        di_files = sorted([f for f in all_files if f.endswith('_DI.wav')])
        total_pairs = sum(
            len([f for f in all_files if f.startswith(di.replace('_DI.wav', '_gain'))])
            for di in di_files
        )
        print(f"[{self.split.upper()}] {len(di_files)} DI souborů, celkem {total_pairs} gain párů")

        for di_file in di_files:
            prefix = di_file.replace('_DI.wav', '')
            gain_files = sorted([f for f in all_files if f.startswith(prefix + '_gain')])

            if not gain_files:
                print(f"[WARN] Žádné gain soubory pro '{di_file}', přeskakuji.")
                continue

            x_raw = self._load_mono(os.path.join(root_dir, di_file))

            for target_file in tqdm(gain_files, desc=f"Načítám {prefix} ({self.split})"):
                y_raw = self._load_mono(os.path.join(root_dir, target_file))

                try:
                    gain_str = target_file.split('_gain')[-1].replace('.wav', '')
                    param_val = float(gain_str) / 10.0  # převod názvu souboru na číslo 0.0–1.0 (gain10 → 1.0)
                except ValueError:
                    param_val = 0.5

                self._add_pair(x_raw, y_raw, param_val, target_file)

    def _load_mono(self, path):  # Načte WAV soubor a převede na mono tensor tvaru (1, samples).
        data, _ = sf.read(path, dtype='float32', always_2d=True)
        audio = torch.from_numpy(data.T)  # soundfile vrací (samples, channels) → transponuje na (channels, samples)
        if audio.shape[0] > 1:
            audio = audio.mean(dim=0, keepdim=True)
        return audio


    def _add_pair(self, x_raw, y_raw, param_val, filename):  # Provede preprocessing páru (DC removal, RMS normalizace, chronologický split) a uloží ho do data_cache.
        min_len = min(x_raw.shape[1], y_raw.shape[1])

        if self.max_audio_sec is not None:
            max_samples = int(self.max_audio_sec * 48000)
            min_len = min(min_len, max_samples)  # ořízne nahrávku dřív, než se clock drift stane problémem

        x_synced = x_raw[:, :min_len]
        y_synced = y_raw[:, :min_len]

        x_synced = x_synced - torch.mean(x_synced)  # DC removal — analogové obvody mají klidový offset
        y_synced = y_synced - torch.mean(y_synced)

        # RMS normalizace: DI se škáluje na -18 dBFS, amp stejným faktorem → zachová se gain-staging vztah.
        # Záměrně bez clip protection — amp může přesáhnout 1.0, float32 a loss funkce to zvládnou.
        TARGET_RMS = 10 ** (-18.0 / 20.0)  # ≈ 0.1259
        rms_x = torch.sqrt(torch.mean(x_synced ** 2) + 1e-12)
        scale = TARGET_RMS / rms_x
        x_synced = x_synced * scale
        y_synced = y_synced * scale  # amp škálujeme STEJNÝM faktorem jako DI, ne samostatně

        split_idx = int(min_len * self.split_ratio)  # chronologický split: prvních 80 % = train, zbytek = val

        if self.split == "train":
            x_final = x_synced[:, :split_idx]
            y_final = y_synced[:, :split_idx]
        elif self.split == "val":
            x_final = x_synced[:, split_idx:]
            y_final = y_synced[:, split_idx:]
        else:
            raise ValueError("Argument 'split' musí být 'train' nebo 'val'")

        self.data_cache.append({
            'x': x_final,
            'y': y_final,
            'p': param_val,
            'filename': filename
        })

    def __len__(self):  # Celkový počet vzorků = počet souborů × taps_per_file (kolik segmentů se z každého souboru vyřeže za epochu).
        return len(self.data_cache) * self.taps_per_file

    def __getitem__(self, idx):  # Vrátí jeden náhodný segment (x, y, gain_param). Opakuje výběr až 20×, dokud nenajde nenulový segment.
        file_idx = idx // self.taps_per_file
        file_data = self.data_cache[file_idx]

        x, y = file_data['x'], file_data['y']
        min_len = x.shape[1]
        half_req = self.segment_len // 2

        BOUNDARY_MARGIN = 4800  # 100 ms @ 48 kHz — vyhne se hranám chunků kde může být skoková nespojitost

        if min_len < self.segment_len:
            raise ValueError(f"Segment souboru je příliš krátký ({min_len} vzorků).")

        lo = half_req + BOUNDARY_MARGIN
        hi = min_len - half_req - 1 - BOUNDARY_MARGIN
        if lo >= hi:
            lo, hi = half_req, min_len - half_req - 1  # fallback pro velmi krátké soubory

        silence_threshold = 1e-3
        max_retries = 20

        for _ in range(max_retries):
            center = random.randint(lo, hi)
            start  = center - half_req
            end    = start + self.segment_len

            x_seg = x[:, start:end]
            y_seg = y[:, start:end]

            if torch.max(torch.abs(y_seg)) > silence_threshold:  # zahodí tiché segmenty (pauzy ve hře)
                return x_seg.float(), y_seg.float(), torch.tensor([file_data['p']], dtype=torch.float32)

        return x_seg.float(), y_seg.float(), torch.tensor([file_data['p']], dtype=torch.float32)  # fallback po max_retries