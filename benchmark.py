"""
Benchmark real-time zátěže modelu HybridAmpModel.
Měří čas výpočtu jednoho audio bufferu na CPU a porovnává ho s dostupným časem při dané velikosti bufferu.
Použití:
    python benchmark.py --run_name --layers 
"""
import json
import os
import torch
import time
import argparse
import platform
from model import HybridAmpModel

torch.set_num_threads(1)  # simuluje reálné podmínky DAW – jedno vlákno pro audio

def get_params(model):  # Vrátí počet trénovatelných parametrů modelu.
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def profile_iteration(model, b_size, device):  # Změří průměrný čas zpracování jednoho bufferu (v ms) přes 1000 iterací.
    input_tensor = torch.randn(1, 1, b_size).to(device)
    p_tensor = torch.full((1, 1), 0.5).to(device)

    for _ in range(20):  # zahřívací kolo – stabilizuje CPU cache a clock před měřením
        _ = model(input_tensor, p_tensor)

    num_iter = 1000
    start = time.perf_counter()
    with torch.no_grad():  # vypne gradient výpočty – v RT inferenci nejsou potřeba
        for _ in range(num_iter):
            _ = model(input_tensor, p_tensor)

    t_proc = ((time.perf_counter() - start) / num_iter) * 1000  # průměrný čas na buffer v ms
    return t_proc

def main(args):  # Načte model, otestuje ho pro čtyři velikosti bufferu a výsledky uloží do TXT.
    buffers = [64, 128, 256, 512]   # testované velikosti bufferu v vzorcích
    fs = 48000                       # vzorkovací frekvence
    device = torch.device("cpu")    # RT audio běží na CPU, ne GPU
    run_name = args.run_name

    os.makedirs("results", exist_ok=True)
    output_lines = []

    def log(text):  # vypíše řádek do konzole a zároveň ho uloží pro export do TXT
        print(text)
        output_lines.append(text)

    log(f"\n{'='*110}")
    log(f" BENCHMARK: TEST REAL-TIME ZÁTĚŽE (FS: {fs/1000}kHz)")
    log(f"{'='*110}")

    try:
        model = HybridAmpModel(num_layers=args.layers, hidden_ch=32).to(device)
        
        weight_path = os.path.join("model_weights", f"best_model_{run_name}.pth")
        if os.path.exists(weight_path):  # pokud existují váhy, načte je – benchmark s reálnými vahami je přesnější
            model.load_state_dict(torch.load(weight_path, map_location=device, weights_only=True))
            
        model.eval()  # inference režim – vypne dropout a batch norm statistiky
        p_count = get_params(model)
    except Exception as e:
        log(f"\n Nelze načíst model: {e}")
        return

    # Načte nejlepší val loss z JSON pro informativní výpis – benchmark samotný ho nepotřebuje
    loss_file = os.path.join("results", f"results_{run_name}.json")
    loss_val = "N/A"
    if os.path.exists(loss_file):
        with open(loss_file, "r") as f:
            loss_val = f"{json.load(f).get('best_val_loss', 0):.6f}"

    log(f"\n MODEL: {run_name.upper()} ({args.layers} vrstev) | Parametry: {p_count:,} | Nejlepší Val Loss: {loss_val}")
    log(f"CPU: {platform.processor()}")
    log(f"{'-'*110}")
    log(f"{'Buffer':<10} | {'Latence Buff':<15} | {'Čas Výpočtu':<15} | {'Celková Latence':<18} | {'Zátěž CPU':<12} | {'Status'}")
    log(f"{'-'*110}")

    best_rt_buffer = None

    for b in buffers:
        t_proc = profile_iteration(model, b, device)
        l_buff = (b / fs) * 1000        # čas dostupný pro zpracování bufferu (ms) = buffer / fs
        l_total = l_buff + t_proc        # celková latence = buffer latence + čas výpočtu
        load = (t_proc / l_buff) * 100  # vytížení CPU v % – nad 100 % hrozí výpadky zvuku

        if load < 70:
            status = "BEZPEČNÝ RT"
            if best_rt_buffer is None: best_rt_buffer = b
        elif load < 100:
            status = "RIZIKOVÝ RT"
            if best_rt_buffer is None: best_rt_buffer = b
        else:
            status = "VÝPADKY"

        log(f"{b:<10} | {l_buff:>10.2f} ms | {t_proc:>10.2f} ms | {l_total:>13.2f} ms | {load:>10.1f}% | {status}")

    if best_rt_buffer:
        log(f"Závěr: Vhodné pro hraní v reálném čase od velikosti bufferu {best_rt_buffer}.")
    else:
        log(f"Závěr: Hardware NEZVLÁDNE tento model v reálném čase.")

    log(f"\n{'='*110}")

    # Uloží celý výpis do TXT souboru vedle ostatních výsledků
    output_path = os.path.join("results", f"benchmark_results_{run_name}.txt")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(output_lines))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--run_name', type=str, default='hybrid_test', help='Jméno testovaného modelu')
    parser.add_argument('--layers', type=int, default=5, help='Počet vrstev TCN sítě')
    args = parser.parse_args()
    
    main(args)