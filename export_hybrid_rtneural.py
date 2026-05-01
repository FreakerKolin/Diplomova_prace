"""
Export natrénovaného HybridAmpModel do JSON formátu pro knihovnu RTNeural (C++ VST plugin).

Strategie:
  1. Baking weight normalization (weight_g + weight_v → standardní váhy)
  2. Serializace všech vah do strukturovaného JSON (metadata + l1 + TCN bloky + output stage)
  3. C++ loader v pluginu přečte tento JSON a rekonstruuje model bez PyTorche

Použití:
    python export_hybrid_rtneural.py --model_path {vypiš}
"""

import argparse
import torch
import json
import os
from model import HybridAmpModel

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # zajistí, že relativní cesty fungují odkudkoli


def bake_weight_norm(state_dict, prefix):
    """Převede weight_norm parametrizaci na standardní váhy: w = g * v / ||v||  pro možnost použití knihovny RTNeural

    PyTorch weight_norm neukládá výsledné váhy přímo — ukládá zvlášť:
      - weight_g (škálování, skalár per output channel)
      - weight_v (směrový vektor)
    RTNeural žádnou weight_norm nezná, potřebuje hotové váhy → musíme je "upéct".
    """
    key_g = f"{prefix}.parametrizations.weight.original0"
    key_v = f"{prefix}.parametrizations.weight.original1"

    if key_g in state_dict and key_v in state_dict:
        g = state_dict[key_g]
        v = state_dict[key_v]
        norm = torch.norm(v, dim=list(range(1, v.dim())), keepdim=True)  # normalizace přes in_ch a kernel dimenze
        return g * v / (norm + 1e-12)

    # Fallback pro starší formát weight_norm (torch < 2.0)
    key_g_old = f"{prefix}.weight_g"
    key_v_old = f"{prefix}.weight_v"
    if key_g_old in state_dict and key_v_old in state_dict:
        g = state_dict[key_g_old]
        v = state_dict[key_v_old]
        norm = torch.norm(v, dim=list(range(1, v.dim())), keepdim=True)
        return g * v / (norm + 1e-12)

    # Žádná weight normalization — vrátit váhu přímo
    key_w = f"{prefix}.weight"
    if key_w in state_dict:
        return state_dict[key_w]

    raise KeyError(f"Nenalezeny váhy pro prefix '{prefix}'. Dostupné klíče: {[k for k in state_dict if prefix in k]}")


def export_model(model_path, num_layers, hidden_ch, kernel_size, output_path):  # Načte checkpoint, serializuje všechny váhy do JSON a uloží výstup.
    model = HybridAmpModel(num_layers=num_layers, hidden_ch=hidden_ch)
    state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    result = {
        "metadata": {  # C++ loader čte metadata jako první — rekonstruuje z nich rozměry tensorů
            "num_layers": num_layers,
            "hidden_ch": hidden_ch,
            "kernel_size": kernel_size,
            "cond_dim": 1,
            "sample_rate": 48000,
            "l1_kernel_size": model.l1_kernel_size
        }
    }

    # L1 pre-filter — lineární FIR filtr před TCN (odstraní DC, kondicionuje signál)
    result["l1_filter"] = {
        "weight": model.l1_filter.weight.detach().tolist()
    }

    # TCN bloky — každý blok = dilated conv + FiLM conditioning + Snake aktivace + residual
    tcn_blocks = []
    for i, layer in enumerate(model.tcn_layers):
        block = {}

        w_baked = bake_weight_norm(state_dict, f"tcn_layers.{i}.conv")  # weight_norm → standardní váhy
        block["conv"] = {
            "weight": w_baked.detach().tolist(),
            "bias": state_dict[f"tcn_layers.{i}.conv.bias"].detach().tolist()
        }
        block["dilation"] = layer.dilation  # dilation roste exponenciálně (1, 2, 4, 8, ...) → receptivní pole

        if layer.use_film:  # FiLM: lineární vrstva 1→2*hidden_ch (gamma + beta pro každý kanál)
            block["film"] = {
                "linear_weight": state_dict[f"tcn_layers.{i}.film.mlp.0.weight"].detach().tolist(),
                "linear_bias":   state_dict[f"tcn_layers.{i}.film.mlp.0.bias"].detach().tolist()
            }

        block["snake_alpha"] = state_dict[f"tcn_layers.{i}.act.alpha"].detach().squeeze().tolist()  # Snake: y = x + sin²(αx)/α

        res_w_key = f"tcn_layers.{i}.res.weight"
        if res_w_key in state_dict:
            block["residual_conv"] = {  # 1×1 projekce když se mění počet kanálů
                "weight": state_dict[res_w_key].detach().tolist(),
                "bias":   state_dict[f"tcn_layers.{i}.res.bias"].detach().tolist()
            }
        else:
            block["residual_conv"] = None  # identita — in_ch == out_ch, přičítáme přímo

        tcn_blocks.append(block)

    result["tcn_blocks"] = tcn_blocks

    # Output stage: Conv1d → Snake → Conv1d (smrští hidden_ch kanálů na 1 výstup)
    result["output_stage"] = {
        "conv1": {
            "weight": state_dict["nl_out_stage.0.weight"].detach().tolist(),
            "bias":   state_dict["nl_out_stage.0.bias"].detach().tolist()
        },
        "snake_alpha": state_dict["nl_out_stage.1.alpha"].detach().squeeze().tolist(),
        "conv2": {
            "weight": state_dict["nl_out_stage.2.weight"].detach().tolist(),
            "bias":   state_dict["nl_out_stage.2.bias"].detach().tolist()
        }
    }

    with open(output_path, "w") as f:
        json.dump(result, f)

    file_size = os.path.getsize(output_path) / 1024
    print(f"Export dokoncen: {output_path} ({file_size:.1f} KB)")
    print(f"  Vrstvy: {num_layers}, Hidden: {hidden_ch}, Kernel: {kernel_size}")
    print(f"  TCN bloky: {len(tcn_blocks)}")

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export HybridAmpModel do RTNeural JSON")
    parser.add_argument("--model_path",  type=str, required=True, help="Cesta k .pth souboru")
    parser.add_argument("--layers",      type=int, default=7,    help="Pocet TCN vrstev")
    parser.add_argument("--hidden_ch",   type=int, default=32,   help="Pocet skrytych kanalu")
    parser.add_argument("--kernel_size", type=int, default=5,    help="Velikost kernelu")
    parser.add_argument("--output",      type=str, default=None, help="Vystupni JSON cesta")
    args = parser.parse_args()

    if args.output is None:
        args.output = args.model_path.replace(".pth", "_rtneural.json")  # automatický název pokud není zadán

    export_model(args.model_path, args.layers, args.hidden_ch, args.kernel_size, args.output)