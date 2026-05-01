"""
Definice architektury neuronového modelu pro emulaci kytarového zesilovače.

Architektura: L-NL(-L)
  - Inspirována fyzikální strukturou analogového zesilovače:
    vstupní EQ → nelineární elektronky → (akustický reprobox)
  - Nelineární jádro (NL) využívá TCN s exponenciální dilatací,
    FiLM kondicionování pro řízení parametrem Gain a Snake aktivaci
    vhodnou pro periodické audio signály

"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm
from torch.utils.checkpoint import checkpoint as grad_checkpoint


class Snake(nn.Module):
    """Aktivační funkce: y = x + sin²(αx) / α
    Lépe modeluje periodické signály než ReLU/GELU — α se síť učí per-kanál.
    """
    def __init__(self, in_features, alpha=1.0):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, in_features, 1) * alpha)  # jeden α per kanál, sdílený přes časovou osu

    def forward(self, x):
        alpha_safe = self.alpha.clamp(min=1e-2)  # ochrana proti dělení nulou při α → 0
        return x + (torch.sin(alpha_safe * x) ** 2) / alpha_safe


class FiLM(nn.Module):
    """Feature-wise Linear Modulation — podmíní features sítě externím parametrem (Gain).
    Lineární vrstva generuje γ (škálování) a β (posun) pro každý kanál zvlášť.
    """
    def __init__(self, num_features, cond_dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(cond_dim, num_features * 2),  # výstup = 2× hidden_ch: první polovina γ, druhá β
            nn.GELU()
        )
        nn.init.zeros_(self.mlp[0].weight)  # inicializace na nulu → vrstva začíná jako identita (γ=0, β=0)
        nn.init.zeros_(self.mlp[0].bias)    # síť se postupně učí reagovat na Gain, nevnáší šum od začátku

    def forward(self, x, p):
        cond = self.mlp(p).unsqueeze(-1)         # p: [B, 1] → [B, 2*hidden_ch, 1]
        gamma, beta = torch.chunk(cond, 2, dim=1)
        return x * (1.0 + gamma) + beta          # modulace: x → x·(1+γ) + β


class TCNBlock(nn.Module):
    """Reziduální blok TCN s kauzální dilated konvolucí + FiLM kondicionováním + Snake aktivací.
    Kauzální padding (pouze zleva) zaručuje, že výstup závisí jen na minulosti — nutné pro RT VST.
    """
    def __init__(self, in_ch, out_ch, dilation, cond_dim, kernel_size=5, use_film=True):
        super().__init__()
        self.dilation = dilation
        self.kernel_size = kernel_size
        self.use_film = use_film

        self.conv = weight_norm(nn.Conv1d(
            in_ch, out_ch, kernel_size,
            dilation=dilation, padding=0  # padding řešen manuálně ve forward — zajišťuje kauzalitu
        ))

        if self.use_film:
            self.film = FiLM(out_ch, cond_dim)

        self.act = Snake(out_ch)
        self.res = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()  # 1×1 projekce jen při změně počtu kanálů

    def forward(self, x, p=None):
        res = self.res(x)

        # Kauzální padding: přidá nuly pouze zleva → vzorek v čase t závisí jen na t a starších
        padding_l = (self.kernel_size - 1) * self.dilation
        out = self.conv(F.pad(x, (padding_l, 0)))

        if self.use_film and p is not None:
            out = self.film(out, p)  # FiLM moduluje features podle aktuálního Gain parametru

        return self.act(out + res), out  # vrací (výstup bloku, skip connection pro globální součet)


class HybridAmpModel(nn.Module):
    """L-NL(-L) architektura pro emulaci kytarového zesilovače.

    Tři bloky:
      L1  — lineární vstupní EQ (trénovatelný FIR filtr, k=511 → 10.6 ms paměti)
      NL  — nelineární jádro: TCN + FiLM podmínění Gainem + Snake aktivace
      (L2  — výstupní reprobox (při tréninku Identity, při nasazení IR filtr bedny))
    """
    def __init__(self, num_layers=5, hidden_ch=32, cond_dim=1, use_checkpointing=False, l1_kernel_size=511):
        super().__init__()
        self.use_checkpointing = use_checkpointing
        self.l1_kernel_size = l1_kernel_size

        # L1: trénovatelný FIR pre-filter (1→1 kanál, bez aktivace → čistě lineární)
        # k=511 = ~10.6 ms při 48 kHz — modeluje tone-stack a vstupní EQ zesilovače
        self.l1_filter = nn.Conv1d(1, 1, kernel_size=l1_kernel_size, padding=0, bias=False)

        # NL: TCN jádro — první vrstva bez dilatace, každá další 2× větší dilation
        self.tcn_layers = nn.ModuleList()
        self.tcn_layers.append(TCNBlock(1, hidden_ch, dilation=1, cond_dim=cond_dim, use_film=True))
        for i in range(1, num_layers):
            self.tcn_layers.append(TCNBlock(hidden_ch, hidden_ch, dilation=2**i, cond_dim=cond_dim, use_film=True))

        # Výstupní část NL: smrští hidden_ch kanálů zpět na 1 mono výstup
        self.nl_out_stage = nn.Sequential(
            nn.Conv1d(hidden_ch, hidden_ch, kernel_size=1),
            Snake(hidden_ch),
            nn.Conv1d(hidden_ch, 1, kernel_size=1)
        )

        # L2: při tréninku průchozí (Identity), nahradí se IR filtrem při nasazení na kombo
        self.l2_filter = nn.Identity()

        self._init_weights()

    def _init_weights(self):  # Kaiming inicializace — lepší konvergence hlubokých sítí než výchozí uniform init.
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='linear')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x, p):
        # Normalizace tvarů — dataset může posílat [B,1,T] nebo [B,1,1,T]
        if x.dim() == 4:
            x = x.squeeze(1)
        if p.dim() == 4:
            p = p.squeeze(-1).squeeze(-1)
        elif p.dim() == 3:
            p = p.squeeze(-1)

        # L1: kauzální padding zleva, pak lineární pre-filter
        x = self.l1_filter(F.pad(x, (self.l1_kernel_size - 1, 0)))

        # NL: průchod TCN bloky, sběr skip connections
        skips = []
        out = x
        for layer in self.tcn_layers:
            if self.use_checkpointing and self.training:
                out, skip = grad_checkpoint(layer, out, p, use_reentrant=False)  # šetří VRAM: přepočítá aktivace místo ukládání
            else:
                out, skip = layer(out, p)
            skips.append(skip)

        # Globální skip sum: průměruje příspěvky všech vrstev (dělení √N stabilizuje gradient)
        out = torch.stack(skips).sum(dim=0) / (len(skips) ** 0.5)
        out = self.nl_out_stage(out)

        # L2: Identity při tréninku, IR filtr reproboxu při nasazení
        return self.l2_filter(out)

    #možnost přidání nahraného reproboxu pro zlepšení kvality modelu - ale naučí se jen jeden reprobox.
    def load_ir_filter(self, ir_tensor):  # Nahradí L2 Identity reálným IR filtrem reproboxu (zamrazí váhy — síť je nepřepíše).
        ir_length = ir_tensor.shape[-1]
        ir_layer = nn.Conv1d(1, 1, kernel_size=ir_length, bias=False, padding='same')
        ir_layer.weight.data = ir_tensor
        ir_layer.weight.requires_grad = False  # IR je fixní fyzické měření, ne trénovatelný parametr
        self.l2_filter = ir_layer
        print(f"L2: načten IR filtr reproboxu ({ir_length} vzorků = {ir_length/48000*1000:.1f} ms)")