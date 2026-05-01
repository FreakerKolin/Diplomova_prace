
"""
Skript sloužící k vypsání výsledků daného modelu. 
Použití: přepsat path (druhý řádek kódu)
"""
import json, os

path = "results/results_LANEY_7L_TEST_QUARANTINED.json"
r = json.load(open(path))
hist = r.get("history", {})
vl = hist.get("val_loss", [])
ve = hist.get("val_esr", [])
lr = hist.get("lr", [])

print("=== TOP-LEVEL KEYS ===")
for k, v in r.items():
    if k != "history":
        print(f"  {k}: {v}")

print(f"\n=== TRENINK ===")
print(f"  Epochs:          {len(vl)}")
print(f"  Total time:      {r.get('total_time_sec',0)/3600:.2f} h")
print(f"  Avg epoch time:  {r.get('avg_epoch_time_sec',0):.1f} s")

print(f"\n=== LEARNING RATE SCHEDULE ===")
prev_lr = None
for i, l in enumerate(lr):
    if l != prev_lr:
        print(f"  Epoch {i+1:3d}: LR = {l:.2e}")
        prev_lr = l

print(f"\n=== BEST RESULTS ===")
best_idx = vl.index(min(vl))
print(f"  Best epoch:    {best_idx+1}")
print(f"  Best val_loss: {vl[best_idx]:.4f}")
print(f"  Best val_esr:  {ve[best_idx]:.4f}")
print(f"  Last val_loss: {vl[-1]:.4f}")
print(f"  Last val_esr:  {ve[-1]:.4f}")
