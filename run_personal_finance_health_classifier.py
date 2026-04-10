#!/usr/bin/env python3
# =========================================================
# Model  115: Personal Finance Health Classifier
# Domain : Finance & Crypto
# File   : personal_finance_health_classifier.onnx
# Output : fin_health_score
# =========================================================
# Scores overall personal financial health from budgeting, debt, savings, and income signals.
#
# Input features (shape [1, 5]):
#   [0] debt_to_income                 — Monthly debt / monthly income
#   [1] savings_rate_inv               — 1 - monthly_savings/income
#   [2] overdraft_frequency            — Overdraft events per month / 5
#   [3] bill_arrears                   — Bills in arrears 0 or 1
#   [4] discretionary_overspend        — Discretionary overspend fraction
#
# Score < 0.5 → FINANCIALLY HEALTHY ✅
# Score ≥ 0.5 → FINANCIALLY STRESSED 🔴
#
# Run : py run_personal_finance_health_classifier.py
# Need: pip install onnxruntime numpy
# =========================================================

import numpy as np
import onnxruntime as rt
import os

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "personal_finance_health_classifier.onnx")

print(f"\nLoading personal_finance_health_classifier.onnx ...")
session = rt.InferenceSession(MODEL_PATH)
print("Model ready!\n")

def predict(values: list) -> dict:
    """Run inference. Pass a list of 5 floats."""
    x = np.array([values], dtype=np.float32)
    score = float(session.run(None, {"features": x})[0][0][0])
    label = "FINANCIALLY STRESSED 🔴" if score >= 0.5 else "FINANCIALLY HEALTHY ✅"
    conf  = score if score >= 0.5 else 1 - score
    bar   = "█" * int(conf * 20) + "░" * (20 - int(conf * 20))
    return {"score": score, "label": label, "confidence": conf, "bar": bar}

def show(result, values, label=""):
    if label: print(f"  Scenario   : {label}")
    print(f"  Input      : {values}")
    print(f"  Result     : {result['label']}")
    print(f"  Confidence : [{result['bar']}] {result['confidence']*100:.1f}%")
    print(f"  Raw score  : {result['score']:.4f}")
    print()

# ── Demo ──────────────────────────────────────────────────
print("=" * 58)
print(f"  Personal Finance Health Classifier — Demo")
print("=" * 58 + "\n")

samples = [
    {"label": "Saver no debt", "values": [0.1, 0.0, 0.0, 0.0, 0.0], "expected": "HEALTHY"},
    {"label": "Over-leveraged chronic overspender", "values": [0.9, 0.9, 0.8, 1.0, 0.9], "expected": "STRESSED"},
    {"label": "Average consumer", "values": [0.4, 0.5, 0.2, 0.0, 0.4], "expected": "STRESSED"},
]
for s in samples:
    show(predict(s["values"]), s["values"], s["label"])

# ── Interactive ───────────────────────────────────────────
print("✏️  Type 5 comma-separated values (or 'quit'):")
print(f"   Features: debt_to_income, savings_rate_inv, overdraft_frequency, bill_arrears, discretionary_overspend\n")
while True:
    raw = input("   > ").strip()
    if raw.lower() in ("quit","exit","q"): break
    if not raw: continue
    try:
        vals = [float(x) for x in raw.split(",")]
        if len(vals) != 5: print(f"   Need exactly 5 values\n"); continue
        show(predict(vals), vals)
    except ValueError:
        print("   Numbers only, please\n")
