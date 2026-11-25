"""
Evaluasi eksperimen: HYP ditentukan dengan kriteria voltase (Sokolow-Lyon & Cornell),
sisanya (NORM, MI, STTC, CD) dari model 4 kelas.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import wfdb
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from tqdm import tqdm

_HERE = os.path.dirname(os.path.abspath(__file__))
_APP_DIR = os.path.join(_HERE, "App")
for _p in (_HERE, _APP_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config import PTBXLConfig
from labels import load_ptbxl_metadata, split_by_fold
from dataset import build_dataloaders
from model import build_model
from ecg_findings import analyze_findings

SL_CLINICAL = 3.5          # mV
CORNELL_CLINICAL = 2.8     # mV (laki-laki); perempuan 2.0 -> setara +0.8 mV pada skor "adjusted"
FEMALE_OFFSET = 0.8


# ----------------------------------------------------------------------------
# fitur voltase
# ----------------------------------------------------------------------------
def extract_features(df, root, sr, cache_path):
    if cache_path and os.path.exists(cache_path):
        cached = pd.read_csv(cache_path, index_col=0)
        if set(df.index).issubset(set(cached.index)):
            print(f"[rule] pakai cache fitur: {cache_path}")
            return cached.loc[df.index]

    rows = []
    for ecg_id, r in tqdm(df.iterrows(), total=len(df), desc=f"Fitur voltase ({sr} Hz)"):
        rel = r["filename_lr"] if sr == 100 else r["filename_hr"]
        SL = C = np.nan
        ok = 0
        try:
            sig, meta = wfdb.rdsamp(os.path.join(root, rel))
            f = analyze_findings(np.nan_to_num(sig), meta["fs"])
            if f.get("ok") and f["hyp"].get("available"):
                SL = f["hyp"].get("SL", np.nan)
                C = f["hyp"].get("Cornell", np.nan)
                ok = 1
        except Exception:
            pass
        rows.append({
            "ecg_id": ecg_id,
            "SL": SL,
            "Cornell": C,
            "ok": ok,
            "female": int(r["sex"] == 1),
        })
    feats = pd.DataFrame(rows).set_index("ecg_id")
    if cache_path:
        feats.to_csv(cache_path)
    return feats


def scores(feats):
    sl = feats["SL"].fillna(-1e9).values
    c_adj = (feats["Cornell"] + FEMALE_OFFSET * feats["female"]).fillna(-1e9).values
    return sl, c_adj


# ----------------------------------------------------------------------------
# metrik & tuning
# ----------------------------------------------------------------------------
def prf(y, p):
    return {
        "precision": float(precision_score(y, p, zero_division=0)),
        "recall": float(recall_score(y, p, zero_division=0)),
        "f1": float(f1_score(y, p, zero_division=0)),
        "n_pred_pos": int(np.sum(p)),
    }


def best_thr(y, s, grid):
    best = (-1.0, None)
    for t in grid:
        f1 = f1_score(y, (s > t).astype(int), zero_division=0)
        if f1 > best[0]:
            best = (f1, float(t))
    return best[1], best[0]


def rule_variants(sl, c_adj, t_sl, t_c):
    return {
        "SL": (sl > t_sl).astype(int),
        "Cornell": (c_adj > t_c).astype(int),
        "SL|Cornell": ((sl > t_sl) | (c_adj > t_c)).astype(int),
    }


def tune_dl_thresholds(y_val, probs_val, classes):
    grid = np.arange(0.10, 0.901, 0.01)
    thr = {}
    for i, c in enumerate(classes):
        best_f1, best_t = -1.0, 0.5
        for t in grid:
            f1 = f1_score(y_val[:, i], (probs_val[:, i] >= t).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, round(float(t), 2)
        thr[c] = best_t
    return thr


# ----------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------
def build_cfg_from_ckpt(ptbxl_root, ckpt, fallback_sr, fallback_variant):
    ckpt_cfg = (ckpt.get("config") or {}) if isinstance(ckpt, dict) else {}
    sr = int(ckpt_cfg.get("sampling_rate") or fallback_sr)
    cfg = PTBXLConfig(ptbxl_root=ptbxl_root, sampling_rate=sr)
    if ckpt_cfg.get("normalize_mode") and hasattr(cfg, "normalize_mode"):
        cfg.normalize_mode = ckpt_cfg["normalize_mode"]
    cls = ckpt.get("classes") or ckpt_cfg.get("model_classes") or cfg.target_classes
    cfg.model_classes = list(cls)
    variant = ckpt_cfg.get("model_variant") or fallback_variant
    return cfg, list(cls), variant, sr


@torch.no_grad()
def predict_probs(ckpt, variant, config_base, loader, device):
    classes = config_base.model_classes
    model = build_model(
        variant=variant,
        in_channels=config_base.n_leads,
        num_classes=len(classes),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    out = []
    for x, _ in loader:
        out.append(torch.sigmoid(model(x.to(device))).cpu().numpy())
    return np.concatenate(out)


def load_or_tune_thr(thr_path, classes, ckpt, variant, cfg, val_loader, val_df, device):
    if thr_path and os.path.exists(thr_path):
        raw = json.load(open(thr_path))
        out = {}
        for c in classes:
            v = raw.get(c, 0.5)
            if isinstance(v, dict):
                v = v.get("final_threshold", v.get("threshold", 0.5))
            out[c] = float(v)
        print(f"  [thr] loaded dari {thr_path}: {out}")
        return out

    print("  [thr] file tidak ditemukan -> tuning threshold per kelas pada VAL set...")
    probs_val = predict_probs(ckpt, variant, cfg, val_loader, device)
    y_val = val_df[classes].values
    out = tune_dl_thresholds(y_val, probs_val, classes)
    print(f"  [thr] hasil tuning VAL: {out}")
    if thr_path and os.path.isdir(os.path.dirname(os.path.abspath(thr_path))):
        with open(thr_path, "w") as f:
            json.dump(out, f, indent=2)
        print(f"  [thr] tersimpan ke {thr_path}")
    return out


def per_class_f1(y_true, probs, classes, thr):
    res = {}
    for i, c in enumerate(classes):
        res[c] = float(f1_score(y_true[:, i], (probs[:, i] >= thr[c]).astype(int), zero_division=0))
    return res


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ptbxl_root", default=_HERE)
    ap.add_argument("--sampling_rate", type=int, default=500, choices=[100, 500], help="fallback sampling rate model")
    ap.add_argument("--rule_sr", type=int, default=500, choices=[100, 500],
                    help="sampling rate sinyal untuk hitung voltase (500 Hz = amplitudo R/S lebih akurat)")
    ap.add_argument("--ckpt4", default=None, help="checkpoint model 4 kelas (tanpa HYP)")
    ap.add_argument("--thr4", default=None, help="best_thresholds.json model 4 kelas")
    ap.add_argument("--ckpt5", default=None, help="(opsional) checkpoint model 5 kelas untuk skenario gating")
    ap.add_argument("--thr5", default=None)
    ap.add_argument("--model_variant", default="tiny", choices=["nano", "tiny", "small"])
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--out_dir", default=os.path.join(_HERE, "hyp_rule_eval"))
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config = PTBXLConfig(ptbxl_root=args.ptbxl_root, sampling_rate=args.sampling_rate)
    df = load_ptbxl_metadata(config.ptbxl_root, config.target_classes)
    train_df, val_df, test_df = split_by_fold(df, config.test_fold, config.val_fold)

    y_val = val_df["HYP"].values
    y_test = test_df["HYP"].values
    print(f"HYP positif: val={y_val.sum()}/{len(y_val)}  test={y_test.sum()}/{len(y_test)}")

    f_val = extract_features(val_df, config.ptbxl_root, args.rule_sr,
                             os.path.join(args.out_dir, f"feat_val_{args.rule_sr}.csv"))
    f_test = extract_features(test_df, config.ptbxl_root, args.rule_sr,
                              os.path.join(args.out_dir, f"feat_test_{args.rule_sr}.csv"))
    print(f"Analisis gagal (fitur NaN): val={int((f_val['ok'] == 0).sum())}  test={int((f_test['ok'] == 0).sum())}")

    sl_v, c_v = scores(f_val)
    sl_t, c_t = scores(f_test)

    results = {"rule_sr": args.rule_sr, "n_val_pos": int(y_val.sum()), "n_test_pos": int(y_test.sum())}

    # ---- 1. ambang klinis baku
    print("\n=== [1] Rule dgn ambang klinis baku (test) ===")
    clin = rule_variants(sl_t, c_t, SL_CLINICAL, CORNELL_CLINICAL)
    results["clinical_thresholds_test"] = {}
    for name, p in clin.items():
        m = prf(y_test, p)
        results["clinical_thresholds_test"][name] = m
        print(f"  {name:11s} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f}  (pred+ = {m['n_pred_pos']})")

    # ---- 2. AUROC skor kontinu
    print("\n=== [2] AUROC skor voltase (test) ===")
    results["auroc_test"] = {
        "SL": float(roc_auc_score(y_test, sl_t)),
        "Cornell_adj": float(roc_auc_score(y_test, c_t)),
    }
    print(f"  AUROC SL={results['auroc_test']['SL']:.3f}  Cornell(adj)={results['auroc_test']['Cornell_adj']:.3f}")

    # ---- 3. ambang di-tune di val
    print("\n=== [3] Ambang voltase di-tune di VAL, dievaluasi di TEST ===")
    t_sl, f1_sl_val = best_thr(y_val, sl_v, np.arange(0.5, 6.01, 0.1))
    t_c, f1_c_val = best_thr(y_val, c_v, np.arange(0.5, 5.01, 0.1))
    print(f"  SL      : ambang val-optimal = {t_sl:.1f} mV (F1 val {f1_sl_val:.3f})  vs klinis {SL_CLINICAL}")
    print(f"  Cornell : ambang val-optimal = {t_c:.1f} mV (F1 val {f1_c_val:.3f})  vs klinis {CORNELL_CLINICAL} (adj)")
    tuned = rule_variants(sl_t, c_t, t_sl, t_c)
    results["tuned_thresholds"] = {"SL": t_sl, "Cornell_adj": t_c}
    results["tuned_test"] = {}
    for name, p in tuned.items():
        m = prf(y_test, p)
        results["tuned_test"][name] = m
        print(f"  {name:11s} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f}  (pred+ = {m['n_pred_pos']})")

    # ---- 4. gabung dgn model 4 kelas -> macro-F1 5 kelas
    if args.ckpt4:
        print("\n=== [4] Gabungan: model 4 kelas + HYP rule (test, 5 kelas) ===")
        ckpt4 = torch.load(args.ckpt4, map_location="cpu", weights_only=False)
        config4, cls4, var4, sr4 = build_cfg_from_ckpt(args.ptbxl_root, ckpt4, args.sampling_rate, args.model_variant)
        print(f"  [ckpt4] classes={cls4} | sr={sr4} Hz | variant={var4}")
        _, val_loader4, test_loader4 = build_dataloaders(
            train_df, val_df, test_df, config4,
            batch_size=args.batch_size, num_workers=args.num_workers,
            use_sampler=False,
        )
        thr4 = load_or_tune_thr(args.thr4, cls4, ckpt4, var4, config4, val_loader4, val_df, device)
        probs4 = predict_probs(ckpt4, var4, config4, test_loader4, device)
        y4 = test_df[cls4].values

        f1_4_flat = per_class_f1(y4, probs4, cls4, {c: 0.5 for c in cls4})
        f1_4 = per_class_f1(y4, probs4, cls4, thr4)
        macro_auroc_4 = float(roc_auc_score(y4, probs4, average="macro"))
        print("  F1 4 kelas (thr=0.50) :", {k: round(v, 4) for k, v in f1_4_flat.items()},
              f"-> macro={np.mean(list(f1_4_flat.values())):.4f}")
        print("  F1 4 kelas (thr=tuned):", {k: round(v, 4) for k, v in f1_4.items()},
              f"-> macro={np.mean(list(f1_4.values())):.4f}")
        print(f"  macro-AUROC 4 kelas = {macro_auroc_4:.4f}")

        results["model4"] = {
            "sampling_rate": sr4,
            "f1_flat05": f1_4_flat,
            "macro_f1_4_flat05": float(np.mean(list(f1_4_flat.values()))),
            "f1": f1_4,
            "macro_f1_4": float(np.mean(list(f1_4.values()))),
            "macro_auroc_4": macro_auroc_4,
            "thresholds": thr4,
        }

        results["combined_5class_test"] = {}
        for tag, variants in (("klinis", clin), ("tuned_val", tuned)):
            for name, p in variants.items():
                f1_hyp = float(f1_score(y_test, p, zero_division=0))
                macro5 = (sum(f1_4.values()) + f1_hyp) / (len(f1_4) + 1)
                results["combined_5class_test"][f"{tag}/{name}"] = {"f1_HYP": f1_hyp, "macro_f1_5": float(macro5)}
                print(f"  [{tag:9s}] HYP={name:11s} F1_HYP={f1_hyp:.4f}  macro-F1 5 kelas={macro5:.4f}")

    # ---- 5. gating: model 5 kelas AND rule
    if args.ckpt5:
        print("\n=== [5] Gating: HYP model 5 kelas AND rule (test) ===")
        ckpt5 = torch.load(args.ckpt5, map_location="cpu", weights_only=False)
        config5, cls5, var5, sr5 = build_cfg_from_ckpt(args.ptbxl_root, ckpt5, 100, args.model_variant)
        print(f"  [ckpt5] classes={cls5} | sr={sr5} Hz | variant={var5}")
        _, val_loader5, test_loader5 = build_dataloaders(
            train_df, val_df, test_df, config5,
            batch_size=args.batch_size, num_workers=args.num_workers,
            use_sampler=False,
        )
        thr5 = load_or_tune_thr(args.thr5, cls5, ckpt5, var5, config5, val_loader5, val_df, device)
        probs5 = predict_probs(ckpt5, var5, config5, test_loader5, device)
        y5 = test_df[cls5].values
        f1_5 = per_class_f1(y5, probs5, cls5, thr5)
        hyp_i = cls5.index("HYP")
        hyp_model = (probs5[:, hyp_i] >= thr5["HYP"]).astype(int)
        m = prf(y_test, hyp_model)
        print(f"  HYP model saja      P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f}  "
              f"(macro-F1 5 kelas={np.mean(list(f1_5.values())):.4f})")
        results["model5_hyp_only"] = {**m, "f1_all": f1_5, "macro_f1_5": float(np.mean(list(f1_5.values())))}
        results["gating_test"] = {}
        for tag, variants in (("klinis", clin), ("tuned_val", tuned)):
            for name, rule in variants.items():
                gated = (hyp_model & rule).astype(int)
                mg = prf(y_test, gated)
                f1s = dict(f1_5)
                f1s["HYP"] = mg["f1"]
                macro5 = float(np.mean(list(f1s.values())))
                results["gating_test"][f"{tag}/{name}"] = {**mg, "macro_f1_5": macro5}
                print(f"  [{tag:9s}] model AND {name:11s} P={mg['precision']:.3f} R={mg['recall']:.3f} "
                      f"F1={mg['f1']:.3f}  macro-F1 5 kelas={macro5:.4f}")

    out_json = os.path.join(args.out_dir, "hyp_rule_results.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSemua hasil tersimpan di {out_json}")


if __name__ == "__main__":
    main()