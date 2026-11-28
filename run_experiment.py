"""
Jalankan 4 eksperimen ablasi (urut), lalu rangkum hasilnya.

  E1  500 Hz + SE        E2  500 Hz tanpa SE
  E3  100 Hz + SE        E4  100 Hz tanpa SE

Semua hyperparameter SAMA (ASL, normalisasi global, boost Chapman HYP, lead dropout,
seed 42, dst). Yang beda cuma sampling rate dan ada/tidaknya blok SE.

Contoh:
  python run_experiments.py --ptbxl_root "C:/.../ptb-xl-...-1.0.1" ^
      --chapman_root "C:/.../WFDB_ShaoxingUniv" --chapman_csv "C:/.../chapman_labels_snomed.csv"

Opsi: --only E1 E3 (jalankan sebagian) | --skip_existing | --batch_size_500 16 | --dry_run
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time

EXPERIMENTS = {
    "E1": dict(name="500hz_se",   sr=500, se=True),
    "E2": dict(name="500hz_nose", sr=500, se=False),
    "E3": dict(name="100hz_se",   sr=100, se=True),
    "E4": dict(name="100hz_nose", sr=100, se=False),
}
CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]


def run(cmd, dry):
    print("\n$ " + " ".join(f'"{c}"' if " " in c else c for c in cmd), flush=True)
    if dry:
        return 0
    return subprocess.call(cmd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ptbxl_root", required=True)
    ap.add_argument("--chapman_root", required=True)
    ap.add_argument("--chapman_csv", required=True)
    ap.add_argument("--out_root", default="./checkpoints/ablasi")
    ap.add_argument("--only", nargs="*", choices=list(EXPERIMENTS), default=list(EXPERIMENTS))
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--batch_size_500", type=int, default=None,
                    help="batch khusus 500 Hz (turunkan ke 16 kalau VRAM 6 GB kehabisan memori)")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip_existing", action="store_true", help="lewati eksperimen yang test_metrics.json-nya sudah ada")
    ap.add_argument("--no_tune", action="store_true", help="lewati tuning threshold")
    ap.add_argument("--dry_run", action="store_true", help="cuma cetak perintah")
    a = ap.parse_args()

    py = sys.executable
    os.makedirs(a.out_root, exist_ok=True)
    rows, t_all = [], time.time()

    for key in a.only:
        e = EXPERIMENTS[key]
        out = os.path.join(a.out_root, f"{key}_{e['name']}")
        done = os.path.exists(os.path.join(out, "test_metrics.json"))
        print(f"\n{'=' * 70}\n{key}: {e['sr']} Hz | {'SE-ConvNeXt1D' if e['se'] else 'ConvNeXt1D (tanpa SE)'}\n{'=' * 70}")
        if done and a.skip_existing:
            print(f"[skip] {out} sudah selesai")
        else:
            bs = a.batch_size_500 if (e["sr"] == 500 and a.batch_size_500) else a.batch_size
            cmd = [py, "train.py", "--ptbxl_root", a.ptbxl_root, "--sampling_rate", str(e["sr"]),
                   "--model_variant", "tiny", "--epochs", str(a.epochs), "--batch_size", str(bs),
                   "--num_workers", str(a.num_workers), "--seed", str(a.seed),
                   "--loss_fn", "asl", "--asl_gamma_neg", "2.0", "--asl_gamma_pos", "1.0", "--asl_clip", "0.05",
                   "--normalize_mode", "global", "--no_sampler",
                   "--use_lead_dropout", "--lead_dropout_prob", "0.15",
                   "--lr_scheduler", "plateau", "--patience", "15",
                   "--chapman_root", a.chapman_root, "--chapman_csv", a.chapman_csv,
                   "--boost_class", "HYP", "--boost_neg_ratio", "1.0",
                   "--output_dir", out]
            if not e["se"]:
                cmd.append("--no_se")
            t0 = time.time()
            if run(cmd, a.dry_run) != 0:
                print(f"[GAGAL] {key} training berhenti dengan error, lanjut ke eksperimen berikutnya")
                continue
            if not a.dry_run:
                print(f"[{key}] training selesai dalam {(time.time() - t0) / 60:.1f} menit")

        if not a.no_tune:
            tcmd = [py, "tune_threshold.py", "--ptbxl_root", a.ptbxl_root, "--sampling_rate", str(e["sr"]),
                    "--checkpoint", os.path.join(out, "best_model.pt"), "--model_variant", "tiny",
                    "--output_json", os.path.join(out, "best_thresholds.json"), "--num_workers", str(a.num_workers)]
            if not e["se"]:
                tcmd.append("--no_se")
            run(tcmd, a.dry_run)

        mpath = os.path.join(out, "test_metrics.json")
        if os.path.exists(mpath):
            m = json.load(open(mpath))
            rows.append({"exp": key, "sr_hz": e["sr"], "se": "ya" if e["se"] else "tidak",
                         "macro_f1": m["macro_f1"], "macro_auroc": m["macro_auroc"],
                         **{f"f1_{c}": m.get(f"f1_{c}") for c in CLASSES}})

    if rows:
        keys = list(rows[0].keys())
        path = os.path.join(a.out_root, "ringkasan_ablasi.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"\n{'=' * 70}\nRINGKASAN (test set PTB-XL fold 10, threshold 0.5)\n{'=' * 70}")
        print(f"{'exp':4s} {'Hz':>4s} {'SE':>6s} {'macroF1':>8s} {'AUROC':>7s} " + " ".join(f"{c:>6s}" for c in CLASSES))
        for r in rows:
            print(f"{r['exp']:4s} {r['sr_hz']:>4d} {r['se']:>6s} {r['macro_f1']:8.4f} {r['macro_auroc']:7.4f} "
                  + " ".join(f"{r['f1_' + c]:6.3f}" for c in CLASSES))
        print(f"\nTersimpan: {path}  | total waktu {(time.time() - t_all) / 3600:.2f} jam")


if __name__ == "__main__":
    main()