"""
Tambah opsi --no_se / --stem_kernel / --stem_stride ke train.py dan tune_threshold.py.
Jalankan dari root project:  python apply_ablation_patch.py
Aman dijalankan ulang (skip kalau sudah ke-patch). Berhenti dengan pesan jelas kalau pola nggak ketemu.
"""
import re
import sys
from pathlib import Path


def patch(path, steps):
    p = Path(path)
    s = p.read_text(encoding="utf-8")
    ok = True
    for name, pattern, repl, marker in steps:
        if marker in s:
            print(f"[skip] {path}: {name} (sudah ada)")
            continue
        new, n = re.subn(pattern, repl, s, count=1, flags=re.M)
        if n == 0 and name.startswith("hapus"):
            print(f"[skip] {path}: {name} (sudah tidak ada)")
            continue
        if n == 0:
            print(f"[GAGAL] {path}: pola '{name}' nggak ketemu -> edit manual (lihat README di bawah)")
            ok = False
            continue
        s = new
        print(f"[ok] {path}: {name}")
    p.write_text(s, encoding="utf-8")
    return ok


ARGS_TRAIN = (
    "\\g<0>"
    "    p.add_argument('--use_se', dest='use_se', action='store_true', help='pakai blok SE (default)')\n"
    "    p.add_argument('--no_se', dest='use_se', action='store_false', help='ablasi: ConvNeXt1D tanpa SE')\n"
    "    p.set_defaults(use_se=True)\n"
    "    p.add_argument('--stem_kernel', type=int, default=15)\n"
    "    p.add_argument('--stem_stride', type=int, default=4)\n"
)
ARGS_TUNE = (
    "\\g<0>"
    "    p.add_argument('--no_se', action='store_true', help='checkpoint berasal dari model tanpa SE')\n"
    "    p.add_argument('--stem_kernel', type=int, default=15)\n"
    "    p.add_argument('--stem_stride', type=int, default=4)\n"
)

ok = True
ok &= patch("train.py", [
    ("argumen --no_se", r"^[ \t]*p\.add_argument\('--se_reduction'[^\n]*\n", ARGS_TRAIN, "'--no_se'"),
    ("build_model(... use_se)", r"se_reduction=args\.se_reduction\)\.to\(device\)",
     "se_reduction=args.se_reduction, use_se=args.use_se, stem_kernel=args.stem_kernel, stem_stride=args.stem_stride).to(device)",
     "use_se=args.use_se"),
    ("run_config laporan", r"'model_variant': args\.model_variant\}",
     "'model_variant': args.model_variant, 'use_se': args.use_se, 'sampling_rate': args.sampling_rate}", "'use_se': args.use_se"),
])
ok &= patch("tune_threshold.py", [
    ("hapus import turtle nyasar", r"^from turtle import width\n", "", "\0never"),
    ("argumen --no_se", r"^[ \t]*p\.add_argument\('--model_variant'[^\n]*\n", ARGS_TUNE, "'--no_se'"),
    ("build_model(... use_se)", r"num_classes=len\(config\.target_classes\)\)\.to\(device\)",
     "num_classes=len(config.target_classes), use_se=not args.no_se, stem_kernel=args.stem_kernel, stem_stride=args.stem_stride).to(device)",
     "use_se=not args.no_se"),
])
sys.exit(0 if ok else 1)