import os
import random
import shutil
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from collections import defaultdict

# ---------------------------------------------------------------------------
# Mapping kode SNOMED-CT -> superclass
# ---------------------------------------------------------------------------
SUPERCLASS = {
    "NORM": {"426783006"},  
    "STTC": {
        "429622005", "164931005", "164934002", "59931005", "164930006",
        "55930002", "428750005", "251146004", "164932003",
    },
    "CD": {
        "164909002", "59118001", "713427006", "713426002", "270492004",
        "27885002", "445118002", "698252002", "195042002", "233917008",
        "445211001", "426995002",
    },
    "MI": {"164865005", "54329005", "164861001", "425419005", "425623009"},
    "HYP": {"164873001", "89792004", "446358003", "67741000119109", "446813000"},
}
CODE2CLASS = {c: k for k, codes in SUPERCLASS.items() for c in codes}

FOLDER_NAMES = {
    "NORM": "normal",
    "STTC": "sttc",
    "CD": "cd",
    "MI": "mi",
    "HYP": "hyp",
    "MULTI": "multi_label",
}

def read_dx_codes(hea_path):
    try:
        with open(hea_path, "r", errors="ignore") as f:
            for line in f:
                low = line.strip().lower()
                if low.startswith("#dx") or low.startswith("# dx"):
                    value = line.split(":", 1)[1]
                    return [c.strip() for c in value.split(",") if c.strip()]
    except OSError:
        pass
    return []

def classify(codes):
    classes = {CODE2CLASS[c] for c in codes if c in CODE2CLASS}
    if not classes:
        return None
    if len(classes) == 1:
        return next(iter(classes))
    return "MULTI"

def copy_record(base, out_dir):
    folder, name = os.path.split(base)
    for fn in os.listdir(folder):
        if os.path.splitext(fn)[0] == name:
            shutil.copy2(os.path.join(folder, fn), out_dir)

class ChapmanGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Chapman-Shaoxing Sampler GUI")
        self.root.geometry("600x450")
        
        # --- UI Variables ---
        self.src_var = tk.StringVar()
        self.dst_var = tk.StringVar()
        self.n_var = tk.IntVar(value=5)
        self.seed_var = tk.StringVar()
        self.dry_run_var = tk.BooleanVar(value=False)
        
        self.setup_ui()

    def setup_ui(self):
        frame = ttk.Frame(self.root, padding=10)
        frame.pack(fill=tk.BOTH, expand=True)

        # Buat nyesuaiin ukuran widget pas window di-resize
        frame.columnconfigure(1, weight=1)
        frame.rowconfigure(5, weight=1)

        # Source Dir
        ttk.Label(frame, text="Source Dir:").grid(row=0, column=0, sticky=tk.W, pady=5)
        ttk.Entry(frame, textvariable=self.src_var, width=45).grid(row=0, column=1, sticky=tk.EW, padx=5)
        ttk.Button(frame, text="Browse", command=lambda: self.src_var.set(filedialog.askdirectory())).grid(row=0, column=2)

        # Dest Dir
        ttk.Label(frame, text="Output Dir:").grid(row=1, column=0, sticky=tk.W, pady=5)
        ttk.Entry(frame, textvariable=self.dst_var, width=45).grid(row=1, column=1, sticky=tk.EW, padx=5)
        ttk.Button(frame, text="Browse", command=lambda: self.dst_var.set(filedialog.askdirectory())).grid(row=1, column=2)

        # Options
        opt_frame = ttk.Frame(frame)
        opt_frame.grid(row=2, column=0, columnspan=3, sticky=tk.W, pady=10)
        
        ttk.Label(opt_frame, text="N Samples:").pack(side=tk.LEFT)
        ttk.Entry(opt_frame, textvariable=self.n_var, width=5).pack(side=tk.LEFT, padx=5)
        
        ttk.Label(opt_frame, text="Seed (opsional):").pack(side=tk.LEFT, padx=(15, 0))
        ttk.Entry(opt_frame, textvariable=self.seed_var, width=10).pack(side=tk.LEFT, padx=5)
        
        ttk.Checkbutton(opt_frame, text="Dry Run (tanpa copy)", variable=self.dry_run_var).pack(side=tk.LEFT, padx=15)

        # Run Button
        self.btn_run = ttk.Button(frame, text="Mulai Proses", command=self.start_process)
        self.btn_run.grid(row=3, column=0, columnspan=3, pady=10)

        # Progress Bar (pake sticky=tk.EW)
        self.progress = ttk.Progressbar(frame, orient="horizontal", mode="determinate")
        self.progress.grid(row=4, column=0, columnspan=3, sticky=tk.EW, pady=5)

        # Log Text (pake sticky=tk.NSEW)
        self.log_txt = tk.Text(frame, height=12, width=60, state=tk.DISABLED)
        self.log_txt.grid(row=5, column=0, columnspan=3, sticky=tk.NSEW, pady=5)

    def log(self, message):
        def append():
            self.log_txt.config(state=tk.NORMAL)
            self.log_txt.insert(tk.END, message + "\n")
            self.log_txt.see(tk.END)
            self.log_txt.config(state=tk.DISABLED)
        self.root.after(0, append)

    def update_progress(self, current, total):
        def set_val():
            self.progress["maximum"] = total
            self.progress["value"] = current
        self.root.after(0, set_val)

    def start_process(self):
        src = self.src_var.get()
        dst = self.dst_var.get()
        
        if not src or not dst:
            messagebox.showwarning("Warning", "Source dan Output directory harus diisi bos!")
            return
            
        self.btn_run.config(state=tk.DISABLED)
        self.log_txt.config(state=tk.NORMAL)
        self.log_txt.delete("1.0", tk.END)
        self.log_txt.config(state=tk.DISABLED)
        self.progress["value"] = 0
        
        threading.Thread(target=self.run_logic, args=(src, dst), daemon=True).start()

    def run_logic(self, src, dst):
        try:
            n = self.n_var.get()
            seed_val = self.seed_var.get().strip()
            dry_run = self.dry_run_var.get()

            if seed_val:
                random.seed(int(seed_val))

            self.log("Mencari semua file .hea...")
            all_hea = []
            for root_dir, _, files in os.walk(src):
                for fn in files:
                    if fn.endswith(".hea"):
                        all_hea.append(os.path.join(root_dir, fn))

            total_files = len(all_hea)
            if total_files == 0:
                self.log("Nggak nemu file .hea sama sekali di folder source.")
                self.root.after(0, lambda: self.btn_run.config(state=tk.NORMAL))
                return

            self.log(f"Ketemu {total_files} file .hea. Mulai proses scanning...")

            groups = defaultdict(list)
            for i, hea_path in enumerate(all_hea):
                key = classify(read_dx_codes(hea_path))
                if key:
                    groups[key].append(hea_path[:-4])
                
                if i % 100 == 0 or i == total_files - 1:
                    self.update_progress(i + 1, total_files)

            self.log("\nHasil Scanning:")
            for key, name in FOLDER_NAMES.items():
                self.log(f"{name:<13} : {len(groups.get(key, []))} records")
            self.log("-" * 30)

            for key, name in FOLDER_NAMES.items():
                recs = groups.get(key, [])
                if not recs:
                    self.log(f"[{name}] kosong, di-skip.")
                    continue
                
                picked = random.sample(recs, min(n, len(recs)))
                out_dir = os.path.join(dst, name)
                
                if not dry_run:
                    os.makedirs(out_dir, exist_ok=True)
                
                self.log(f"[{name}] Copying {len(picked)} sampel...")
                for base in picked:
                    self.log(f"  -> {os.path.basename(base)}")
                    if not dry_run:
                        copy_record(base, out_dir)

            if dry_run:
                self.log("\nSelesai! (Dry-run mode, ga ada file yang dicopy).")
            else:
                self.log("\nSelesai! Semua sampel udah dicopy.")

        except Exception as e:
            self.log(f"\nERROR: {str(e)}")
        finally:
            self.root.after(0, lambda: self.btn_run.config(state=tk.NORMAL))

if __name__ == "__main__":
    root = tk.Tk()
    app = ChapmanGUI(root)
    root.mainloop()
    