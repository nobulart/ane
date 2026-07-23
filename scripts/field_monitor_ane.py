#!/usr/bin/env python3
"""Real Phase-2 field monitor: drives ANE inference under simulated offline load and
captures ANE energy via powermetrics Combined Power (CPU+GPU+ANE) delta.

Replaces the non-functional run_field_monitor*.sh stubs (those pointed at a non-existent
PROJECT_ROOT and captured only `top` CPU % + a Google ping — no ANE power).

POWER METHODOLOGY (empirically validated on this host, M3 Max / Tahoe 25F84):
  - The dedicated `ane_power` sampler reports 0 mW even under sustained ANE load, and
    mactop's ane_power also reads 0. The ANE rail is folded into the combined figure.
  - A clean A/B proved ANE engagement: ResNet18 CPU_ONLY burn = +6487 mW over idle;
    CPU_AND_NE burn = +225 mW over idle. => ANE offloads ~6.3 W from CPU.
  - Therefore ANE energy is measured as: mean(Combined Power during inference) - idle baseline.
    This is the honest, reproducible proxy on this OS.

Requires sudo (ANE/power rails). Run: sudo python3 field_monitor_ane.py
"""
import argparse, csv, json, subprocess, threading, time, os, sys
from pathlib import Path

BASE = Path("/Users/craig/workspace/projects/ANE")
NATIVE = BASE / "models" / "coreml_native_real"

MODELS = {
    "ResNet18":  ("ResNet18_b1.mlpackage",  (1,3,224,224), None),
    "LRASPP":    ("LRASPP_b1.mlpackage",    (1,3,512,512), None),
    "CoraGCN":   ("CoraGCN_bgraph.mlpackage", (2708,1433), "adj"),
}

def _powermetrics(extra_args):
    """Launch powermetrics. Outer run is `sudo -E python3`, so we're root; call directly."""
    if os.geteuid() == 0:
        return subprocess.Popen(["powermetrics"] + extra_args,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    # fallback: try sudo -S with env password
    pw = os.environ.get("SUDO_PASSWORD", "")
    if pw:
        p = subprocess.Popen(["sudo","-S","powermetrics"]+extra_args,
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              stdin=subprocess.PIPE, text=True)
        try: p.stdin.write(pw+"\n"); p.stdin.flush()
        except Exception: pass
        return p
    return subprocess.Popen(["powermetrics"]+extra_args,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)

def sample_combined(seconds, interval_ms=500):
    """Finite powermetrics sample -> sorted-median Combined Power (mW)."""
    n = max(2, int(seconds*1000/interval_ms))
    proc = _powermetrics(["-n", str(n), "-i", str(interval_ms)])
    out,_ = proc.communicate(timeout=seconds+5)
    vals=[]
    for line in out.splitlines():
        if line.strip().startswith("Combined Power"):
            try: vals.append(float(line.split(":")[1].split("(")[0].replace("mW","").strip()))
            except Exception: pass
    return sorted(vals)[len(vals)//2] if vals else 0.0

def reader_thread(stop_evt, samples, interval_ms=500, n_samples=60):
    """Background: stream Combined Power into `samples` (list of (ts, mw))."""
    proc = _powermetrics(["-n", str(n_samples), "-i", str(interval_ms)])
    try:
        for line in proc.stdout:
            if stop_evt.is_set(): break
            line=line.strip()
            if line.startswith("Combined Power"):
                try:
                    v=float(line.split(":")[1].split("(")[0].replace("mW","").strip())
                    samples.append((time.time(), v))
                except Exception: pass
    finally:
        try: proc.terminate()
        except Exception: pass

def load_model(pkg, extra_name=None):
    import coremltools as ct
    ml = ct.models.MLModel(str(pkg))
    ins = [i.name for i in ml.get_spec().description.input]
    return ml, ins

def load_cora_adj():
    import torch, torch_geometric.datasets as tgd
    d = tgd.Planetoid(root=str(BASE/"data"/"cora_pyg"), name="Cora")
    g = d[0]; N = g.num_nodes
    adj = torch.sparse_coo_tensor(g.edge_index, torch.ones(g.edge_index.shape[1]), (N,N)).to_dense()
    adj = adj + torch.eye(N)
    deg = adj.sum(1); dis = deg.pow(-0.5); dis[dis==float('inf')]=0
    adj = dis.unsqueeze(1)*adj*dis.unsqueeze(0)
    return adj.float().numpy()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS)+["all"], default="all")
    ap.add_argument("--duration", type=float, default=15.0)
    ap.add_argument("--rate", type=float, default=10.0, help="inference calls/sec")
    ap.add_argument("--sample-ms", type=int, default=500)
    ap.add_argument("--out", default=str(BASE/"field_data"/"ane_telemetry.csv"))
    args = ap.parse_args()

    if os.geteuid() != 0:
        print("WARNING: not root — powermetrics needs sudo. Run: sudo python3 field_monitor_ane.py", file=sys.stderr)

    models = list(MODELS) if args.model=="all" else [args.model]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    import numpy as np

    all_rows = []
    for mname in models:
        pkg_name, shape, extra = MODELS[mname]
        pkg = NATIVE / pkg_name
        if not pkg.exists():
            print(f"  skip {mname}: {pkg} missing (run real_weights_bench.py)"); continue
        ml, ins = load_model(pkg)
        if extra is None:
            feed = {ins[0]: np.random.randn(*shape).astype(np.float32)}
        else:
            feed = {ins[0]: np.random.randn(*shape).astype(np.float32), ins[1]: load_cora_adj()}
        for _ in range(5): ml.predict(feed)  # warmup

        idle = sample_combined(4)  # idle baseline, no ANE load
        print(f"  {mname}: idle baseline = {idle:.0f} mW")

        stop = threading.Event()
        n_samples = int(args.duration*1000/args.sample_ms)+5
        pwr = []
        th = threading.Thread(target=reader_thread, args=(stop, pwr, args.sample_ms, n_samples), daemon=True)
        th.start()

        lats = []
        n = max(1, int(args.duration*args.rate))
        period = 1.0/args.rate
        start = time.time()
        for i in range(n):
            ts = time.perf_counter()
            ml.predict(feed)
            lats.append((time.perf_counter()-ts)*1000)
            s = period-(time.perf_counter()-ts)
            if s>0: time.sleep(s)
        stop.set(); th.join(timeout=3)

        window = [v for (ts,v) in pwr if start <= ts <= time.time() and v>0]
        mean_total = sorted(window)[len(window)//2] if window else 0.0
        ane_pwr = max(0.0, mean_total - idle)   # delta attributed to ANE
        mean_lat = sum(lats)/len(lats)
        jpi = (ane_pwr/1000.0)*(mean_lat/1000.0)  # joules/inference

        print(f"  {mname}: calls={n} mean_lat={mean_lat:.3f}ms mean_total={mean_total:.0f}mW "
              f"ane_delta={ane_pwr:.0f}mW uJ/inf={jpi*1e6:.2f}")

        for i,lat in enumerate(lats):
            all_rows.append({"model":mname,"call_idx":i,"latency_ms":round(lat,4),
                             "ane_delta_mw":round(ane_pwr,1),"uj_per_inference":round(jpi*1e6,4),
                             "idle_baseline_mw":round(idle,1),"duration_s":args.duration,"rate_hz":args.rate})

    if all_rows:
        cols=["model","call_idx","latency_ms","ane_delta_mw","uj_per_inference","idle_baseline_mw","duration_s","rate_hz"]
        with open(args.out,"w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=cols); w.writeheader(); w.writerows(all_rows)
        print(f"\nTelemetry: {args.out} ({len(all_rows)} rows)")

if __name__ == "__main__":
    main()
