import re
import statistics

def parse_file(path):
    rows = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("|")
            case, mode, alpha = parts[0], parts[1], parts[2]
            m_name = "baseline" if mode == "baseline" else ("CR-BCF" if alpha == "0" else "MAP-CR-BCF")
            t_m = re.search(r"time_s=([0-9.]+)", parts[3])
            tre = re.search(r"TRE_mean=([0-9.]+) med=([0-9.]+) p95=([0-9.]+) max=([0-9.]+)", line)
            srm = re.search(r"surf_rmse=([0-9.]+)", line)
            df = re.search(r"detF_fem=\[([-0-9.]+),([-0-9.]+),([-0-9.]+)\] inv_fem=(\d+)", line)
            rows.setdefault(case, {})[m_name] = dict(
                time=float(t_m.group(1)),
                mean=float(tre.group(1)),
                med=float(tre.group(2)),
                p95=float(tre.group(3)),
                max=float(tre.group(4)),
                surf=float(srm.group(1)),
                dmin=float(df.group(1)),
                dmed=float(df.group(2)),
                dmax=float(df.group(3)),
                inv=int(df.group(4)),
            )
    return rows

op_pbsm = parse_file("research_v2/results/ablation_op_pbsm.txt")
sp = parse_file("research_v2/results/ablation_sparse28.txt")
with open("../BCF-FEM/Dataset/Sparse_full/datasetInfo.dat") as f:
    info = [line.split() for line in f]

def summarize(name, data, keys):
    print(f"\n=== {name} (n={len(keys)}) ===")
    base_mean = statistics.mean(data[k]["baseline"]["mean"] for k in keys)
    for m in ["baseline", "CR-BCF", "MAP-CR-BCF"]:
        vals = [data[k][m] for k in keys]
        mean_tre = statistics.mean(v["mean"] for v in vals)
        med_tre = statistics.mean(v["med"] for v in vals)
        p95_tre = statistics.mean(v["p95"] for v in vals)
        surf = statistics.mean(v["surf"] for v in vals)
        dmed = statistics.mean(v["dmed"] for v in vals)
        dmin = min(v["dmin"] for v in vals)
        dmax = max(v["dmax"] for v in vals)
        inv = sum(v["inv"] for v in vals)
        tm = statistics.mean(v["time"] for v in vals)
        wins = sum(1 for k in keys if data[k][m]["mean"] < data[k]["baseline"]["mean"])
        pct = (mean_tre - base_mean) / base_mean * 100.0
        print(
            f"  {m:11s}: TRE={mean_tre:.4f} ({pct:+6.2f}%) "
            f"[med={med_tre:.4f}, p95={p95_tre:.4f}] | surf={surf:.4f} | "
            f"detF_med={dmed:.4f} [min={dmin:.4f}, max={dmax:.4f}] inv={inv} | "
            f"time={tm:.2f}s | wins={wins}/{len(keys)}"
        )

summarize("Our_phantoms ALL", op_pbsm, [f"OP{i}" for i in range(8)])
summarize("Our_phantoms FULL", op_pbsm, ["OP0", "OP2", "OP4", "OP6"])
summarize("Our_phantoms CROP", op_pbsm, ["OP1", "OP3", "OP5", "OP7"])
summarize("PBSM 1-3", op_pbsm, ["PBSM1", "PBSM2", "PBSM3"])
summarize("PBSM ALL 5", op_pbsm, ["PBSM1", "PBSM2", "PBSM3", "PBSM4_intra", "PBSM4_ct"])

sp_keys = [f"SP{i}" for i in range(0, 112, 4)]
summarize("Sparse_full ALL 28", sp, sp_keys)
summarize("Sparse_full NOISY (noise=2, n=21)", sp, [f"SP{i}" for i in range(0, 84, 4)])
summarize("Sparse_full CLEAN (noise=0, n=7)", sp, [f"SP{i}" for i in range(84, 112, 4)])
for g, lbl in [(1, "20-28%"), (2, "28-36%"), (3, "36-44%")]:
    gk = [f"SP{i}" for i in range(0, 112, 4) if int(info[i][1]) == g]
    summarize(f"Sparse_full cov {lbl}", sp, gk)
