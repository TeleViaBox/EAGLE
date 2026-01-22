import json
import numpy as np

# ====== CONFIG: set your files here ======

jsonl_file = "mt_bench/eagle3_t60_d8_k10_temp0.jsonl"

# jsonl_file = "mt_bench/eagle3_temp0.jsonl"        # EAGLE-3 output
jsonl_file_base = "mt_bench/baseline_temp0.jsonl" # Baseline output


def load_jsonl(path: str):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))
    return data


def per_question_tok_time(datapoint):
    c = datapoint["choices"][0]
    tok = sum(c.get("new_tokens", []))
    sec = sum(c.get("wall_time", []))
    return tok, sec


def main():
    print("EA file   :", jsonl_file)
    print("BASE file :", jsonl_file_base)

    ea = load_jsonl(jsonl_file)
    base = load_jsonl(jsonl_file_base)

    # Per-question tok/s arrays
    ea_tokps = []
    base_tokps = []

    # Totals
    ea_total_tok = 0
    ea_total_sec = 0.0
    base_total_tok = 0
    base_total_sec = 0.0

    # EA
    for dp in ea:
        tok, sec = per_question_tok_time(dp)
        if sec <= 0:
            continue
        ea_tokps.append(tok / sec)
        ea_total_tok += tok
        ea_total_sec += sec

    # Baseline
    for dp in base:
        tok, sec = per_question_tok_time(dp)
        if sec <= 0:
            continue
        base_tokps.append(tok / sec)
        base_total_tok += tok
        base_total_sec += sec

    ea_tokps = np.array(ea_tokps, dtype=np.float64)
    base_tokps = np.array(base_tokps, dtype=np.float64)

    # 1) Mean of per-question tok/s ratio (what your old script printed)
    ratio_mean_tokps = ea_tokps.mean() / base_tokps.mean()

    # 2) Total-time speedup (closest to "speedup ratio" in papers)
    speedup_time_total = base_total_sec / ea_total_sec

    # 3) Total throughput ratio (total tok/s)
    ea_total_tokps = ea_total_tok / ea_total_sec
    base_total_tokps = base_total_tok / base_total_sec
    ratio_total_tokps = ea_total_tokps / base_total_tokps

    print("\n=== RESULTS ===")
    print(f"ratio_mean_tokps     = {ratio_mean_tokps:.6f}   (mean per-question tok/s ratio)")
    print(f"speedup_time_total   = {speedup_time_total:.6f} (baseline_total_time / ea_total_time)")
    print(f"ratio_total_tokps    = {ratio_total_tokps:.6f}  (total tok/s ratio)")

    print("\n=== TOTALS ===")
    print(f"EA:   tok={ea_total_tok}  sec={ea_total_sec:.3f}  tok/s={ea_total_tokps:.6f}")
    print(f"BASE: tok={base_total_tok} sec={base_total_sec:.3f} tok/s={base_total_tokps:.6f}")


if __name__ == "__main__":
    main()
