#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
cd "$REPO_ROOT"

# ---------- knobs ----------
DEVICES="${DEVICES:-0,1}"
TEMP="${TEMP:-1.0}"
QBEGIN="${QBEGIN:-0}"
QEND="${QEND:-10}"
TOTAL_TOKEN="${TOTAL_TOKEN:-60}"
DEPTH="${DEPTH:-8}"
TOPK="${TOPK:-10}"

EA_MODEL_PATH="${EA_MODEL_PATH:-yuhuili/EAGLE3-LLaMA3.1-Instruct-8B}"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-meta-llama/Llama-3.1-8B-Instruct}"

TS="$(date +%Y%m%d_%H%M%S)"
STATS_PATH="${STATS_PATH:-$REPO_ROOT/ot_demand_T${TEMP}_${TS}.jsonl}"
ANS_PATH="${ANS_PATH:-$REPO_ROOT/mt_bench/eagle3_T${TEMP}_${TS}.jsonl}"

echo "[0/6] Repo root: $REPO_ROOT"
echo "[0/6] CUDA_VISIBLE_DEVICES=$DEVICES"
echo "[0/6] TEMP=$TEMP QBEGIN=$QBEGIN QEND=$QEND"
echo "[0/6] STATS_PATH=$STATS_PATH"
echo "[0/6] ANS_PATH=$ANS_PATH"

UTILS="$REPO_ROOT/eagle/model/utils.py"
echo "[0/6] utils.py:   $UTILS"

echo "[1/6] Restore utils.py to a clean state..."
git checkout -- eagle/model/utils.py
echo "  - Restored via git checkout -- eagle/model/utils.py"

BK="$UTILS.bak.clean.$TS"
cp -f "$UTILS" "$BK"
echo "[2/6] Backup clean utils.py -> $BK"

echo "[3/6] Apply SAFE patch (replace evaluate_posterior entirely; CPU-only logging)..."
python - <<'PY'
import re
from pathlib import Path

utils_path = Path("eagle/model/utils.py")
s = utils_path.read_text(encoding="utf-8")

start = s.find("def evaluate_posterior(")
if start < 0:
    raise SystemExit("ERROR: cannot find def evaluate_posterior(")

end = s.find("@torch.no_grad()", start)
if end < 0:
    raise SystemExit("ERROR: cannot find @torch.no_grad() after evaluate_posterior")

new_func = r'''
def evaluate_posterior(
        logits: torch.Tensor,
        candidates: torch.Tensor,
        logits_processor,
):
    """
    Evaluate posterior & choose candidate. (Patched for OT-demand logging)
    - Decode behavior kept the same as repo's original implementation.
    - OT-demand stats (union_mass / cond_mass) are computed on CPU to avoid multi-GPU device mismatch.
    """
    # --- lazy init cycle counter (per process) ---
    if not hasattr(evaluate_posterior, "_cycle"):
        evaluate_posterior._cycle = 0
    cycle_id = evaluate_posterior._cycle

    # --- stats sink ---
    try:
        import os, json
        stats_path = os.environ.get("EAGLE_STATS_PATH", "")
    except Exception:
        stats_path = ""

    def _log(obj):
        if not stats_path:
            return
        try:
            with open(stats_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        except Exception:
            pass

    # Greedy branch (temp==0)
    if logits_processor is None:
        posterior_mask = (
            candidates[:, 1:].to(logits.device) == torch.argmax(logits[:, :-1], dim=-1)
        ).int()
        candidates_accept_length = (torch.cumprod(posterior_mask, dim=1)).sum(dim=1)
        accept_length = candidates_accept_length.max()
        if accept_length == 0:
            best_candidate = torch.tensor(0, dtype=torch.long, device=candidates.device)
        else:
            best_candidate = torch.argmax(candidates_accept_length).to(torch.long)

        _log({"type":"cycle", "cycle": int(cycle_id), "accept_len_returned": int(accept_length)})
        evaluate_posterior._cycle = cycle_id + 1
        return best_candidate, accept_length, logits[best_candidate, accept_length]

    # temp>0 branch
    accept_length = 1
    accept_cand = candidates[0][:1]
    best_candidate = 0

    adjustflag = False
    for i in range(1, candidates.shape[1]):
        if i != accept_length:
            break

        is_eq = (candidates[:, :accept_length] == accept_cand).all(dim=1)
        fi = torch.nonzero(is_eq, as_tuple=True)[0][0]

        gt_logits = logits[fi, i - 1][None]
        gt_logits = logits_processor(None, gt_logits)[0]

        # gtp for sampling (same as original)
        gtp = torch.softmax(gt_logits, dim=0)

        # --- OT-demand logging (CPU) using ORIGINAL distribution snapshot ---
        try:
            gtp0_cpu = gtp.detach().float().cpu()
            # union over all candidates at pos i
            tokens_all = candidates[:, i].detach().cpu().to(torch.long)
            tokens_all = tokens_all[tokens_all != -1]
            tokens_all_u = torch.unique(tokens_all)

            # conditional set (prefix matches accept_cand)
            tokens_cond = candidates[is_eq, i].detach().cpu().to(torch.long)
            tokens_cond = tokens_cond[tokens_cond != -1]
            tokens_cond_u = torch.unique(tokens_cond) if tokens_cond.numel() else torch.empty((0,), dtype=torch.long)

            union_mass = float(gtp0_cpu[tokens_all_u].sum().item()) if tokens_all_u.numel() else 0.0
            cond_mass  = float(gtp0_cpu[tokens_cond_u].sum().item()) if tokens_cond_u.numel() else 0.0

            _log({
                "type":"pos",
                "cycle": int(cycle_id),
                "pos": int(i),
                "alive": int(tokens_all_u.numel()),
                "cond_alive": int(tokens_cond_u.numel()),
                "union_mass": union_mass,
                "cond_mass":  cond_mass,
            })
        except Exception as e:
            _log({"type":"pos_err","cycle":int(cycle_id),"pos":int(i),"err":str(e)})

        candidates_set = []
        for j in range(candidates.shape[0]):
            if is_eq[j]:
                x = candidates[j, i]
                xi = x.item()
                if xi in candidates_set or xi == -1:
                    continue
                candidates_set.append(xi)

                r = random.random()
                px = gtp[xi]
                qx = 1.0
                acp = px / qx
                if r <= acp:
                    accept_cand = torch.cat((accept_cand, x[None]), dim=0)
                    accept_length += 1
                    best_candidate = j
                    break
                else:
                    gtp[xi] = 0
                    gtp = gtp / gtp.sum()
                    adjustflag = True

    if adjustflag and accept_length != candidates.shape[1]:
        sample_p = gtp
    else:
        gt_logits = logits[best_candidate, accept_length - 1][None]
        gt_logits = logits_processor(None, gt_logits)[0]
        sample_p = torch.softmax(gt_logits, dim=0)

    # returned accept length matches original code: (accept_length - 1)
    _log({"type":"cycle", "cycle": int(cycle_id), "accept_len_returned": int(accept_length - 1)})
    evaluate_posterior._cycle = cycle_id + 1

    return torch.tensor(best_candidate), accept_length - 1, sample_p
'''.lstrip("\n")

s2 = s[:start] + new_func + "\n\n" + s[end:]
utils_path.write_text(s2, encoding="utf-8")
print("  - utils.py patched safely (v4, CPU logging).")
PY

echo "[4/6] Run gen_ea_answer_llama3chat with stats logging..."
export EAGLE_STATS_PATH="$STATS_PATH"
CUDA_VISIBLE_DEVICES="$DEVICES" python -m eagle.evaluation.gen_ea_answer_llama3chat \
  --ea-model-path "$EA_MODEL_PATH" \
  --base-model-path "$BASE_MODEL_PATH" \
  --use_eagle3 \
  --temperature "$TEMP" \
  --total-token "$TOTAL_TOKEN" --depth "$DEPTH" --top-k "$TOPK" \
  --question-begin "$QBEGIN" --question-end "$QEND" \
  --answer-file "$ANS_PATH"

echo "[5/6] Summarize OT-demand stats..."
python - <<'PY'
import json, collections, math
path = __import__("os").environ["EAGLE_STATS_PATH"]

cnt = collections.Counter()
acc = []
pos = collections.defaultdict(lambda: {"union":[], "cond":[], "alive":[], "cond_alive":[]})
errs = 0

with open(path,"r",encoding="utf-8") as f:
    for line in f:
        o=json.loads(line)
        t=o.get("type","?")
        cnt[t]+=1
        if t=="cycle":
            acc.append(int(o["accept_len_returned"]))
        elif t=="pos":
            i=int(o["pos"])
            pos[i]["union"].append(float(o["union_mass"]))
            pos[i]["cond"].append(float(o["cond_mass"]))
            pos[i]["alive"].append(int(o["alive"]))
            pos[i]["cond_alive"].append(int(o.get("cond_alive",0)))
        elif t=="pos_err":
            errs += 1

def avg(xs): return (sum(xs)/len(xs)) if xs else float("nan")

print("type counts:", dict(cnt))
print(f"cycles={len(acc)}  avg_accept_len_returned={avg(acc):.3f}  (=> prefix/verify ~ {avg(acc)+1:.3f})")
print(f"pos_err={errs}")

for i in sorted(pos.keys()):
    u=avg(pos[i]["union"]); c=avg(pos[i]["cond"])
    gap = u-c
    print(f"pos={i:2d} union_mass={u:.3f} cond_mass={c:.3f} gap={gap:.3f} alive={avg(pos[i]['alive']):.1f} cond_alive={avg(pos[i]['cond_alive']):.1f}")
PY

echo "[6/6] DONE"
echo "Stats file: $STATS_PATH"
echo "Answers:    $ANS_PATH"

echo
echo "NOTE: If you want to revert code changes after this run:"
echo "  git checkout -- eagle/model/utils.py"
