"""Turn results/*.csv and verdict.json into results/report.md. Usage: python scripts/make_report.py [results_dir]"""
import json
import sys
from pathlib import Path

import pandas as pd

d = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
m = pd.read_csv(d / "metrics.csv")
metric = next(c for c in m.columns if c.startswith("ndcg@") and c != "ndcg@10") if "ndcg@20" not in m else "ndcg@20"
rho = 0.5 if 0.5 in set(m.rho) else sorted(set(m.rho) - {0.0})[-1]
mean_seeds = m.groupby(["model", "condition", "rho"])[[c for c in m.columns if "@" in c or c == "mrr"]].mean().reset_index()
meta = json.load(open(d / "meta.json"))
key = metric
ci = m[(m.rho == rho) | (m.condition == "clean")].groupby(["model", "condition"])[[f"{key}_lo", f"{key}_hi"]].mean()
clean = mean_seeds[mean_seeds.condition == "clean"].set_index("model")[metric]
bad = mean_seeds[(mean_seeds.rho == rho)].pivot(index="model", columns="condition", values=metric)
bad.insert(0, "clean", clean)
v = json.load(open(d / "verdict.json"))
out = [f"# Results ({metric}, seed-averaged; {meta['n_users']} evaluation users)", "",
       f"Visual signal for the alignment score: **{meta['alignment_source']}**. Modalities: {', '.join(meta['modalities'])}.", "",
       "Audio is unavailable in this study (no precomputed audio features); corruptions and their labels are synthetic.", "",
       f"## Clean vs corrupted (rho={rho})", "```", bad.round(4).to_string(), "```", "",
       "95% bootstrap CIs (over users, averaged over seeds), per model and condition:", "```",
       ci.round(4).to_string(), "```", "",
       "## Conflict-detection AUROC (injected corruption)", "```",
       pd.read_csv(d / "auroc.csv").round(3).to_string(index=False), "```", "",
       "## Latency / memory", "```", pd.read_csv(d / "profile.csv", index_col=0).round(2).to_string(), "```", "",
       "## Verdict"]
out.append("fusion_hard is reported in the tables but not judged: it has no matched controls.")
for name, r in v.items():
    out.append(f"- {name}: wins {r['corruptions_won']}/3 corruptions vs all controls; claim_passes={r['claim_passes']}; "
               f"clean_harm_ok={r['clean_harm_ok']}")
(d / "report.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
