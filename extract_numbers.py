"""Numbers quoted in the text that are not in the result files: tabulation margin, polygonal approximation of the
electrode, share of the gap near the edge of the flat-top electrode and in the lesion shell. -> results/extra.json"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
WORK = HERE
sys.path.insert(0, WORK)
os.environ.setdefault("PFA_TIP", "capsule")
import poc_pfa_v2 as V
out = {}
mu_myo = 0.010*0.040**2/2
out["table_margin_W"] = max(V.Law(s0, A).err[-1] for s0, A in [(0.35, 2.3), (0.2, 1.8), (0.2, 2.8), (0.5, 1.8), (0.5, 2.8)])*mu_myo
ref = json.load(open(os.path.join(WORK, "article_ref_results.json"))); R, ZT, ZIN = ref["EL_R"], ref["EL_TOP"], ref["EL_IN"]
f = np.load(os.path.join(WORK, "article_ref_fields.npz")); P, T, E, in_t, loc = f["P"], f["T"], f["E"], f["in_t"], f["loc"]
zc, zc2 = -ZIN+R, ZT-R
on_arc = ((P[:, 1] <= zc+1e-9) & (np.abs(np.hypot(P[:, 0], P[:, 1]-zc)-R) < 1e-8)) | ((P[:, 1] >= zc2-1e-9) & (np.abs(np.hypot(P[:, 0], P[:, 1]-zc2)-R) < 1e-8))
smax = 0.0; nedge = 0
for a, b in ((0, 1), (1, 2), (2, 0)):
    m = on_arc[T[:, a]] & on_arc[T[:, b]]
    if m.any():
        ln = np.hypot(*(P[T[m, a]]-P[T[m, b]]).T); ln = ln[ln < 0.5e-3]      # exclut une corde eventuelle a travers l'electrode
        smax = max(smax, float((ln**2/(8*R)).max())); nedge += len(ln)
out["sagitta_max_m"] = smax; out["n_arc_edges"] = nedge
shell = in_t & (E >= 416e2) & (E <= 700e2); out["shell_gap_pct"] = float(100*loc[shell].sum()/loc.sum())
cen = P[T].mean(1); out["far_gap_pct"] = float(100*loc[np.hypot(cen[:, 0], cen[:, 1]) > 5e-3].sum()/loc.sum())
g = np.load(os.path.join(WORK, "article_ref_mesh30k.npz")); out["mesh30k_nt"] = int(len(g["T"]))
out["mesh30k_level"] = int([h["nt"] for h in ref["history"]].index(out["mesh30k_nt"]))
hm = json.load(open(os.path.join(WORK, "article_hemi_results.json")))
h = np.load(os.path.join(WORK, "article_hemi_fields.npz")); Ph, Th, loch = h["P"], h["T"], h["loc"]; ch = Ph[Th].mean(1)
d = np.hypot(ch[:, 0]-hm["EL_R"], ch[:, 1]-hm["EL_TOP"])
out["hemi_edge_gap_pct"] = float(100*loch[d < 10e-6].sum()/loch.sum()); out["hemi_hmin_m"] = float(hm["history"][-1]["h_min"])
out["ref_hmin_m"] = float(ref["history"][-1]["h_min"])
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
json.dump(out, open(os.path.join(HERE, "results", "extra.json"), "w"), indent=1)
for k, v in out.items(): print(f"{k:22s} {v}")
