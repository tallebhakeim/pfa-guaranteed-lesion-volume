"""Calculs de reference de l'article (10/11/2026). Geometrie corrigee : capsule 2,67 mm x 3,5 mm, apex a 0,5 mm.
Cas de reference : loi nominale, V0 = tension donnant 22 A (lue dans validation_porcine_results.json).

  python3 article_runs.py ref      -> article_ref_results.json / _fields.npz / _mesh30k.npz   (adaptatif, ~3-6 M triangles)
  python3 article_runs.py hemi     -> article_hemi_results.json                               (sommet plat : deux coins)
  python3 article_runs.py uniform  -> article_uniform_results.json                            (raffinement uniforme)
  python3 article_runs.py linear   -> article_linear_results.json                             (A = 1 : Prager-Synge, bornes d'impedance)
  python3 article_runs.py all
"""
import os, sys, json, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("PFA_TIP", "capsule")
os.environ.setdefault("PFA_SOLVER", "amg")
import poc_pfa_v2 as V
from validation_porcine import set_geometry

THRESH = [416e2, 535e2, 700e2]
VAL = json.load(open(os.path.join(HERE, "validation_porcine_results.json")))
V0_REF = [c["V0_nominal"] for c in VAL["verma"] if abs(c["I"]-22.0) < 1e-9][0]


def record(m, pr, du, loc, L, cross, law, t_level, t_total):
    U = pr["U"]
    rec = dict(nt=m.nt, np=m.np, U=U, L=L, gap=U-L, gap_rel=(U-L)/(0.5*(U+L)), eta2=2*(U-L)/law.s0,
               I=pr["I"], I_dual=2*np.pi*du["Psi"], cross_ratio=cross/(V.V0*du["Psi"]), loc_min=float(loc.min()),
               loc_neg_sum=float(loc[loc < 0].sum()), Emax_Vcm=float(pr["E"].max())/100, h_min=float(m.h.min()),
               it_primal=pr["iters"], it_dual=du["iters"], level_s=t_level, total_s=t_total, thresholds={})
    mw = m.area*m.rw
    for Eth in THRESH:
        cv = V.certified_volume(m, pr["E"], Eth, U, L, law.s0)
        d, w = V.lesion_depth_diam(m, pr["E"], Eth)
        tlo, thi = cv["t_lo_Vcm"]*100, cv["t_hi_Vcm"]*100
        rec["thresholds"][f"{Eth/100:.0f}"] = dict(
            depth_mm=d, diam_mm=w, vol_mm3=cv["vol_mm3"], vol_lo_mm3=cv["vol_lo_mm3"], vol_hi_mm3=cv["vol_hi_mm3"],
            t_lo_Vcm=cv["t_lo_Vcm"], t_hi_Vcm=cv["t_hi_Vcm"],
            mes_lo_m3=float(np.sum(mw[m.in_t & (pr["E"] >= Eth+tlo)])), mes_hi_m3=float(np.sum(mw[m.in_t & (pr["E"] >= Eth-thi)])),
            mes_nom_m3=float(np.sum(mw[m.in_t & (pr["E"] >= Eth)])))
    return rec


def adaptive_run(name, law, V0, nmax, levels=14, save_fields=True):
    V.V0 = float(V0); t0 = time.time()
    P, T = V.build_mesh(0.3e-3, 5e-3)
    sig_prev = cen_prev = None; hist = []; saved30 = False
    for lev in range(levels):
        tl = time.time()
        m = V.Mesh(P, T)
        sig0 = None
        if sig_prev is not None:
            from scipy.spatial import cKDTree
            _, nn = cKDTree(cen_prev).query(m.cen)
            sig0 = np.where(m.in_t, sig_prev[nn], m.sig_lin)
        st0 = dict(V._SOLVE_STATS)
        pr, du, loc, L, cross = V.solve_all(m, law, 8, sig0=sig0)
        rec = record(m, pr, du, loc, L, cross, law, time.time()-tl, time.time()-t0)
        rec["amg_setup_s"] = V._SOLVE_STATS["t_setup"]-st0["t_setup"]; rec["amg_solve_s"] = V._SOLVE_STATS["t_solve"]-st0["t_solve"]
        n_amg = V._SOLVE_STATS["n_amg"]-st0["n_amg"]
        rec["amg_it_mean"] = (V._SOLVE_STATS["it_amg"]-st0["it_amg"])/n_amg if n_amg else 0.0
        hist.append(rec)
        th = rec["thresholds"]["535"]
        print(f"[{name} {lev}] nt={m.nt:8d} gap={rec['gap']:.3e} eta2={rec['eta2']:.3g} I={rec['I']:.4f}/{rec['I_dual']:.4f} "
              f"vol {th['vol_mm3']:.0f} [{th['vol_lo_mm3']:.0f};{th['vol_hi_mm3']:.0f}] Emax={rec['Emax_Vcm']:.0f} niveau {rec['level_s']:.0f} s", flush=True)
        if save_fields and not saved30 and m.nt > 20000:
            np.savez(os.path.join(HERE, f"article_{name}_mesh30k.npz"), P=m.P, T=m.T, loc=loc, E=pr["E"], in_t=m.in_t); saved30 = True
        with open(os.path.join(HERE, f"article_{name}_results.json"), "w") as f:
            json.dump(dict(name=name, V0=V0, s0=law.s0, A=law.A, tip=V.TIP, EL_R=V.EL_R, EL_TOP=V.EL_TOP, EL_IN=V.EL_IN, history=hist), f, indent=1)
        if m.nt > nmax or lev == levels-1:
            break
        _, sizes = V.mark_and_sizes(m, loc)
        sig_prev, cen_prev = pr["sig"], m.cen
        tm = time.time()
        P, T = V.build_mesh(size_view=(m.P, m.T, sizes))
        hist[-1]["mesh_next_s"] = time.time()-tm
    if save_fields:
        np.savez(os.path.join(HERE, f"article_{name}_fields.npz"), P=m.P, T=m.T, v=pr["v"], E=pr["E"], in_t=m.in_t, loc=loc, sig=pr["sig"])
    return hist


def uniform_run(law, V0, nlev=6):
    V.V0 = float(V0); hist = []; t0 = time.time()
    for k in range(nlev):
        s = 0.5**k; tl = time.time()
        P, T = V.build_mesh(0.3e-3*s, 5e-3*s)
        m = V.Mesh(P, T)
        pr, du, loc, L, cross = V.solve_all(m, law, 8)
        rec = record(m, pr, du, loc, L, cross, law, time.time()-tl, time.time()-t0); rec["scale"] = s
        hist.append(rec)
        th = rec["thresholds"]["535"]
        print(f"[uniform {k}] nt={m.nt:8d} gap={rec['gap']:.3e} eta2={rec['eta2']:.3g} vol {th['vol_mm3']:.0f} [{th['vol_lo_mm3']:.0f};{th['vol_hi_mm3']:.0f}] {rec['level_s']:.0f} s", flush=True)
        with open(os.path.join(HERE, "article_uniform_results.json"), "w") as f:
            json.dump(dict(name="uniform", V0=V0, history=hist), f, indent=1)
    return hist


def linear_run(V0, nmax=500000):
    """A = 1 : probleme lineaire, les bornes sont celles de Prager-Synge et encadrent l'impedance :
    Pi(u) = V0 I/(4 pi) => R = V0/I dans [V0^2/(4 pi U), V0^2/(4 pi L)]."""
    law = V.Law(0.35, 1.0)
    hist = adaptive_run("linear", law, V0, nmax, save_fields=False)
    for h in hist:
        h["R_lo_ohm"] = V0**2/(4*np.pi*h["U"]); h["R_hi_ohm"] = V0**2/(4*np.pi*h["L"])
        h["R_primal_ohm"] = V0/h["I"]; h["R_dual_ohm"] = V0/h["I_dual"]
    with open(os.path.join(HERE, "article_linear_results.json"), "w") as f:
        json.dump(dict(name="linear", V0=V0, s0=0.35, A=1.0, history=hist), f, indent=1)
    h = hist[-1]
    print(f"[linear] R dans [{h['R_lo_ohm']:.4f} ; {h['R_hi_ohm']:.4f}] ohm ; V0/I primal {h['R_primal_ohm']:.4f}, dual {h['R_dual_ohm']:.4f}", flush=True)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    nominal = V.Law(0.35, 2.3)
    print(f"V0 de reference (22 A, loi nominale) : {V0_REF:.2f} V", flush=True)
    if what in ("uniform", "all"):
        set_geometry(tip="capsule"); uniform_run(nominal, V0_REF)
    if what in ("linear", "all"):
        set_geometry(tip="capsule"); linear_run(V0_REF)
    if what in ("ref", "all"):
        set_geometry(tip="capsule"); adaptive_run("ref", nominal, V0_REF, 3000000)
    if what in ("hemi", "all"):
        set_geometry(tip="hemi"); adaptive_run("hemi", nominal, V0_REF, 3000000)
