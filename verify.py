"""Quick check (about one minute): solves the first level of the reference case (22 A, nominal law) and of the
linear case, checks the properties that make the bounds valid, and compares with the stored results of the article.
It then does the same for one oesophagus case (22 A, 1 mm of fat).
Exit code 0 if every check passes."""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ.setdefault("PFA_TIP", "capsule"); os.environ.setdefault("PFA_SOLVER", "amg")
import poc_pfa_v2 as V
from validation_porcine import set_geometry
np.seterr(divide="ignore", invalid="ignore")   # guarded divisions (np.where) in the exact integration of 1/r

ok = True
def check(name, cond, info=""):
    global ok; ok = ok and bool(cond)
    print(("PASS " if cond else "FAIL ") + name + ("  " + info if info else ""))

for tag, A in [("ref", 2.3), ("linear", 1.0)]:
    ref = json.load(open(os.path.join(HERE, f"article_{tag}_results.json")))
    set_geometry(tip="capsule"); V.V0 = float(ref["V0"])
    law = V.Law(0.35, A)
    P, T = V.build_mesh(0.3e-3, 5e-3); m = V.Mesh(P, T)
    pr, du, loc, L, cross = V.solve_all(m, law, 8)
    U = pr["U"]; h = ref["history"][0]
    check(f"[{tag}] lower bound <= upper bound", L <= U, f"L = {L:.6f}, U = {U:.6f} W/rad")
    check(f"[{tag}] local terms sum to the gap", abs(loc.sum()-(U-L)) <= 1e-6*abs(U), f"{loc.sum():.6e} vs {U-L:.6e}")
    check(f"[{tag}] local terms non-negative (to rounding)", loc.min() >= -1e-9*abs(U), f"min = {loc.min():.2e}")
    check(f"[{tag}] primal and dual currents agree within 10 % on this coarse mesh", abs(pr["I"]-2*np.pi*du["Psi"]) <= 0.10*abs(pr["I"]),
          f"{pr['I']:.4f} and {2*np.pi*du['Psi']:.4f} A")
    if m.nt == h["nt"]:
        check(f"[{tag}] same bounds as the stored level 0", abs(U-h["U"]) <= 1e-6*abs(U) and abs(L-h["L"]) <= 1e-6*abs(U),
              f"U {U:.8f}/{h['U']:.8f}, L {L:.8f}/{h['L']:.8f}")
    else:
        print(f"NOTE [{tag}] the mesh differs from the stored one ({m.nt} vs {h['nt']} triangles, other gmsh version): "
              "values not compared")
    if A > 1:
        cv = V.certified_volume(m, pr["E"], 535e2, U, L, law.s0)
        check("[ref] nominal volume inside its guaranteed interval", cv["vol_lo_mm3"] <= cv["vol_mm3"] <= cv["vol_hi_mm3"],
              f"{cv['vol_mm3']:.0f} in [{cv['vol_lo_mm3']:.0f}; {cv['vol_hi_mm3']:.0f}] mm3")
        t = ref["history"][-1]["thresholds"]["535"]
        check("[ref] interval of the finest stored mesh inside the interval of this coarse mesh",
              cv["vol_lo_mm3"] <= t["vol_lo_mm3"] and t["vol_hi_mm3"] <= cv["vol_hi_mm3"],
              f"[{t['vol_lo_mm3']:.0f}; {t['vol_hi_mm3']:.0f}] mm3")
    else:
        Rlo, Rhi = V.V0**2/(4*np.pi*U), V.V0**2/(4*np.pi*L); hh = ref["history"][-1]
        check("[linear] stored impedance interval inside the interval of this coarse mesh",
              Rlo <= hh["R_lo_ohm"] and hh["R_hi_ohm"] <= Rhi, f"[{hh['R_lo_ohm']:.3f}; {hh['R_hi_ohm']:.3f}] in [{Rlo:.2f}; {Rhi:.2f}] ohm")
# oesophagus case of Section 4.6: 22 A, 1 mm of fat, first level at the stored electrode potential
import oesophagus_runs as O
st = json.load(open(os.path.join(HERE, "oesophagus_runs", "res_d1_I22.json")))
O.configure(1.0); V.V0 = float(st["V0"])
law = V.Law(0.35, 2.3)
P, T = V.build_mesh(0.3e-3, 5e-3); m = V.Mesh(P, T)
pr, du, loc, L, cross = V.solve_all(m, law, 8)
U = pr["U"]; h = st["history"][0]; fin = st["history"][-1]
check("[oesophagus] lower bound <= upper bound", L <= U, f"L = {L:.6f}, U = {U:.6f} W/rad")
if m.nt == h["nt"]:
    check("[oesophagus] same bounds as the stored level 0", abs(U-h["U"]) <= 1e-6*abs(U) and abs(L-h["L"]) <= 1e-6*abs(U),
          f"U {U:.8f}/{h['U']:.8f}, L {L:.8f}/{h['L']:.8f}")
else:
    print(f"NOTE [oesophagus] the mesh differs from the stored one ({m.nt} vs {h['nt']} triangles): values not compared")
for th, o in zip(O.LEVELS, fin["oes"]):
    e = O.exposed(m, pr["E"], th*100.0, U-L, m.in_oes, O.SIG_OES)
    check(f"[oesophagus] {th} V/cm: finest computed volume below the bound of this coarse mesh", o["vol"] <= e["hi"],
          f"{o['vol']:.1f} <= {e['hi']:.0f} mm3")
print("ALL CHECKS PASS" if ok else "SOME CHECKS FAILED"); sys.exit(0 if ok else 1)
