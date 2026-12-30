"""Exposed volume of the oesophageal wall behind the posterior wall of the left atrium (Section 4.6, Table 5, Figure 7).

Layered axisymmetric geometry: blood | atrial wall (2.2 mm) | fat (d_fat) | oesophageal wall (3.6 mm) | return tissue.
Electrode and current-driven runs as in validation_porcine.py. Fat and oesophageal wall are linear.
For a linear region of conductivity s, the volume where the exact field exceeds a level Eth is bounded from above by
    2 pi min_t [ mu{E_h >= Eth - t in the region} + 2 (U - L) / (s t^2) ].

    python3 oesophagus_runs.py one <fat mm> <current A> [max triangles] [fat conductivity]   # one case
    python3 oesophagus_runs.py all [max triangles]      # the 15 cases of the article, one after the other (about 3 h)
    python3 oesophagus_runs.py collect                  # finest level of every case -> results/oesophagus_results.json
"""
import os, sys, json, time, inspect, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ.setdefault("PFA_TIP", "capsule"); os.environ.setdefault("PFA_SOLVER", "amg")
import poc_pfa_v2 as v2
from validation_porcine import set_geometry

Z_T, T_OES = 2.2e-3, 3.6e-3            # atrial wall, oesophageal wall (m)
SIG_OES = 0.54                         # S/m
SIG_FAT_NOMINAL = 0.043                # S/m
LEVELS = (300, 416, 535, 1070, 1500)   # V/cm
OUT = os.path.join(HERE, "oesophagus_runs")
CFG = dict(d_fat=None, sig_fat=None, z1=None, z2=None, interfaces=())

_BUILD_SRC = inspect.getsource(v2.build_mesh)
_MESH_INIT = v2.Mesh.__init__


def _mesh_init(self, P, T):
    _MESH_INIT(self, P, T)
    zc = self.cen[:, 1]
    self.in_fat = (zc < -Z_T) & (zc > CFG["z1"])
    self.in_oes = (zc < CFG["z1"]) & (zc > CFG["z2"])
    self.sig_lin = np.where(self.in_blood, v2.SIG_BLOOD,
                   np.where(self.in_fat, CFG["sig_fat"], np.where(self.in_oes, SIG_OES, v2.SIG_BODY)))
    z = self.X[:, :, 1]                # no element may cross an interface
    for zi in set(CFG["interfaces"] + (-Z_T,)):
        assert np.all((z.max(1) <= zi+1e-9) | (z.min(1) >= zi-1e-9)), "element across z = %g" % zi


def configure(d_fat_mm, sig_fat=SIG_FAT_NOMINAL):
    """Sets the layered geometry in the solver module: same meshing instructions, plus the horizontal interfaces."""
    d = d_fat_mm*1e-3
    z1 = -Z_T - d; z2 = z1 - T_OES
    CFG.update(d_fat=d, sig_fat=float(sig_fat), z1=z1, z2=z2, interfaces=(z1, z2) if d > 0 else (z2,))
    v2.Z_T = Z_T
    set_geometry(tip="capsule")
    src = _BUILD_SRC
    old = "    occ.fragment([(2, bod), (2, tis), (2, blo)], [(2, ele), (1, ln)])"
    new = ("    _extra = []\n"
           "    for _z in EXTRA_Z:\n"
           "        _extra.append((1, occ.addLine(occ.addPoint(0, _z, 0), occ.addPoint(RW, _z, 0))))\n"
           "    occ.fragment([(2, bod), (2, tis), (2, blo)], [(2, ele), (1, ln)] + _extra)")
    old2 = "(1, Z_B), (1, -Z_T-Z_BODY)):"
    assert old in src and old2 in src
    src = src.replace(old, new).replace(old2, "(1, Z_B), (1, -Z_T-Z_BODY)) + tuple((1, _z) for _z in EXTRA_Z):")
    v2.EXTRA_Z = CFG["interfaces"]
    exec(compile(src, "build_mesh_layered", "exec"), v2.__dict__)
    v2.Mesh.__init__ = _mesh_init


def exposed(m, E, Eth, gap, region, sig_region, nt_scan=400):
    """Volume of the region where |E| >= Eth (mm3): computed value and guaranteed upper bound."""
    eta2 = 2.0*max(gap, 0.0)/sig_region
    mw = m.area*m.rw
    ts = np.geomspace(0.002*Eth, 0.999*Eth, nt_scan)
    hi = np.array([np.sum(mw[region & (E >= Eth-t)]) + eta2/t**2 for t in ts])
    k = int(np.argmin(hi))
    return dict(Eth_Vcm=Eth/100, vol=1e9*2*np.pi*float(np.sum(mw[region & (E >= Eth)])),
                hi=1e9*2*np.pi*float(hi[k]), t_hi_Vcm=float(ts[k])/100)


def adaptive(law, V0, nmax, levels=14, log=None):
    v2.V0 = float(V0)
    P, T = v2.build_mesh(0.3e-3, 5e-3)
    sig_prev = cen_prev = None
    t0 = time.time()
    for lev in range(levels):
        m = v2.Mesh(P, T)
        sig0 = None
        if sig_prev is not None:
            from scipy.spatial import cKDTree
            _, nn = cKDTree(cen_prev).query(m.cen)
            sig0 = np.where(m.in_t, sig_prev[nn], m.sig_lin)
        pr, du, loc, L, cross = v2.solve_all(m, law, 8, sig0=sig0)
        if log is not None:
            U = pr["U"]; gap = U-L
            les = v2.certified_volume(m, pr["E"], 535e2, U, L, law.s0)
            d, w = v2.lesion_depth_diam(m, pr["E"], 535e2)
            rec = dict(level=lev, nt=m.nt, nt_oes=int(m.in_oes.sum()), U=U, L=L, gap=gap, I_A=pr["I"], I_dual_A=2*np.pi*du["Psi"],
                       lesion=[les["vol_lo_mm3"], les["vol_mm3"], les["vol_hi_mm3"]], depth_mm=d, width_mm=w,
                       Emax_oes_Vcm=float(pr["E"][m.in_oes].max())/100, time_s=time.time()-t0,
                       oes=[exposed(m, pr["E"], th*100, gap, m.in_oes, SIG_OES) for th in LEVELS])
            log.append(rec)
            print(f"[{lev}] nt={m.nt:8d} gap={gap:.3e} I={pr['I']:.2f} A lesion {les['vol_mm3']:.0f} [{les['vol_lo_mm3']:.0f};{les['vol_hi_mm3']:.0f}] "
                  f"depth {d:.2f} Emax_oes={rec['Emax_oes_Vcm']:.0f}  " +
                  "  ".join(f"{o['Eth_Vcm']:.0f}:{o['vol']:.1f}<={o['hi']:.1f}" for o in rec["oes"]) + f"  ({rec['time_s']:.0f} s)", flush=True)
        if m.nt > nmax or lev == levels-1:
            break
        _, sizes = v2.mark_and_sizes(m, loc)
        sig_prev, cen_prev = pr["sig"], m.cen
        P, T = v2.build_mesh(size_view=(m.P, m.T, sizes))
    return m, pr, du, L


def find_voltage(law, I_target, V_start=1500.0, tol=2e-3):
    """Fixed point V <- V I_target / I(V) on an adaptive mesh of about 25 000 triangles."""
    V0 = V_start
    for k in range(8):
        I = adaptive(law, V0, 25000)[1]["I"]
        print(f"  voltage search: V={V0:.1f} V -> I={I:.3f} A (target {I_target})", flush=True)
        if abs(I-I_target)/I_target < tol:
            break
        V0 *= I_target/I
    return V0


def tag(d_fat_mm, I, sig_fat):
    return f"d{d_fat_mm:g}_I{I:g}" + ("" if sig_fat == SIG_FAT_NOMINAL else f"_sf{sig_fat:g}")


def run_one(d_fat_mm, I_target, nmax=2500000, sig_fat=SIG_FAT_NOMINAL):
    configure(d_fat_mm, sig_fat)
    law = v2.Law(0.35, 2.3)
    V0 = find_voltage(law, I_target)
    hist = []
    adaptive(law, V0, nmax, log=hist)
    os.makedirs(OUT, exist_ok=True)
    json.dump(dict(D_FAT_mm=float(d_fat_mm), Z_T_mm=Z_T*1e3, T_OES_mm=T_OES*1e3, SIG_FAT=float(sig_fat), SIG_OES=SIG_OES,
                   I_target=float(I_target), V0=V0, history=hist),
              open(os.path.join(OUT, f"res_{tag(d_fat_mm, I_target, sig_fat)}.json"), "w"), indent=1)


CASES = [(d, I, SIG_FAT_NOMINAL) for I in (19, 22, 25) for d in (0, 1, 2, 4)] + [(d, 25, 0.024) for d in (1, 2, 4)]


def collect():
    cases = []
    for f in sorted(glob.glob(os.path.join(OUT, "res_*.json"))):
        d = json.load(open(f)); h = d["history"][-1]
        cases.append(dict(sig_fat=d["SIG_FAT"], sig_oes=d["SIG_OES"], I=d["I_target"], d_fat_mm=d["D_FAT_mm"], wall_mm=d["Z_T_mm"],
                          oes_mm=d["T_OES_mm"], V0=d["V0"], nt=h["nt"], U=h["U"], L=h["L"], gap=h["gap"], I_model=h["I_A"],
                          I_dual=h["I_dual_A"], Emax_oes_Vcm=h["Emax_oes_Vcm"], lesion_mm3=h["lesion"], depth_mm=h["depth_mm"],
                          time_s=h["time_s"],
                          levels={f"{o['Eth_Vcm']:.0f}": dict(vol_mm3=o["vol"], vol_hi_mm3=o["hi"], t_hi_Vcm=o["t_hi_Vcm"]) for o in h["oes"]}))
    cases.sort(key=lambda c: (c["sig_fat"] != SIG_FAT_NOMINAL, c["I"], c["d_fat_mm"]))
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(dict(cases=cases), open(os.path.join(HERE, "results", "oesophagus_results.json"), "w"), indent=1)
    print(len(cases), "cases -> results/oesophagus_results.json")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "collect"
    if mode == "one":
        a = sys.argv[2:]
        run_one(float(a[0]), float(a[1]), int(a[2]) if len(a) > 2 else 2500000, float(a[3]) if len(a) > 3 else SIG_FAT_NOMINAL)
    elif mode == "all":
        for d, I, sf in CASES:
            print(f"=== fat {d} mm, {I} A, fat conductivity {sf} S/m", flush=True)
            run_one(d, I, int(sys.argv[2]) if len(sys.argv) > 2 else 2500000, sf)
        collect()
    else:
        collect()
