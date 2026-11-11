"""Validation contre les lesions porcines publiees (09/11/2026).

Jeu principal : Verma et al., J Cardiovasc Electrophysiol 2023;34:99-107 (epub 2022), doi 10.1111/jce.15734, PMC10100505.
  Catheter TactiCath SE 3,5 mm (tip = LONGUEUR 3,5 mm, 7,5 F ~ 2,5 mm de diametre), irrigue, force de contact 15-25 g,
  PEF monopolaire biphasique, 3 reglages designes par leur COURANT de crete : 19, 22, 25 A ; 65 ablations ventriculaires,
  4 porcs, TTC aigu (tranches de 2 mm). Table 1 :
      19 A : profondeur 5,7 +/- 1,5 mm (n = 14), largeur 5,8 +/- 1,6 mm
      22 A : profondeur 7,2 +/- 2,0 mm (n = 16), largeur 7,0 +/- 1,7 mm
      25 A : profondeur 8,2 +/- 1,6 mm (n = 18), largeur 7,2 +/- 1,6 mm
  (le « volume » de l'article, 50,2 / 92,4 / 111,3 mm3, vaut 0,5 (4/3) pi (w/2)^2 (d/2) ; on recalcule ici le demi-
  ellipsoide (2/3) pi (w/2)^2 d, qui est le volume coherent avec une lesion de profondeur d et de largeur w.)
  Le modele est pilote EN COURANT : on cherche V0 tel que I(V0) = I_cible, car le champ proche d'une source focale est
  fixe par le courant, pas par la tension (l'impedance du trajet de retour n'est pas connue).

Jeu secondaire : Miklavcic et al., Sci Rep 2024;14:32063, doi 10.1038/s41598-024-83683-y (PMC11686391).
  Catheter Conductr 8 F, tip 5 mm, indentation 0,5 mm, 1500 V, 8 trains : profondeur moyenne 4-5 mm (IRM LGE) ;
  seuils letaux ajustes (medianes) 417 V/cm (24 h), 484 (7 j), 457 (6 sem) pour 8 trains ; parametres : sang 0,7 S/m,
  myocarde 0,5 // et 0,375 perp, facteur 2,65, transition 550 +/- 500 V/cm, tissu de retour 0,38 S/m.

Geometrie du modele : electrode capsule (bout et sommet hemispheriques), diametre 2,67 mm (8 F), apex enfonce de 0,5 mm,
axisymetrique, sang 10 mm / myocarde 10 mm / tissu de retour 50 mm (comme poc_pfa_v2). Bornes garanties : poc_pfa_v2.

Sorties : validation_porcine_results.json, validation_porcine_table.txt, fig_validation_porcine.png (fig_validation_porcine.py)
"""
import os, sys, json, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("PFA_TIP", "capsule")
os.environ.setdefault("PFA_SOLVER", "amg")
import poc_pfa_v2 as V

THRESH = [300e2, 416e2, 535e2, 700e2, 900e2]                   # V/m
VERMA = [dict(I=19.0, d=5.7, sd_d=1.5, w=5.8, sd_w=1.6, n=14),
         dict(I=22.0, d=7.2, sd_d=2.0, w=7.0, sd_w=1.7, n=16),
         dict(I=25.0, d=8.2, sd_d=1.6, w=7.2, sd_w=1.6, n=18)]
for c in VERMA:
    c["vol_ellipsoid"] = (2/3)*np.pi*(c["w"]/2)**2*c["d"]
    c["vol_paper"] = 0.5*(4/3)*np.pi*(c["w"]/2)**2*(c["d"]/2)


def set_geometry(tip="capsule", diam=2.67e-3, length=3.5e-3, insertion=0.5e-3):
    V.TIP = tip
    V.EL_R = diam/2
    V.EL_IN = insertion
    V.EL_ZC = -insertion + V.EL_R
    V.EL_TOP = -insertion + length
    V.EL_ZC2 = V.EL_TOP - V.EL_R
    assert V.EL_ZC < V.EL_UP < V.EL_TOP and (tip != "capsule" or V.EL_UP < V.EL_ZC2), (V.EL_ZC, V.EL_UP, V.EL_TOP, V.EL_ZC2)


def adaptive(law, V0, nmax, levels=14, theta=0.7, quiet=False):
    """Boucle adaptative complete a la tension V0 ; retourne le dernier niveau (m, pr, du, loc, L) et l'historique court."""
    V.V0 = float(V0)
    P, T = V.build_mesh(0.3e-3, 5e-3)
    sig_prev = cen_prev = None; hist = []
    for lev in range(levels):
        m = V.Mesh(P, T)
        sig0 = None
        if sig_prev is not None:
            from scipy.spatial import cKDTree
            _, nn = cKDTree(cen_prev).query(m.cen)
            sig0 = np.where(m.in_t, sig_prev[nn], m.sig_lin)
        pr, du, loc, L, cross = V.solve_all(m, law, 8, sig0=sig0)
        hist.append(dict(nt=m.nt, U=pr["U"], L=L, I=pr["I"], I_dual=2*np.pi*du["Psi"]))
        if not quiet:
            print(f"      [{lev}] nt={m.nt:8d} gap={pr['U']-L:.3e} I={pr['I']:.3f} A", flush=True)
        if m.nt > nmax or lev == levels-1:
            break
        _, sizes = V.mark_and_sizes(m, loc, theta=theta)
        sig_prev, cen_prev = pr["sig"], m.cen
        P, T = V.build_mesh(size_view=(m.P, m.T, sizes))
    return m, pr, du, loc, L, hist


def current_at(law, V0, nmax=25000):
    m, pr, du, loc, L, _ = adaptive(law, V0, nmax, quiet=True)
    return pr["I"]


def find_voltage(law, I_target, V_start=1500.0, tol=2e-3):
    """Point fixe V <- V I_cible / I(V) sur un maillage adaptatif ~25 k triangles (I converge tres vite en maillage)."""
    V0 = V_start
    for k in range(8):
        I = current_at(law, V0)
        print(f"    recherche de tension : V={V0:.1f} V -> I={I:.3f} A (cible {I_target})", flush=True)
        if abs(I-I_target)/I_target < tol:
            break
        V0 *= I_target/I
    return V0, I


def summarize(m, pr, du, loc, L, law):
    U = pr["U"]
    out = dict(nt=m.nt, U=U, L=L, gap=U-L, eta2=2*(U-L)/law.s0, I=pr["I"], I_dual=2*np.pi*du["Psi"],
               Emax_Vcm=float(pr["E"].max())/100, thresholds={})
    for Eth in THRESH:
        cv = V.certified_volume(m, pr["E"], Eth, U, L, law.s0)
        d, w = V.lesion_depth_diam(m, pr["E"], Eth)
        out["thresholds"][f"{Eth/100:.0f}"] = dict(depth_mm=d, diam_mm=w, vol_mm3=cv["vol_mm3"],
                                                  vol_lo_mm3=cv["vol_lo_mm3"], vol_hi_mm3=cv["vol_hi_mm3"])
    return out


def main(nmax_nominal=1500000, nmax_box=400000):
    t0 = time.time()
    results = dict(geometry=dict(tip="capsule", diam_mm=2.67, length_mm=3.5, insertion_mm=0.5), thresholds_Vcm=[e/100 for e in THRESH],
                   verma=[], miklavcic=None)
    set_geometry()
    print(f"geometrie : capsule, diametre {2*V.EL_R*1e3:.2f} mm, sommet z = {V.EL_TOP*1e3:.2f} mm, apex z = {-V.EL_IN*1e3:.2f} mm", flush=True)
    nominal = V.Law(0.35, 2.3)
    box = [(s0, A) for s0 in (0.2, 0.5) for A in (1.8, 2.8)]
    for case in VERMA:
        print(f"\n=== Verma {case['I']:.0f} A", flush=True)
        rec = dict(case)
        V0, I = find_voltage(nominal, case["I"])
        rec["V0_nominal"] = V0
        print(f"  loi nominale, V0 = {V0:.0f} V, raffinement jusqu'a {nmax_nominal} triangles", flush=True)
        m, pr, du, loc, L, hist = adaptive(nominal, V0, nmax_nominal)
        rec["nominal"] = summarize(m, pr, du, loc, L, nominal)
        rec["nominal"]["history"] = hist
        rec["box"] = []
        for s0, A in box:
            law = V.Law(s0, A)
            Vb, Ib = find_voltage(law, case["I"], V_start=V0)
            print(f"  pave s0={s0} A={A} : V0 = {Vb:.0f} V", flush=True)
            m, pr, du, loc, L, _ = adaptive(law, Vb, nmax_box, quiet=True)
            sb = summarize(m, pr, du, loc, L, law); sb.update(s0=s0, A=A, V0=Vb)
            rec["box"].append(sb)
            th = sb["thresholds"]["535"]
            print(f"      nt={sb['nt']} I={sb['I']:.3f} prof={th['depth_mm']:.2f} diam={th['diam_mm']:.2f} vol={th['vol_mm3']:.0f} [{th['vol_lo_mm3']:.0f};{th['vol_hi_mm3']:.0f}]", flush=True)
        results["verma"].append(rec)
        th = rec["nominal"]["thresholds"]
        print("  nominal :", {k: (round(v['depth_mm'], 2), round(v['diam_mm'], 2), round(v['vol_mm3']), round(v['vol_lo_mm3']), round(v['vol_hi_mm3'])) for k, v in th.items()}, flush=True)
        with open(os.path.join(HERE, "validation_porcine_results.json"), "w") as f:
            json.dump(results, f, indent=1)
        print(f"  ({time.time()-t0:.0f} s)", flush=True)

    # --- Miklavcic 2024 : tip 5 mm, 8 F, 1500 V, indentation 0,5 mm ; seuils 8 trains 417 / 457 / 484 V/cm
    print("\n=== Miklavcic 2024 : tip 5 mm, 1500 V", flush=True)
    set_geometry(length=5.0e-3)
    m, pr, du, loc, L, hist = adaptive(nominal, 1500.0, nmax_nominal)
    mk = summarize(m, pr, du, loc, L, nominal)
    for Eth in (417e2, 457e2, 484e2):
        cv = V.certified_volume(m, pr["E"], Eth, pr["U"], L, nominal.s0); d, w = V.lesion_depth_diam(m, pr["E"], Eth)
        mk["thresholds"][f"{Eth/100:.0f}"] = dict(depth_mm=d, diam_mm=w, vol_mm3=cv["vol_mm3"], vol_lo_mm3=cv["vol_lo_mm3"], vol_hi_mm3=cv["vol_hi_mm3"])
    mk["measured"] = dict(depth_mm="4-5 (moyenne, 8 trains 1500 V, IRM LGE)", LET_8trains_Vcm=[417, 484, 457])
    results["miklavcic"] = mk
    print("  nominal :", {k: (round(v['depth_mm'], 2), round(v['diam_mm'], 2), round(v['vol_mm3'])) for k, v in mk["thresholds"].items()}, flush=True)
    with open(os.path.join(HERE, "validation_porcine_results.json"), "w") as f:
        json.dump(results, f, indent=1)

    # --- tableau texte
    lines = ["VALIDATION PORCINE (capsule 2,67 mm x 3,5 mm, apex a 0,5 mm, loi de Kos nominale s0 = 0,35 S/m, A = 2,3 ; pave s0 {0,2 ; 0,5} x A {1,8 ; 2,8})",
             "Verma 2023 (JCE) : courant de crete -> tension trouvee ; mesure TTC vs modele (profondeur, largeur = diametre max de la lesion, volume)", ""]
    for rec in results["verma"]:
        lines.append(f"I = {rec['I']:.0f} A  (V0 = {rec['V0_nominal']:.0f} V, N = {rec['nominal']['nt']}, ecart garanti {rec['nominal']['gap']:.3g}, eta2 = {rec['nominal']['eta2']:.3g})")
        lines.append(f"  mesure : profondeur {rec['d']} +/- {rec['sd_d']} mm, largeur {rec['w']} +/- {rec['sd_w']} mm (n = {rec['n']}), volume demi-ellipsoide {rec['vol_ellipsoid']:.0f} mm3 (article : {rec['vol_paper']:.1f})")
        lines.append("  seuil   prof. nominale [pave]      diam. nominal [pave]     volume nominal [pave]      volume GARANTI (discretisation, loi nominale)")
        for k, v in rec["nominal"]["thresholds"].items():
            ds = [b["thresholds"][k]["depth_mm"] for b in rec["box"]]; ws = [b["thresholds"][k]["diam_mm"] for b in rec["box"]]
            vs = [b["thresholds"][k]["vol_mm3"] for b in rec["box"]]
            lines.append(f"  {k:>4} V/cm  {v['depth_mm']:5.2f} [{min(ds):.2f} ; {max(ds):.2f}] mm   {v['diam_mm']:5.2f} [{min(ws):.2f} ; {max(ws):.2f}] mm   "
                         f"{v['vol_mm3']:5.0f} [{min(vs):.0f} ; {max(vs):.0f}] mm3   [{v['vol_lo_mm3']:.0f} ; {v['vol_hi_mm3']:.0f}] mm3")
        lines.append("")
    mk = results["miklavcic"]
    lines.append(f"Miklavcic 2024 : tip 5 mm, 1500 V (I modele {mk['I']:.2f} A), mesure 4-5 mm de profondeur a 8 trains ; seuils ajustes 8 trains 417 (24 h) / 484 (7 j) / 457 V/cm (6 sem)")
    for k, v in mk["thresholds"].items():
        lines.append(f"  {k:>4} V/cm  prof. {v['depth_mm']:5.2f} mm  diam. {v['diam_mm']:5.2f} mm  volume {v['vol_mm3']:5.0f} mm3  garanti [{v['vol_lo_mm3']:.0f} ; {v['vol_hi_mm3']:.0f}]")
    lines.append(f"\ntemps total {time.time()-t0:.0f} s")
    open(os.path.join(HERE, "validation_porcine_table.txt"), "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    nn = int(sys.argv[1]) if len(sys.argv) > 1 else 1500000
    nb = int(sys.argv[2]) if len(sys.argv) > 2 else 400000
    main(nn, nb)
