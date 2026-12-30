"""Figures of the manuscript (English labels). Reads the result files produced by the working folder
(article_runs.py, validation_porcine.py) and writes PNG files (300 dpi) in ./figures.

    python3 make_figures.py            # all figures
    python3 make_figures.py 4          # figure 4 only
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.colors import LogNorm
from matplotlib.patches import Polygon, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = HERE
OUT = os.path.join(HERE, "figures"); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 8.5, "axes.labelsize": 8.5, "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "axes.linewidth": 0.7, "lines.linewidth": 1.2, "font.family": "DejaVu Sans", "savefig.dpi": 300})
BLUE, ORANGE, GREEN, RED, PURPLE, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#555555"
W_CM = 16.0
def fsize(h_cm): return (W_CM/2.54, h_cm/2.54)
def J(name): return json.load(open(os.path.join(WORK, name)))
def lab(ax, s, x=-0.14, y=1.03): ax.text(x, y, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")

REF = J("article_ref_results.json")
EL_R, EL_TOP, EL_IN = REF["EL_R"]*1e3, REF["EL_TOP"]*1e3, REF["EL_IN"]*1e3
RW, Z_T, Z_B, Z_BODY = 40.0, 10.0, 10.0, 50.0


def capsule(top_flat=False, n=60):
    zc = -EL_IN + EL_R; zc2 = EL_TOP - EL_R
    pts = [(EL_R*np.cos(t), zc + EL_R*np.sin(t)) for t in np.linspace(-np.pi/2, 0, n)]
    if top_flat: pts += [(EL_R, EL_TOP), (0, EL_TOP)]
    else: pts += [(EL_R*np.cos(t), zc2 + EL_R*np.sin(t)) for t in np.linspace(0, np.pi/2, n)]
    return pts


def fig1():
    f = np.load(os.path.join(WORK, "article_ref_fields.npz")); P, T, E, in_t = f["P"]*1e3, f["T"], f["E"]/100, f["in_t"]
    fig, ax = plt.subplots(1, 2, figsize=fsize(8.6), gridspec_kw={"width_ratios": [1.0, 1.1]})
    a = ax[0]
    a.add_patch(Rectangle((0, 0), RW, Z_B, fc="#f4d6d6", ec="k", lw=0.6)); a.add_patch(Rectangle((0, -Z_T), RW, Z_T, fc="#f6e7c1", ec="k", lw=0.6))
    a.add_patch(Rectangle((0, -Z_T-Z_BODY), RW, Z_BODY, fc="#e3e9f2", ec="k", lw=0.6))
    a.add_patch(Polygon(capsule(), closed=True, fc="0.35", ec="k", lw=0.5))
    kw = dict(ha="left", va="center", fontsize=7.5)
    a.text(RW+3, 5.0, "blood\n$\\sigma_b$ = 0.7 S/m", **kw); a.text(RW+3, -5.0, "myocardium\n$\\sigma(|\\nabla u|)$", **kw)
    a.text(RW+3, -30, "return tissue\n$\\sigma_r$ = 0.2 S/m", **kw); a.text(RW+3, -48, "insulated wall\n$r$ = 40 mm", **kw)
    a.annotate("electrode, $u = V_0$", xy=(EL_R, 2.0), xytext=(8, 15.5), arrowprops=dict(arrowstyle="-", lw=0.6), ha="left", va="center", annotation_clip=False, fontsize=7.5)
    a.text(20, -Z_T-Z_BODY-2.5, "ground, $u = 0$", ha="center", va="top", fontsize=7.5)
    a.text(-2.0, -35, "symmetry axis", rotation=90, va="center", ha="right", fontsize=7.5)
    a.plot([0, RW], [-Z_T-Z_BODY]*2, color=BLUE, lw=2.2); a.plot([0, 0], [-Z_T-Z_BODY, -EL_IN], "k-.", lw=0.7); a.plot([0, 0], [EL_TOP, Z_B], "k-.", lw=0.7)
    a.set_xlim(-8, RW+42); a.set_ylim(-Z_T-Z_BODY-8, Z_B+9); a.set_aspect("equal"); a.set_xlabel("$r$ (mm)"); a.set_ylabel("$z$ (mm)")
    a.set_xticks([0, 20, 40]); a.set_yticks([-60, -40, -20, -10, 0, 10])
    for s in ("top", "right"): a.spines[s].set_visible(False)
    lab(a, "(a)", x=-0.2)
    b = ax[1]
    cen = P[T].mean(1); win = (cen[:, 0] < 13) & (cen[:, 1] > -11.5) & (cen[:, 1] < 6)
    tri = mtri.Triangulation(P[:, 0], P[:, 1], T[win]); Ew = E[win]
    pc = b.tripcolor(tri, facecolors=np.clip(Ew, 30, 8000), norm=LogNorm(30, 8000), cmap="magma", rasterized=True)
    En = np.zeros(len(P)); cnt = np.zeros(len(P)); wm = win & in_t; Tm = T[wm]
    np.add.at(En, Tm.ravel(), np.repeat(E[wm], 3)); np.add.at(cnt, Tm.ravel(), 1); En /= np.maximum(cnt, 1)
    trim = mtri.Triangulation(P[:, 0], P[:, 1], Tm)
    cols = ["#56B4E9", "white", "#F0E442"]
    b.tricontour(trim, En, levels=[416, 535, 700], colors=cols, linewidths=1.1)
    from matplotlib.lines import Line2D
    lg = b.legend([Line2D([], [], color=c, lw=1.1) for c in cols], ["416 V/cm", "535 V/cm", "700 V/cm"], loc="lower right", fontsize=6.8,
                  facecolor="0.15", edgecolor="none", framealpha=0.55, labelcolor="w", borderaxespad=0.3, bbox_to_anchor=(1.0, 0.09))
    b.axhline(0, color="w", lw=0.6, ls="--"); b.axhline(-Z_T, color="w", lw=0.6, ls="--")
    b.add_patch(Polygon(capsule(), closed=True, fc="0.6", ec="k", lw=0.5))
    b.text(12.6, 0.3, "blood", color="w", ha="right", va="bottom", fontsize=7.5); b.text(12.6, -0.4, "myocardium", color="w", ha="right", va="top", fontsize=7.5)
    b.set_xlim(0, 13); b.set_ylim(-11.5, 6); b.set_aspect("equal"); b.set_xlabel("$r$ (mm)"); b.set_ylabel("$z$ (mm)")
    cb = fig.colorbar(pc, ax=b, fraction=0.046, pad=0.03); cb.set_label("$|\\nabla u_h|$ (V/cm)")
    lab(b, "(b)", x=-0.17)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_model.png")); plt.close(fig)


def fig2():
    Ec, w = 550.0, 500.0
    E = np.linspace(0, 2500, 600)
    def sig(s0, A): return s0*(1 + (A-1)*0.5*(1+np.tanh((E-Ec)/w)))
    fig, ax = plt.subplots(1, 2, figsize=fsize(7.2))
    a, b = ax
    for s0, A, c, ls, lb in [(0.35, 2.3, "k", "-", "nominal: $\\sigma_0$ = 0.35 S/m, $A$ = 2.3"), (0.2, 1.8, BLUE, "--", "$\\sigma_0$ = 0.2, $A$ = 1.8"),
                             (0.2, 2.8, BLUE, ":", "$\\sigma_0$ = 0.2, $A$ = 2.8"), (0.5, 1.8, RED, "--", "$\\sigma_0$ = 0.5, $A$ = 1.8"), (0.5, 2.8, RED, ":", "$\\sigma_0$ = 0.5, $A$ = 2.8")]:
        a.plot(E, sig(s0, A), color=c, ls=ls, label=lb); b.plot(E, sig(s0, A)*E*100/1e4, color=c, ls=ls)
    for th, c in [(416, "#56B4E9"), (535, "0.5"), (700, ORANGE)]:
        a.axvline(th, color=c, lw=0.7); b.axvline(th, color=c, lw=0.7)
    a.text(760, 0.07, "thresholds 416, 535, 700 V/cm", fontsize=6.8, color="0.3", ha="left")
    a.set_xlabel("$E$ (V/cm)"); a.set_ylabel("$\\sigma(E)$ (S/m)"); a.set_xlim(0, 2500); a.set_ylim(0, 1.5)
    b.set_xlabel("$E$ (V/cm)"); b.set_ylabel("$\\sigma(E)\\,E$ (A/cm$^2$)"); b.set_xlim(0, 2500); b.set_ylim(0, None)
    for x in ax: x.grid(True, alpha=0.25, lw=0.5)
    lab(a, "(a)"); lab(b, "(b)")
    fig.legend(*a.get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=7.2, handlelength=2.6)
    fig.tight_layout(rect=(0, 0.13, 1, 1)); fig.savefig(os.path.join(OUT, "fig2_law.png")); plt.close(fig)


def fig3():
    f = np.load(os.path.join(WORK, "article_ref_mesh30k.npz")); P, T, loc = f["P"]*1e3, f["T"], f["loc"]
    fig, ax = plt.subplots(1, 2, figsize=fsize(8.0))
    a, b = ax
    cen = P[T].mean(1)
    win = (cen[:, 0] < 9) & (cen[:, 1] > -8) & (cen[:, 1] < 5.5)
    a.triplot(P[:, 0], P[:, 1], T[win], color="0.25", lw=0.18, rasterized=True)
    a.add_patch(Polygon(capsule(), closed=True, fc="0.8", ec="k", lw=0.5)); a.axhline(0, color=RED, lw=0.6, ls="--")
    a.set_xlim(0, 8); a.set_ylim(-7, 5); a.set_aspect("equal"); a.set_xlabel("$r$ (mm)"); a.set_ylabel("$z$ (mm)")
    a.text(7.8, 4.6, f"{len(T):,} triangles".replace(",", " "), ha="right", va="top", fontsize=7.5, bbox=dict(fc="w", ec="none", pad=1.5))
    lab(a, "(a)")
    tri = mtri.Triangulation(P[:, 0], P[:, 1], T[win]); lw_ = np.maximum(loc[win], 1e-12)
    pc = b.tripcolor(tri, facecolors=lw_, norm=LogNorm(vmin=np.percentile(lw_, 2), vmax=lw_.max()), cmap="viridis", rasterized=True)
    b.add_patch(Polygon(capsule(), closed=True, fc="0.8", ec="k", lw=0.5)); b.axhline(0, color="w", lw=0.6, ls="--")
    b.set_xlim(0, 8); b.set_ylim(-7, 5); b.set_aspect("equal"); b.set_xlabel("$r$ (mm)"); b.set_ylabel("$z$ (mm)")
    cb = fig.colorbar(pc, ax=b, fraction=0.046, pad=0.03); cb.set_label("local indicator $\\eta_T$ (W per radian)")
    lab(b, "(b)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_mesh.png")); plt.close(fig)


def series(H, key="535"):
    nt = np.array([h["nt"] for h in H]); gap = np.array([h["gap"] for h in H]); U = np.array([h["U"] for h in H]); L = np.array([h["L"] for h in H])
    vlo = np.array([h["thresholds"][key]["vol_lo_mm3"] for h in H]); vhi = np.array([h["thresholds"][key]["vol_hi_mm3"] for h in H])
    vn = np.array([h["thresholds"][key]["vol_mm3"] for h in H])
    return nt, gap, U, L, vlo, vhi, vn


def fig4():
    ref, uni, hemi = REF["history"], J("article_uniform_results.json")["history"], J("article_hemi_results.json")["history"]
    fig, ax = plt.subplots(1, 3, figsize=fsize(8.2))
    a, b, c = ax
    nt, gap, U, L, vlo, vhi, vn = series(ref); ntu, gapu, Uu, Lu, vlou, vhiu, vnu = series(uni); nth, gaph = series(hemi)[:2]
    a.loglog(ntu, gapu, "s--", color=ORANGE, ms=3.5, label="uniform")
    a.loglog(nth, gaph, "^:", color=RED, ms=3.5, label="adaptive, flat-top")
    a.loglog(nt, gap, "o-", color=BLUE, ms=3.5, label="adaptive, capsule")
    a.loglog(nt, gap[2]*(nt/nt[2])**-1.0, "k-", lw=0.6); a.text(nt[8], gap[2]*(nt[8]/nt[2])**-1.0*3.0, "$N^{-1}$", fontsize=7.5)
    a.set_xlabel("number of triangles $N$"); a.set_ylabel("energy gap $U - L$ (W/rad)"); a.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.27), fontsize=6.8, handlelength=2.4)
    mid = 0.5*(U[-1]+L[-1])
    b.semilogx(nt, (U-mid)/mid*100, "v-", color=BLUE, ms=3.5, label="upper bound $U$"); b.semilogx(nt, (L-mid)/mid*100, "^-", color=GREEN, ms=3.5, label="lower bound $L$")
    b.set_ylim(-0.6, 0.6); b.axhline(0, color="k", lw=0.5)
    b.set_xlabel("number of triangles $N$"); b.set_ylabel("deviation from mid-value (%)"); b.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.27), fontsize=6.8, handlelength=2.4)
    c.fill_between(nt, vlo, vhi, color=BLUE, alpha=0.22, lw=0, label="guaranteed, adaptive")
    c.semilogx(nt, vhi, "-", color=BLUE, lw=0.9); c.semilogx(nt, vlo, "-", color=BLUE, lw=0.9)
    c.semilogx(ntu, vhiu, "s--", color=ORANGE, ms=3, lw=0.9, label="guaranteed, uniform"); c.semilogx(ntu, vlou, "s--", color=ORANGE, ms=3, lw=0.9)
    c.semilogx(nt, vn, "k.-", ms=3, lw=0.8, label="$V_h$ (computed)")
    c.set_ylim(0, 2000); c.set_xlabel("number of triangles $N$"); c.set_ylabel("volume at 535 V/cm (mm$^3$)"); c.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.27), fontsize=6.8, handlelength=2.4)
    for x in ax: x.grid(True, which="major", alpha=0.25, lw=0.5)
    lab(a, "(a)", x=-0.3); lab(b, "(b)", x=-0.3); lab(c, "(c)", x=-0.3)
    fig.tight_layout(w_pad=0.8); fig.savefig(os.path.join(OUT, "fig4_convergence.png")); plt.close(fig)


def fig5():
    R = J("validation_porcine_results.json"); cases = R["verma"]; I = np.array([c["I"] for c in cases])
    TH = ["416", "535", "700"]; COL = {"416": BLUE, "535": GREEN, "700": ORANGE}
    fig, ax = plt.subplots(1, 3, figsize=fsize(7.4))
    def panel(a, key, mk, sk, yl):
        a.errorbar(I, [c[mk] for c in cases], yerr=[c[sk] for c in cases], fmt="ks", capsize=3, ms=4.5, lw=1, label="measured", zorder=5)
        for j, k in enumerate(TH):
            dx = (j-1)*0.45; y = np.array([c["nominal"]["thresholds"][k][key] for c in cases])
            lo = np.array([min(b["thresholds"][k][key] for b in c["box"]) for c in cases]); hi = np.array([max(b["thresholds"][k][key] for b in c["box"]) for c in cases])
            lo = np.minimum(lo, y); hi = np.maximum(hi, y)
            a.errorbar(I+dx, y, yerr=[y-lo, hi-y], fmt="o", color=COL[k], ms=3.5, capsize=2, lw=0.9, label=f"model, {k} V/cm")
        a.set_xlabel("peak current (A)"); a.set_ylabel(yl); a.set_xticks(I); a.grid(True, alpha=0.25, lw=0.5); a.set_xlim(17.2, 26.8)
    panel(ax[0], "depth_mm", "d", "sd_d", "lesion depth (mm)"); ax[0].set_ylim(2, 11)
    panel(ax[1], "diam_mm", "w", "sd_w", "lesion width (mm)"); ax[1].set_ylim(0, 24)
    c = ax[2]
    c.plot(I, [cc["vol_ellipsoid"] for cc in cases], "ks", ms=4.5, label="measured (half-ellipsoid)", zorder=5)
    for j, k in enumerate(TH):
        dx = (j-1)*0.45; y = np.array([cc["nominal"]["thresholds"][k]["vol_mm3"] for cc in cases])
        lo = np.array([cc["nominal"]["thresholds"][k]["vol_lo_mm3"] for cc in cases]); hi = np.array([cc["nominal"]["thresholds"][k]["vol_hi_mm3"] for cc in cases])
        c.errorbar(I+dx, y, yerr=[y-lo, hi-y], fmt="o", color=COL[k], ms=3.5, capsize=2.5, lw=1.1, label=f"model, {k} V/cm (guaranteed interval)")
    c.set_yscale("log"); c.set_ylim(50, 6000); c.set_xlabel("peak current (A)"); c.set_ylabel("lesion volume (mm$^3$)"); c.set_xticks(I); c.set_xlim(17.2, 26.8)
    c.grid(True, which="both", alpha=0.25, lw=0.5)
    lab(ax[0], "(a)", x=-0.22); lab(ax[1], "(b)", x=-0.22); lab(c, "(c)", x=-0.25)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=7.2)
    fig.tight_layout(w_pad=0.8, rect=(0, 0.09, 1, 1)); fig.savefig(os.path.join(OUT, "fig5_validation.png")); plt.close(fig)


def fig6():
    R = J("validation_porcine_results.json"); c = [x for x in R["verma"] if x["I"] == 22.0][0]
    nom = c["nominal"]["thresholds"]; box = c["box"]; fin = REF["history"][-1]["thresholds"]["535"]
    fig, ax = plt.subplots(1, 2, figsize=fsize(5.4))
    rows = [("discretisation\n(guaranteed interval)", fin["vol_lo_mm3"], fin["vol_hi_mm3"], BLUE),
            ("conductivity law\n($\\sigma_0$, $A$ box)", min(b["thresholds"]["535"]["vol_mm3"] for b in box), max(b["thresholds"]["535"]["vol_mm3"] for b in box), GREEN),
            ("lethal threshold\n(416 to 700 V/cm)", nom["700"]["vol_mm3"], nom["416"]["vol_mm3"], ORANGE)]
    a = ax[0]
    for i, (lb, lo, hi, col) in enumerate(rows):
        a.barh(i, hi-lo, left=lo, color=col, height=0.5); a.text(hi*1.04, i, f"{lo:.0f} to {hi:.0f}", va="center", fontsize=7.5)
    a.axvline(nom["535"]["vol_mm3"], color="k", lw=0.8, ls="--"); a.set_yticks(range(3)); a.set_yticklabels([r[0] for r in rows]); a.invert_yaxis()
    a.set_xlabel("lesion volume (mm$^3$)"); a.set_xlim(0, 1.45*max(r[2] for r in rows)); lab(a, "(a)", x=-0.42)
    rowsd = [("conductivity law\n($\\sigma_0$, $A$ box)", min(b["thresholds"]["535"]["depth_mm"] for b in box), max(b["thresholds"]["535"]["depth_mm"] for b in box), GREEN),
             ("lethal threshold\n(416 to 700 V/cm)", nom["700"]["depth_mm"], nom["416"]["depth_mm"], ORANGE)]
    b = ax[1]
    for i, (lb, lo, hi, col) in enumerate(rowsd):
        b.barh(i, hi-lo, left=lo, color=col, height=0.5); b.text(hi+0.12, i, f"{lo:.1f} to {hi:.1f}", va="center", fontsize=7.5)
    b.axvline(nom["535"]["depth_mm"], color="k", lw=0.8, ls="--"); b.set_yticks(range(2)); b.set_yticklabels([r[0] for r in rowsd]); b.invert_yaxis(); b.set_ylim(1.6, -0.6)
    b.set_xlabel("lesion depth (mm)"); b.set_xlim(3.5, 11); lab(b, "(b)", x=-0.42)
    for x in ax:
        x.grid(True, axis="x", alpha=0.25, lw=0.5)
        for s in ("top", "right"): x.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig6_uncertainty.png")); plt.close(fig)


def fig7():
    C = json.load(open(os.path.join(HERE, "results", "oesophagus_results.json")))["cases"]
    C = [c for c in C if c["sig_fat"] == 0.043]
    cur = [19.0, 22.0, 25.0]; cols = {19.0: BLUE, 22.0: GREEN, 25.0: RED}
    fig, ax = plt.subplots(1, 2, figsize=fsize(7.0))
    a = ax[0]
    for I in cur:
        cs = sorted([c for c in C if c["I"] == I], key=lambda c: c["d_fat_mm"])
        a.semilogy([c["d_fat_mm"] for c in cs], [c["Emax_oes_Vcm"] for c in cs], "o-", color=cols[I], ms=3.5, label=f"{I:.0f} A")
    for th in (535, 1070, 1500):
        a.axhline(th, color=GREY, lw=0.7, ls="--"); a.text(4.55, th*1.03, f"{th} V/cm", va="bottom", ha="right", fontsize=7, color=GREY)
    a.set_xlabel("fat thickness (mm)"); a.set_ylabel("maximal field in the\noesophageal wall (V/cm)")
    a.set_xticks([0, 1, 2, 3, 4]); a.set_xlim(-0.2, 4.6); a.legend(frameon=False); lab(a, "(a)", x=-0.26)
    b = ax[1]
    sty = {"535": ("-", "s"), "1070": ("--", "o"), "1500": (":", "^")}
    for k, (ls, mk) in sty.items():
        for I in (19.0, 25.0):
            cs = sorted([c for c in C if c["I"] == I], key=lambda c: c["d_fat_mm"])
            b.semilogy([c["d_fat_mm"] for c in cs], [c["levels"][k]["vol_hi_mm3"] for c in cs], ls=ls, marker=mk, color=cols[I], ms=3.5,
                       label=f"{k} V/cm, {I:.0f} A")
    b.axhline(1.0, color=GREY, lw=0.7, ls="-."); b.text(4.85, 1.08, "1 mm$^3$", va="bottom", ha="right", fontsize=7, color=GREY)
    b.set_xlabel("fat thickness (mm)"); b.set_ylabel("guaranteed upper bound of the\nexposed volume (mm$^3$)")
    b.set_xticks([0, 1, 2, 3, 4]); b.set_xlim(-0.2, 4.9); b.set_ylim(0.03, 3e4); b.legend(frameon=False, fontsize=6.5, ncol=2, loc="upper right"); lab(b, "(b)", x=-0.24)
    for x in ax:
        x.grid(True, which="major", alpha=0.25, lw=0.5)
        for sp in ("top", "right"): x.spines[sp].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig7_oesophagus.png")); plt.close(fig)


if __name__ == "__main__":
    which = sys.argv[1:] or ["1", "2", "3", "4", "5", "6", "7"]
    for k in which:
        {"1": fig1, "2": fig2, "3": fig3, "4": fig4, "5": fig5, "6": fig6, "7": fig7}[k](); print("figure", k, "ok")
