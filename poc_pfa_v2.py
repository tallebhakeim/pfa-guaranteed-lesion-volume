"""PoC v2 : PFA axisymetrique, sigma(E), encadrement GARANTI de l'energie et du volume de lesion,
raffinement adaptatif pilote par les termes locaux de Fenchel-Young.

Differences avec poc_pfa_2d.py (v1) :
- assemblage vectorise (P1 et dual), pas de boucle Python par element ;
- DUAL PAR FONCTION DE COURANT : q = r j = curl(psi), psi = Psi H + r^2 phi, phi P1 continue.
    * psi continue => q a divergence nulle et composante normale continue (conforme H(div)) ;
    * psi = r^2 phi => j = q/r = (r phi_z, -2 phi - r phi_r) AFFINE et BORNE sur l'axe
      (le flux RT0 de la v1 donne |q|^2/r non integrable sur les elements de l'axe : la borne v1
      n'etait pas rigoureuse, la quadrature cachait la divergence) ;
    * H = clip(z/EL_UP, 0, 1) porte le courant net Psi (par radian) : H = 0 sur l'axe bas, 1 sur
      l'axe haut, le bord superieur et la paroi (phi = Psi (1-H)/RW^2 sur la paroi) ; H ne varie
      que dans la bande 0 < z < EL_UP, r > EL_R, entierement dans le SANG (sigma lineaire) ou
      l'integrale de 1/r est analytique ;
- integration RIGOUREUSE de int W*(|j|) r : exacte (polynome + log) dans les regions lineaires,
  majoration par convexite (interpolation barycentrique sur sous-triangles) dans le myocarde ;
- tables W, W* : interpolation lineaire de fonctions convexes = majoration (sens sur pour U et L) ;
- boucle adaptative : indicateurs locaux = termes de Fenchel-Young (>= 0, somme = U - L),
  marquage de Dorfler, carte de tailles envoyee a gmsh (champ PostView).

Sorties : poc_pfa_v2_results.json, poc_pfa_v2_fields.npz.
"""
import os, sys, json, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
# Geometry (m), electrical parameters and default voltage of the model
RW, Z_T, Z_B, Z_BODY = 0.040, 0.010, 0.010, 0.050   # domain radius, myocardium, blood, return tissue
EL_R, EL_IN, EL_UP = 0.00175, 0.0005, 0.0015        # default electrode (overridden by validation_porcine.set_geometry)
V0 = 1500.0                                         # V
SIG_BLOOD, SIG_BODY = 0.7, 0.2                      # S/m (linear media)
EC, WID = 550e2, 500e2                              # V/m : centre and width of the sigmoid sigma(E)

SIG_BLOOD = float(SIG_BLOOD); SIG_BODY = float(SIG_BODY)

# Forme de l'electrode (PFA_TIP) : "flat" = cylindre a fond plat de la v1 (coins singuliers, sommet a z = EL_UP) ;
# "hemi" = bout hemispherique (apex a z = -EL_IN, centre z = -EL_IN + EL_R), cylindre jusqu'a EL_TOP, sommet plat ;
# "capsule" = bout et sommet hemispheriques (aucun coin). H garde sa transition dans 0 < z < EL_UP (dans le sang,
# a l'exterieur de l'electrode pour les trois formes).
TIP = os.environ.get("PFA_TIP", "flat")
EL_ZC = -EL_IN + EL_R                                   # centre de l'hemisphere du bout
EL_TOP = EL_UP if TIP == "flat" else 3.5e-3             # sommet de l'electrode (longueur 4 mm pour hemi/capsule)
EL_ZC2 = EL_TOP - EL_R                                  # centre de l'hemisphere du sommet (capsule)
assert TIP in ("flat", "hemi", "capsule") and EL_ZC < EL_UP <= EL_TOP and (TIP != "capsule" or EL_UP < EL_ZC2)


# ----------------------------------------------------------------------------- loi sigma(E)
class Law:
    """sigma(E) = s0 [1 + (A-1) 0.5 (1 + tanh((E-Ec)/w))].  Tables de W (convexe) et W* (convexe), SURES :
    - W aux noeuds : trapezes sur J = sigma(E) E, PLUS une borne rigoureuse de l'erreur de quadrature,
      err_k = somme_i dE^3/12 max |d2J/dE2| sur chaque pas (d2J/dE2 et un majorant de d3J/dE3 sont analytiques) ;
      donc W_table >= W aux noeuds ;
    - W* aux noeuds : J E - W_trapezes + err_k >= W* ;
    - entre les noeuds : interpolation lineaire d'une fonction convexe = corde = majoration.
    Les deux tables majorent donc W et W* partout sur [0, Emax] : sens sur pour U (borne haute) et pour L (borne basse).
    Pas dE = 5 V/m : la marge ajoutee sur l'energie est de l'ordre de 1e-5 W par radian (table_error_bound.py)."""
    def __init__(self, s0, A, Ec=EC, w=WID, Emax=2e7, n=4000001):
        self.s0, self.A = float(s0), float(A)
        self.E = np.linspace(0, Emax, n); dE = self.E[1]-self.E[0]
        x = (self.E-Ec)/w; th = np.tanh(x); sech2 = 1.0 - th**2
        a = s0*(A-1)
        self.sig = s0 + a*0.5*(1+th)
        self.J = self.sig*self.E
        self.monotone = bool(np.all(np.diff(self.J) > 0))
        s1 = a/(2*w)*sech2; s2 = -a/w**2*sech2*th
        J2 = np.abs(2*s1 + self.E*s2)                                   # |d2J/dE2| aux noeuds
        B3 = 3*a/w**2*sech2 + 2*self.E*a/w**3*sech2                     # majorant de |d3J/dE3| aux noeuds
        m = (np.maximum(J2[:-1], J2[1:]) + dE*np.maximum(B3[:-1], B3[1:]))*1.001   # majorant de |d2J/dE2| sur chaque pas
        self.err = np.concatenate([[0.0], np.cumsum(dE**3/12*m)])       # borne de l'erreur des trapezes
        Wtrap = np.concatenate([[0.0], np.cumsum(0.5*(self.J[1:]+self.J[:-1])*dE)])
        self.W = Wtrap + self.err
        self.Wstar = self.J*self.E - Wtrap + self.err
        self.Emax, self.Jmax = float(self.E[-1]), float(self.J[-1])
    def sigma(self, E): return np.interp(E, self.E, self.sig)
    def w(self, E):
        assert np.max(E) <= self.Emax, "champ hors table"
        return np.interp(E, self.E, self.W)
    def wstar(self, Q):
        assert np.max(Q) <= self.Jmax, "densite de courant hors table"
        return np.interp(Q, self.J, self.Wstar)
    def E_of_J(self, Q): return np.interp(Q, self.J, self.E)
    def sigma_of_J(self, Q):
        E = self.E_of_J(Q); return np.where(E > 0, Q/np.maximum(E, 1e-300), self.s0)


# ----------------------------------------------------------------------------- maillage
def build_mesh(h_min=0.3e-3, h_max=5e-3, size_view=None):
    """Geometrie v1 + ligne z = EL_UP (r > EL_R) pour que H soit exactement P1.
    size_view = (P_old, T_old, sizes_per_element) : carte de tailles (champ PostView)."""
    import gmsh
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("pfa_axi_v2")
    occ = gmsh.model.occ
    bod = occ.addRectangle(0, -Z_T-Z_BODY, 0, RW, Z_BODY)
    tis = occ.addRectangle(0, -Z_T, 0, RW, Z_T)
    blo = occ.addRectangle(0, 0, 0, RW, Z_B)
    if TIP == "flat":
        ele = occ.addRectangle(0, -EL_IN, 0, EL_R, EL_IN+EL_UP)
    else:
        pa = occ.addPoint(0, -EL_IN, 0); pc = occ.addPoint(0, EL_ZC, 0); pb = occ.addPoint(EL_R, EL_ZC, 0)
        cur = [occ.addCircleArc(pa, pc, pb)]
        if TIP == "hemi":
            pC = occ.addPoint(EL_R, EL_TOP, 0); pD = occ.addPoint(0, EL_TOP, 0)
            cur += [occ.addLine(pb, pC), occ.addLine(pC, pD), occ.addLine(pD, pa)]
        else:
            pb2 = occ.addPoint(EL_R, EL_ZC2, 0); pc2 = occ.addPoint(0, EL_ZC2, 0); pD = occ.addPoint(0, EL_TOP, 0)
            cur += [occ.addLine(pb, pb2), occ.addCircleArc(pb2, pc2, pD), occ.addLine(pD, pa)]
        ele = occ.addPlaneSurface([occ.addCurveLoop(cur)])
    p1 = occ.addPoint(EL_R, EL_UP, 0); p2 = occ.addPoint(RW, EL_UP, 0)
    ln = occ.addLine(p1, p2)
    occ.fragment([(2, bod), (2, tis), (2, blo)], [(2, ele), (1, ln)])
    occ.synchronize()
    TOL = 1e-6
    def in_el(bb):
        return bb[0] > -TOL and bb[3] < EL_R+TOL and bb[1] > -EL_IN-TOL and bb[4] < EL_TOP+TOL
    rm = [(d, t) for d, t in gmsh.model.getEntities(2) if in_el(gmsh.model.getBoundingBox(d, t))]
    assert len(rm) == 2, rm                       # electrode coupee en deux par l'interface z = 0
    occ.remove(rm, recursive=False); occ.synchronize()
    f = gmsh.model.mesh.field
    if size_view is None:
        d = f.add("Distance")
        curves = [t for (_, t) in gmsh.model.getEntities(1) if in_el(gmsh.model.getBoundingBox(1, t))]
        assert len(curves) >= 4, curves
        f.setNumbers(d, "CurvesList", curves); f.setNumber(d, "Sampling", 200)
        th = f.add("Threshold")
        f.setNumber(th, "InField", d); f.setNumber(th, "SizeMin", h_min); f.setNumber(th, "SizeMax", h_max)
        f.setNumber(th, "DistMin", 0.001); f.setNumber(th, "DistMax", 0.020)
        f.setAsBackgroundMesh(th)
    else:
        Po, To, sz = size_view
        tag = gmsh.view.add("sizes")
        X = Po[To]                                    # (nt,3,2)
        data = np.column_stack([X[:, :, 0], X[:, :, 1], np.zeros_like(X[:, :, 0]),
                                np.repeat(sz[:, None], 3, 1)]).ravel()
        gmsh.view.addListData(tag, "ST", len(To), data.tolist())
        pv = f.add("PostView"); f.setNumber(pv, "ViewTag", tag)
        f.setAsBackgroundMesh(pv)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.option.setNumber("Mesh.Algorithm", 6)
    gmsh.model.mesh.generate(2)
    tags, coords, _ = gmsh.model.mesh.getNodes()
    P = coords.reshape(-1, 3)[:, :2]
    idx = {int(t): i for i, t in enumerate(tags)}
    _, _, conn = gmsh.model.mesh.getElements(2)
    conn = np.concatenate(conn).reshape(-1, 3).astype(np.int64)
    lut = np.zeros(int(tags.max())+1, int); lut[tags.astype(int)] = np.arange(len(tags))
    T = lut[conn]
    gmsh.finalize()
    used = np.unique(T); remap = -np.ones(len(P), int); remap[used] = np.arange(len(used))
    P = P[used]; T = remap[T]
    a = P[T[:, 0]]; b = P[T[:, 1]]; c = P[T[:, 2]]
    sd = (b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1]) - (c[:, 0]-a[:, 0])*(b[:, 1]-a[:, 1])
    T[sd < 0] = T[sd < 0][:, [0, 2, 1]]
    # snap des noeuds proches des lignes geometriques (robustesse des tests)
    for col, val in ((0, 0.0), (0, RW), (0, EL_R), (1, 0.0), (1, -Z_T), (1, EL_UP), (1, -EL_IN),
                     (1, Z_B), (1, -Z_T-Z_BODY)):
        m = np.abs(P[:, col]-val) < 1e-9; P[m, col] = val
    return P, T


class Mesh:
    """Structures vectorisees : gradients P1, aires, centroides, regions, bords."""
    def __init__(self, P, T):
        self.P, self.T = P, T
        self.np, self.nt = len(P), len(T)
        X = P[T]                                           # (nt,3,2)
        a, b, c = X[:, 0], X[:, 1], X[:, 2]
        self.area = 0.5*((b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1]) - (c[:, 0]-a[:, 0])*(b[:, 1]-a[:, 1]))
        assert np.all(self.area > 0)
        self.X = X; self.cen = X.mean(1)
        # grad lambda_i = perp(edge opposite)/(2A) : (y_j - y_k, x_k - x_j)/(2A)
        j = X[:, [1, 2, 0]]; k = X[:, [2, 0, 1]]
        self.G = np.stack([j[:, :, 1]-k[:, :, 1], k[:, :, 0]-j[:, :, 0]], -1)/(2*self.area[:, None, None])  # (nt,3,2)
        zc, rc = self.cen[:, 1], self.cen[:, 0]
        self.in_t = (zc < 0) & (zc > -Z_T)
        self.in_blood = zc >= 0
        self.sig_lin = np.where(self.in_blood, SIG_BLOOD, SIG_BODY)
        self.rw = rc
        self.band = self.in_blood & (zc < EL_UP)            # H varie ici (sang, r > EL_R)
        assert np.all(X[self.band][:, :, 0].min(1) > 1e-6)     # la bande ne touche pas l'axe (il est dans l'electrode)
        self.h = np.sqrt(4*self.area/np.sqrt(3))
        # noeuds
        tol = 1e-9
        inbox = (P[:, 0] <= EL_R+tol) & (P[:, 1] >= -EL_IN-tol) & (P[:, 1] <= EL_TOP+tol)
        if TIP == "flat":
            on_el = inbox & ((np.abs(P[:, 0]-EL_R) < tol) | (np.abs(P[:, 1]+EL_IN) < tol)
                             | (np.abs(P[:, 1]-EL_UP) < tol) | (P[:, 0] < tol))
        else:
            tol_arc = 1e-8
            on_sph1 = (P[:, 1] <= EL_ZC+tol) & (np.abs(np.hypot(P[:, 0], P[:, 1]-EL_ZC)-EL_R) < tol_arc)
            on_cyl = (np.abs(P[:, 0]-EL_R) < tol) & (P[:, 1] >= EL_ZC-tol) & (P[:, 1] <= (EL_TOP if TIP == "hemi" else EL_ZC2)+tol)
            if TIP == "hemi":
                on_top_el = np.abs(P[:, 1]-EL_TOP) < tol
            else:
                on_top_el = (P[:, 1] >= EL_ZC2-tol) & (np.abs(np.hypot(P[:, 0], P[:, 1]-EL_ZC2)-EL_R) < tol_arc)
            on_el = inbox & (on_sph1 | on_cyl | on_top_el | (P[:, 0] < tol))
        self.on_el = on_el
        self.on_gnd = np.abs(P[:, 1]+Z_T+Z_BODY) < tol
        self.on_wall = np.abs(P[:, 0]-RW) < tol
        self.on_top = np.abs(P[:, 1]-Z_B) < tol
        self.H = np.clip(P[:, 1]/EL_UP, 0.0, 1.0)          # nodale, exacte P1 grace a la ligne z=EL_UP
        # verification : H lineaire dans chaque element (pas d'element a cheval sur z=0 ou z=EL_UP hors electrode)
        Hz = np.einsum('ti,ti->t', self.H[T], self.G[:, :, 1])
        assert np.all((np.abs(Hz) < 1e-9) | (np.abs(Hz-1/EL_UP) < 1e-6*(1/EL_UP))), "H non P1-exacte"
        self.Hz = Hz

    # --- quadrature de Dunavant 7 points (degre 5)
    _a1, _b1, _a2, _b2 = 0.0597158717, 0.4701420641, 0.7974269853, 0.1012865073
    BARY = np.array([[1/3, 1/3, 1/3], [_a1, _b1, _b1], [_b1, _a1, _b1], [_b1, _b1, _a1],
                     [_a2, _b2, _b2], [_b2, _a2, _b2], [_b2, _b2, _a2]])
    WQ = np.array([0.225] + [0.1323941527]*3 + [0.1259391805]*3)

    def int_inv_r(self):
        """int_T dA / r, analytique (Green : int d_r(ln r) dA = sum_aretes (z2-z1) <ln r>_arete)."""
        X = self.X; out = np.zeros(self.nt)
        for i in range(3):
            r1, z1 = X[:, i, 0], X[:, i, 1]; r2, z2 = X[:, (i+1) % 3, 0], X[:, (i+1) % 3, 1]
            same = np.abs(r2-r1) < 1e-12*np.maximum(r1, r2)
            r1s = np.maximum(r1, 1e-300); r2s = np.maximum(r2, 1e-300)
            mean_ln = np.where(same, np.log(r1s),
                               (r2s*np.log(r2s)-r2s-r1s*np.log(r1s)+r1s)/np.where(same, 1.0, r2-r1))
            out += (z2-z1)*mean_ln
        return out


# ----------------------------------------------------------------------------- primal P1
def assemble_P1(m, coef):
    """K = sum_T coef_T A_T G G^T (coef = sigma r_c pour le primal axisymetrique)."""
    Ke = np.einsum('t,tik,tjk->tij', coef*m.area, m.G, m.G)
    rows = np.repeat(m.T, 3, 1).ravel(); cols = np.tile(m.T, (1, 3)).ravel()
    return sp.coo_matrix((Ke.ravel(), (rows, cols)), shape=(m.np, m.np)).tocsr()


# ----------------------------------------------------------------------------- solveur lineaire
# SOLVER = "direct" (spsolve, reference) ou "amg" (CG preconditionne par agregation lissee, pyamg).
# Les bornes U et L sont rigoureuses pour TOUT v_h admissible et TOUT (phi, Psi) admissible : la precision du
# solveur iteratif ne joue que sur la finesse de l'encadrement, jamais sur sa validite.
SOLVER = os.environ.get("PFA_SOLVER", "amg")
AMG_TOL = 1e-12           # residu relatif ||r||/||b||
AMG_DIRECT_BELOW = 20000  # en dessous de cette taille, spsolve est plus rapide
_SOLVE_STATS = dict(n_amg=0, it_amg=0, t_setup=0.0, t_solve=0.0)


def linsolve(A, b, x0=None):
    """Resout A x = b (A SPD). Retourne x. Statistiques cumulees dans _SOLVE_STATS."""
    n = A.shape[0]
    if SOLVER == "direct" or n < AMG_DIRECT_BELOW:
        return spla.spsolve(A.tocsc(), b)
    import pyamg
    t0 = time.time()
    A = A.tocsr(); A.sum_duplicates()
    ml = pyamg.smoothed_aggregation_solver(A, max_coarse=500, strength=("symmetric", {"theta": 0.0}))
    t1 = time.time()
    res = []
    x = ml.solve(b, x0=x0, tol=AMG_TOL, maxiter=400, accel="cg", residuals=res)
    t2 = time.time()
    rel = res[-1]/max(np.linalg.norm(b), 1e-300)            # critere d'arret de pyamg : ||r|| < tol ||b||
    if rel > 10*AMG_TOL:
        print(f"   [amg] convergence incomplete : {len(res)-1} it, residu relatif {rel:.1e}", flush=True)
    _SOLVE_STATS["n_amg"] += 1; _SOLVE_STATS["it_amg"] += len(res)-1
    _SOLVE_STATS["t_setup"] += t1-t0; _SOLVE_STATS["t_solve"] += t2-t1
    return x


def solve_dirichlet(K, fixed, vals, n, x0=None):
    free = np.setdiff1d(np.arange(n), fixed)
    v = np.zeros(n); v[fixed] = vals
    rhs = -K[free][:, fixed] @ vals
    v[free] = linsolve(K[free][:, free], rhs, None if x0 is None else x0[free])
    return v


def primal(m, law, tol=1e-7, itmax=100, relax=0.6, sig0=None):
    fixed = np.where(m.on_el | m.on_gnd)[0]
    vals = np.where(m.on_el[fixed], V0, 0.0)
    sig = np.where(m.in_t, law.s0, m.sig_lin) if sig0 is None else sig0.copy()
    v = None
    for it in range(itmax):
        K = assemble_P1(m, sig*m.rw)
        v = solve_dirichlet(K, fixed, vals, m.np, x0=v)
        g = np.einsum('ti,tik->tk', v[m.T], m.G); E = np.hypot(g[:, 0], g[:, 1])
        new = np.where(m.in_t, law.sigma(E), m.sig_lin)
        dr = np.max(np.abs(new-sig)/sig)
        sig = relax*new + (1-relax)*sig
        if dr < tol:
            break
    K = assemble_P1(m, sig*m.rw); v = solve_dirichlet(K, fixed, vals, m.np, x0=v)
    g = np.einsum('ti,tik->tk', v[m.T], m.G); E = np.hypot(g[:, 0], g[:, 1])
    Wt = m.area*m.rw*np.where(m.in_t, law.w(E), 0.5*m.sig_lin*E**2)      # energie par element (exacte)
    U = float(Wt.sum())
    I = 2*np.pi*float((K @ v)[m.on_el].sum())
    return dict(v=v, g=g, E=E, sig=sig, Wt=Wt, U=U, I=I, iters=it+1)


# ----------------------------------------------------------------------------- dual (fonction de courant)
def dual_ops(m):
    """Operateurs j_i(x_q) aux points de quadrature : j = (r phi_z, -2 phi - r phi_r).
    Retourne JQ (nq, nt, 3, 2) : contribution du noeud local i a j au point q, et r_q (nq, nt)."""
    nq = len(m.BARY)
    rq = np.einsum('qi,ti->qt', m.BARY, m.X[:, :, 0])                     # (nq, nt)
    lam = np.broadcast_to(m.BARY[:, None, :], (nq, m.nt, 3))
    jr = rq[:, :, None]*m.G[None, :, :, 1]                                 # r * d_z lambda_i
    jz = -2*lam - rq[:, :, None]*m.G[None, :, :, 0]                         # -2 lambda_i - r d_r lambda_i
    return np.stack([jr, jz], -1), rq


def dual(m, law, sig_init, tol=1e-7, itmax=60, relax=0.7, ksub=8):
    """Maximise  V0 Psi - int W*(|j|) r  sur psi = Psi H + r^2 phi (Picard sur la conductivite secante).
    Retourne L rigoureux, Psi, les integrales locales de W* (majorees) et le terme croise par element."""
    JQ, rq = dual_ops(m)
    nq = len(m.WQ)
    c0 = 1.0/EL_UP                                                          # H_z dans la bande
    inv_r = m.int_inv_r()
    # DOF : phi (np) + Psi ; contraintes : phi = 0 sur top ; phi = Psi (1-H)/RW^2 sur la paroi
    constrained = m.on_top | m.on_wall
    free = np.where(~constrained)[0]; nf = len(free)
    # prolongation (np+1) x (nf+1)
    rows = list(free) + list(np.where(m.on_wall)[0]) + [m.np]
    cols = list(range(nf)) + [nf]*int(m.on_wall.sum()) + [nf]
    vals = [1.0]*nf + list((1-m.H[m.on_wall])/RW**2) + [1.0]
    Pm = sp.coo_matrix((vals, (rows, cols)), shape=(m.np+1, nf+1)).tocsr()
    sig = sig_init.copy()
    rows_e = np.repeat(m.T, 3, 1).ravel(); cols_e = np.tile(m.T, (1, 3)).ravel()
    band = m.band
    xr = None
    for it in range(itmax):
        # M_phi,phi = sum_q w_q A r_q / sigma  j_i . j_k
        wgt = (m.WQ[:, None]*m.area[None, :]*rq/sig[None, :])              # (nq, nt)
        Me = np.zeros((m.nt, 3, 3))
        for q in range(nq):                                                  # accumulation par point (memoire)
            Me += np.einsum('t,tik,tjk->tij', wgt[q], JQ[q], JQ[q])
        M = sp.coo_matrix((Me.ravel(), (rows_e, cols_e)), shape=(m.np, m.np)).tocsr()
        # couplage Psi : int (1/sigma) (c0/r, 0).(r b_i, .) r = c0 b_i A r_c / sigma  (bande)
        cp = (c0*m.G[band][:, :, 1]*(m.area[band]*m.rw[band]/sig[band])[:, None])     # (nb, 3)
        cvec = np.zeros(m.np); np.add.at(cvec, m.T[band].ravel(), cp.ravel())
        Mpp = float(np.sum(c0**2*inv_r[band]/sig[band]))
        # systeme borde [[A, c], [c^T, Mpp]] [x ; Psi] = [0 ; V0] sur les DOF reduits (x = phi libres, Pm = prolongation).
        # Le DOF Psi est elimine par complement de Schur : A y = c, Psi = V0/(Mpp - c.y), x = -Psi y.
        # (La ligne dense de Psi detruit l'agregation AMG si on la garde dans la matrice.)
        Pphi = Pm[:m.np, :nf]; pw = Pm[:m.np, nf].toarray().ravel()         # phi = Pphi x + Psi pw
        A = (Pphi.T @ M @ Pphi).tocsr()
        c_red = Pphi.T @ (M @ pw + cvec)
        mpp_red = Mpp + 2*float(cvec @ pw) + float(pw @ (M @ pw))
        xr = linsolve(A, c_red, xr)
        Psi = V0/(mpp_red - float(c_red @ xr))
        sol = np.concatenate([Pphi @ (-Psi*xr) + Psi*pw, [Psi]])
        phi, Psi = sol[:m.np], sol[m.np]
        # champ j aux points de quadrature, mise a jour de sigma (secante) dans le myocarde
        jq = np.einsum('qtik,ti->qtk', JQ, phi[m.T])                        # (nq, nt, 2)
        jq[:, band, 0] += Psi*c0/rq[:, band]
        Q = np.hypot(jq[..., 0], jq[..., 1])
        Qc = np.sqrt(np.einsum('q,qt->t', m.WQ, Q**2))                      # moyenne quadratique par element
        new = np.where(m.in_t, law.sigma_of_J(Qc), m.sig_lin)
        dr = np.max(np.abs(new-sig)/sig)
        sig = relax*new + (1-relax)*sig
        if dr < tol:
            break
    # ---- integrales rigoureuses de W*(|j|) r par element
    Ws = np.zeros(m.nt)
    # (a) regions lineaires hors bande : |j|^2 r/(2 sigma) cubique -> 7 points exact
    lin = ~m.in_t & ~band
    Ws[lin] = np.einsum('q,qt->t', m.WQ, Q[:, lin]**2*rq[:, lin])*m.area[lin]/(2*m.sig_lin[lin])
    # (b) bande (sang) : j = a(x) + (Psi c0/r) e_r ; r|j|^2 = r|a|^2 + 2 Psi c0 a_r + Psi^2 c0^2 / r
    aq = np.einsum('qtik,ti->qtk', JQ[:, band], phi[m.T[band]])
    poly = np.einsum('q,qt->t', m.WQ, rq[:, band]*(aq[..., 0]**2+aq[..., 1]**2) + 2*Psi*c0*aq[..., 0])*m.area[band]
    Ws[band] = (poly + Psi**2*c0**2*inv_r[band])/(2*SIG_BLOOD)
    # (c) myocarde : W*(|j(x)|) convexe en x (j affine) ; majoration barycentrique sur ksub^2 sous-triangles
    #     int_tau f r <= sum_i f(p_i) A_tau (2 r_i + r_j + r_k)/12
    idx = np.where(m.in_t)[0]
    Xt = m.X[idx]; Gt = m.G[idx]; pht = phi[m.T[idx]]
    acc = np.zeros(len(idx))
    sub_bary = _sub_triangles(ksub)                                          # (ns, 3, 3) coords barycentriques des sommets
    A_sub = m.area[idx]/ksub**2
    for s in range(len(sub_bary)):
        B = sub_bary[s]                                                      # (3 sommets, 3 bary)
        x = np.einsum('vi,tik->tvk', B, Xt)                                  # (nt_t, 3, 2)
        lam = B[None, :, :]                                                   # (1,3,3)
        jr = x[..., 0, None]*Gt[:, None, :, 1]                               # (nt,3v,3i)
        jz = -2*lam - x[..., 0, None]*Gt[:, None, :, 0]
        jv = np.stack([np.einsum('tvi,ti->tv', jr, pht), np.einsum('tvi,ti->tv', jz, pht)], -1)
        fv = law.wstar(np.hypot(jv[..., 0], jv[..., 1]))                      # (nt,3)
        rv = x[..., 0]
        acc += A_sub*np.einsum('tv,tv->t', fv, 2*rv + rv.sum(1, keepdims=True)-rv)/12
    Ws[idx] = acc
    # terme croise par element : int_T q . grad v_h, q = r j (quadratique) -> exact au 7 points
    # (calcule dans fenchel_young avec grad v_h) ; on retourne jq, rq
    return dict(phi=phi, Psi=Psi, Ws=Ws, jq=jq, rq=rq, sig=sig, iters=it+1)


def _sub_triangles(k):
    """Sous-triangulation uniforme k x k d'un triangle de reference : coordonnees barycentriques des sommets."""
    out = []
    for i in range(k):
        for j in range(k-i):
            p = np.array([[i, j, k-i-j], [i+1, j, k-i-j-1], [i, j+1, k-i-j-1]])/k
            out.append(p)
            if i+j+2 <= k:
                p2 = np.array([[i+1, j, k-i-j-1], [i+1, j+1, k-i-j-2], [i, j+1, k-i-j-1]])/k
                out.append(p2)
    return np.array(out)


def fenchel_young(m, pr, du, law):
    """Termes locaux  W(grad v) r A + int W* r - |int q . grad v|  (>= 0), somme = U - L."""
    cross_t = np.einsum('q,qtk,tk->t', m.WQ, du["jq"]*du["rq"][:, :, None], pr["g"])*m.area
    s = np.sign(cross_t.sum())
    loc = pr["Wt"] + du["Ws"] - s*cross_t
    L = abs(float(cross_t.sum())) - float(du["Ws"].sum())
    return loc, L, float(cross_t.sum())


def certified_volume(m, E, Eth, U, L, s0, nt_scan=600):
    eta2 = 2.0*max(U-L, 0.0)/s0
    mw = m.area*m.rw
    ts = np.geomspace(0.002*Eth, 1.5*Eth, nt_scan)
    lo = np.array([np.sum(mw[m.in_t & (E >= Eth+t)]) - eta2/t**2 for t in ts])
    hi = np.array([np.sum(mw[m.in_t & (E >= Eth-t)]) + eta2/t**2 for t in ts])
    ilo, ihi = int(np.argmax(lo)), int(np.argmin(hi))
    return dict(vol_lo_mm3=1e9*2*np.pi*max(lo[ilo], 0.0), vol_hi_mm3=1e9*2*np.pi*hi[ihi],
                t_lo_Vcm=ts[ilo]/100, t_hi_Vcm=ts[ihi]/100, eta2=eta2,
                vol_mm3=1e9*2*np.pi*float(np.sum(mw[m.in_t & (E >= Eth)])))


def lesion_depth_diam(m, E, Eth):
    les = m.in_t & (E >= Eth)
    return (float(-m.cen[les, 1].min())*1e3, float(2*m.cen[les, 0].max())*1e3) if les.any() else (0.0, 0.0)


def solve_all(m, law, ksub=8, sig0=None):
    pr = primal(m, law, sig0=sig0)
    du = dual(m, law, pr["sig"], ksub=ksub)
    loc, L, cross = fenchel_young(m, pr, du, law)
    return pr, du, loc, L, cross


# ----------------------------------------------------------------------------- adaptativite
def mark_and_sizes(m, loc, theta=0.7, shrink=0.5, floor=1e-6):
    order = np.argsort(loc)[::-1]
    cs = np.cumsum(loc[order]); nmark = int(np.searchsorted(cs, theta*cs[-1])) + 1
    marked = np.zeros(m.nt, bool); marked[order[:nmark]] = True
    sizes = np.where(marked, np.maximum(m.h*shrink, floor), m.h)
    return marked, sizes


def run(levels=8, nmax=400000, ksub=8, Eth=535e2, out_name="poc_pfa_v2"):
    t0 = time.time()
    law = Law(0.35, 2.3); print("loi nominale monotone :", law.monotone)
    print(f"solveur : {SOLVER} ; electrode : {TIP} (sommet z = {EL_TOP*1e3:.2f} mm)", flush=True)
    P, T = build_mesh(0.3e-3, 5e-3)
    hist = []; m = None; sig_prev = None; cen_prev = None
    for lev in range(levels):
        tl = time.time()
        m = Mesh(P, T)
        # demarrage a chaud : conductivite du niveau precedent transportee au centroide le plus proche
        sig0 = None
        if sig_prev is not None:
            from scipy.spatial import cKDTree
            _, nn = cKDTree(cen_prev).query(m.cen)
            sig0 = np.where(m.in_t, sig_prev[nn], m.sig_lin)
        st0 = dict(_SOLVE_STATS)
        pr, du, loc, L, cross = solve_all(m, law, ksub, sig0=sig0)
        U = pr["U"]; cv = certified_volume(m, pr["E"], Eth, U, L, law.s0)
        d, w = lesion_depth_diam(m, pr["E"], Eth)
        n_amg = _SOLVE_STATS["n_amg"]-st0["n_amg"]; it_amg = _SOLVE_STATS["it_amg"]-st0["it_amg"]
        rec = dict(level=lev, nt=m.nt, L=L, U=U, gap=U-L, gap_pct=100*(U-L)/(U+L), I_A=pr["I"],
                   I_dual_A=2*np.pi*du["Psi"], cross_vs_V0Psi=cross/(V0*du["Psi"]),
                   loc_min=float(loc.min()), depth_mm=d, diam_mm=w, Emax_Vcm=float(pr["E"].max())/100,
                   it_primal=pr["iters"], it_dual=du["iters"], time_s=time.time()-t0, level_s=time.time()-tl,
                   solver=SOLVER, n_amg=n_amg, it_amg_mean=(it_amg/n_amg if n_amg else 0.0),
                   t_amg_setup=_SOLVE_STATS["t_setup"]-st0["t_setup"], t_amg_solve=_SOLVE_STATS["t_solve"]-st0["t_solve"], **cv)
        hist.append(rec)
        print(f"[{lev}] nt={m.nt:8d} L={L:.5f} U={U:.5f} gap={U-L:.3e} ({rec['gap_pct']:.5f} %) "
              f"I={pr['I']:.3f}/{rec['I_dual_A']:.3f} A  cross/V0Psi={rec['cross_vs_V0Psi']:.6f} locmin={loc.min():.1e}  "
              f"vol {cv['vol_mm3']:.0f} in [{cv['vol_lo_mm3']:.0f};{cv['vol_hi_mm3']:.0f}] mm3 "
              f"eta2={cv['eta2']:.3g}  Emax={rec['Emax_Vcm']:.0f} V/cm  it={pr['iters']}/{du['iters']} "
              f"amg={n_amg}x{rec['it_amg_mean']:.0f}it ({rec['t_amg_setup']:.0f}+{rec['t_amg_solve']:.0f} s)  "
              f"niveau {rec['level_s']:.0f} s, total {rec['time_s']:.0f} s", flush=True)
        # point de reprise a chaque niveau
        np.savez(os.path.join(HERE, out_name+"_fields.npz"), P=m.P, T=m.T, v=pr["v"], E=pr["E"], in_t=m.in_t,
                 loc=loc, phi=du["phi"], Psi=du["Psi"], tip=TIP)
        with open(os.path.join(HERE, out_name+"_results.json"), "w") as f:
            json.dump(dict(history=hist, tip=TIP, EL_TOP=EL_TOP), f, indent=1)
        if m.nt > nmax or lev == levels-1:
            break
        marked, sizes = mark_and_sizes(m, loc)
        sig_prev, cen_prev = pr["sig"], m.cen
        tm = time.time()
        P, T = build_mesh(size_view=(m.P, m.T, sizes))
        print(f"    maillage suivant : {len(T)} triangles ({time.time()-tm:.0f} s)", flush=True)
    print(f"termine en {time.time()-t0:.0f} s")
    return hist


if __name__ == "__main__":
    lv = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    nmax = int(sys.argv[2]) if len(sys.argv) > 2 else 400000
    out = sys.argv[3] if len(sys.argv) > 3 else "poc_pfa_v2"
    run(levels=lv, nmax=nmax, out_name=out)
