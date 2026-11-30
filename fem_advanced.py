"""
fem_advanced.py - Erweiterte Analysefunktionen (ohne Grafik)
============================================================

* Sonderlager: Normalenlager, Zylinderlager, elastische Lagerung (Federn)
* Kontakt fuer Baugruppen: verbunden (tied), reibungsfrei, Coulomb-Reibung (Penalty)
* Schrauben: Balkenmodell mit starren Auflageflaechen und Vorspannung
* Nichtlineares Material: von-Mises-Plastizitaet mit (mehrfach-)linearer Verfestigung
* Allgemeiner Newton-Loeser mit Laststeigerung
* Topologieoptimierung: Ziele (Nachgiebigkeit / Masse bei Steifigkeit / Masse bei
  Verschiebungsgrenze), Symmetrie, Extrusion

Wird von fem_core.run_analysis aufgerufen, sobald das Setup solche Funktionen verwendet.
Annahmen: kleine Verformungen und Dehnungen (keine geometrische Nichtlinearitaet);
Randbedingungen/Kontakt/Kopplungen ueber Penalty-Terme.
"""
import math

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import fem_core as core
from fem_core import FemError, log

PEN_CONSTRAINT = 1e6        # Penalty fuer Lager/Kopplungen: k = PEN * E * h
ALPHA_TIED = 1e4            # Verbundkontakt: k = alpha * E/h * A
FRICTION_SECANT = False       # Gleiten: Sekantensteifigkeit statt Projektion (robuster)
FRICTION_COUPLING = True      # d(mu*fn)/du_n im Tangentenoperator (unsymmetrisch)
ALPHA_CONTACT = 1e2         # Kontakt (normal/tangential)


# ==========================================================================
# Hilfen
# ==========================================================================
class Rows:
    """Sammlung linearer Zeilen g_i = c_i . u  mit Steifigkeit k_i und Sollwert t_i.
    Energie 1/2 k (c.u - t)^2  ->  K += G' diag(k) G,  F += G' (k t)."""

    def __init__(self, ndof):
        self.ndof, self.n = ndof, 0
        self.r, self.c, self.v, self.k, self.g = [], [], [], [], []

    def add(self, dofs, coefs, k, g=0.0):
        dofs, coefs = np.atleast_2d(dofs), np.atleast_2d(coefs)
        n, m = dofs.shape
        if n == 0:
            return
        self.r.append(np.repeat(np.arange(n) + self.n, m))
        self.c.append(dofs.ravel())
        self.v.append(coefs.ravel())
        self.k.append(np.broadcast_to(np.asarray(k, float), (n,)).copy())
        self.g.append(np.broadcast_to(np.asarray(g, float), (n,)).copy())
        self.n += n

    def matrix(self):
        if self.n == 0:
            return sp.csr_matrix((0, self.ndof)), np.zeros(0), np.zeros(0)
        G = sp.coo_matrix((np.concatenate(self.v), (np.concatenate(self.r), np.concatenate(self.c))),
                          shape=(self.n, self.ndof)).tocsr()
        return G, np.concatenate(self.k), np.concatenate(self.g)

    def assemble(self):
        G, k, g = self.matrix()
        if self.n == 0:
            return sp.csr_matrix((self.ndof, self.ndof)), np.zeros(self.ndof)
        return (G.T @ sp.diags(k) @ G).tocsr(), G.T @ (k * g)


def h_ref(model):
    P = model.nodes[model.tri]
    return float(np.mean(np.linalg.norm(P[:, 1] - P[:, 0], axis=1)))


def lumped_area(model, ids):
    """Knotenflaechen (mm^2) fuer positive, gleichmaessig verteilte Gewichte."""
    ids = np.asarray(ids)
    inS = np.zeros(model.nn, bool)
    inS[ids] = True
    tm = inS[model.tri].all(1)
    w = np.zeros(model.nn)
    if tm.any():
        src = model.tri_all[tm]
        share = model.tri_area[tm] / src.shape[1]
        for k in range(src.shape[1]):
            np.add.at(w, src[:, k], share)
    out = w[ids]
    h2 = h_ref(model) ** 2
    out = np.where(out > 0, out, h2 / 3.0)      # Knoten ohne vollstaendiges Dreieck: Ersatzflaeche
    return out


def fit_circle_center(P, axis):
    """Mittelpunkt eines (Teil-)Kreises durch die Punkte P senkrecht zur Achse (Kleinste Quadrate)."""
    a = axis / np.linalg.norm(axis)
    e1 = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    m = P.mean(0)
    x, y = (P - m) @ e1, (P - m) @ e2
    if len(P) < 3:
        return m
    A = np.c_[2 * x, 2 * y, np.ones(len(x))]
    sol = np.linalg.lstsq(A, x * x + y * y, rcond=None)[0]
    return m + sol[0] * e1 + sol[1] * e2


def _unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    if n == 0:
        raise FemError("Richtungsvektor ist null.")
    return v / n


# ==========================================================================
# Sonderlager
# ==========================================================================
def selected_normals(model, ids):
    """Knotennormalen nur aus den Dreiecken, die vollstaendig in der Auswahl liegen
    (an Flaechenraendern wird nicht ueber Nachbarflaechen gemittelt). Knoten ohne
    vollstaendiges Dreieck fallen auf die Netznormale zurueck."""
    ids = np.asarray(ids)
    inS = np.zeros(model.nn, bool)
    inS[ids] = True
    tm = inS[model.tri].all(1)
    nrm = np.zeros((model.nn, 3))
    if tm.any():
        w = model.tri_normal[tm] * model.tri_area[tm][:, None]
        for k in range(3):
            np.add.at(nrm, model.tri[tm, k], w)
        if model.order == 2:
            e = inS[model.se_lo] & inS[model.se_hi]
            nrm[model.se_mid[e]] = nrm[model.se_lo[e]] + nrm[model.se_hi[e]]
    ln = np.linalg.norm(nrm, axis=1)
    out = np.where(ln[:, None] > 0, nrm / np.maximum(ln, 1e-300)[:, None], model.node_normal)
    return out[ids]


def add_support_rows(model, fem, rows, supports):
    """Normalen-, Zylinderlager und Federn als Zeilen. Rueckgabe: Liste von Infotexten."""
    E, h = fem.E, h_ref(model)
    kpen = PEN_CONSTRAINT * E * h
    info = []
    for s in supports:
        kind = s.get("kind", "fixed")
        if kind == "fixed":
            continue
        ids = core.resolve_ids(model, s)
        dofs3 = 3 * ids[:, None] + np.arange(3)
        if kind == "normal":
            n = selected_normals(model, ids)
            ok = np.linalg.norm(n, axis=1) > 0.5
            rows.add(dofs3[ok], n[ok], kpen, float(s.get("value", 0.0)))
            info.append(f"Normalenlager auf {int(ok.sum())} Knoten")
        elif kind == "cylindrical":
            a = _unit(s.get("axis", [0, 0, 1]))
            P = model.nodes[ids]
            c = fit_circle_center(P, a) if s.get("center") is None else np.asarray(s["center"], float)
            d = P - c
            r = d - np.outer(d @ a, a)
            rn = np.linalg.norm(r, axis=1)
            ok = rn > 1e-9 * model.diag
            rh = r[ok] / rn[ok, None]
            th = np.cross(a, rh)
            lock = dict(radial=True, tangential=False, axial=False)
            lock.update(s.get("lock") or {})
            D = dofs3[ok]
            if lock["radial"]:
                rows.add(D, rh, kpen, float(s.get("value", 0.0)))
            if lock["tangential"]:
                rows.add(D, th, kpen, 0.0)
            if lock["axial"]:
                rows.add(D, np.broadcast_to(a, rh.shape), kpen, 0.0)
            info.append(f"Zylinderlager auf {int(ok.sum())} Knoten (Achse {np.round(a, 3).tolist()}, "
                        f"Mittelpunkt {np.round(c, 2).tolist()})")
        elif kind == "spring":
            ktot = float(s["stiffness"])
            if ktot <= 0:
                raise FemError("Federsteifigkeit muss positiv sein.")
            w = lumped_area(model, ids)
            w = w / w.sum()
            dirn = str(s.get("direction", "z")).lower()
            if dirn == "normal":
                n = selected_normals(model, ids)
                ok = np.linalg.norm(n, axis=1) > 0.5
                rows.add(dofs3[ok], n[ok], ktot * w[ok], 0.0)
            else:
                ax = {"x": 0, "y": 1, "z": 2}[dirn]
                e = np.zeros((len(ids), 3))
                e[:, ax] = 1.0
                rows.add(dofs3, e, ktot * w, 0.0)
            info.append(f"Federlager {ktot:g} N/mm ({dirn}) auf {len(ids)} Knoten")
        else:
            raise FemError(f"Unbekannte Lagerart: {kind}")
    return info


# ==========================================================================
# Kontaktgeometrie (Knoten-zu-Flaeche)
# ==========================================================================
def closest_point_tri(P, A, B, C):
    """Naechster Punkt auf Dreieck ABC (vektorisiert). Rueckgabe: Q (n,3), Schwerpunktskoord. (n,3)."""
    ab, ac, ap = B - A, C - A, P - A
    dot = lambda a, b: np.einsum("ij,ij->i", a, b)
    d1, d2 = dot(ab, ap), dot(ac, ap)
    bp = P - B
    d3, d4 = dot(ab, bp), dot(ac, bp)
    cp = P - C
    d5, d6 = dot(ab, cp), dot(ac, cp)
    vc, vb, va = d1 * d4 - d3 * d2, d5 * d2 - d1 * d6, d3 * d6 - d5 * d4
    den = va + vb + vc
    den = np.where(np.abs(den) < 1e-300, 1e-300, den)
    v_in, w_in = vb / den, vc / den
    cA = (d1 <= 0) & (d2 <= 0)
    cB = (d3 >= 0) & (d4 <= d3)
    cAB = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    cC = (d6 >= 0) & (d5 <= d6)
    cAC = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    cBC = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    t_ab = d1 / np.where(np.abs(d1 - d3) < 1e-300, 1e-300, d1 - d3)
    t_ac = d2 / np.where(np.abs(d2 - d6) < 1e-300, 1e-300, d2 - d6)
    t_bc = (d4 - d3) / np.where(np.abs((d4 - d3) + (d5 - d6)) < 1e-300, 1e-300, (d4 - d3) + (d5 - d6))
    conds = [cA, cB, cAB, cC, cAC, cBC]
    v = np.select(conds, [0, 1, t_ab, 0, 0, 1 - t_bc], default=v_in)
    w = np.select(conds, [0, 0, 0, 1, t_ac, t_bc], default=w_in)
    u = 1 - v - w
    bary = np.stack([u, v, w], axis=1)
    Q = u[:, None] * A + v[:, None] * B + w[:, None] * C
    return Q, bary


def shape_weights(order, L):
    """Formfunktionen auf dem Dreieck: Tet4 -> 3 Knoten, Tet10 -> 6 Knoten (Ecken, dann Kantenmitten)."""
    if order == 1:
        return L
    return np.stack([L[:, 0] * (2 * L[:, 0] - 1), L[:, 1] * (2 * L[:, 1] - 1), L[:, 2] * (2 * L[:, 2] - 1),
                     4 * L[:, 0] * L[:, 1], 4 * L[:, 1] * L[:, 2], 4 * L[:, 2] * L[:, 0]], axis=1)


def surface_nodes_of_spec(model, spec):
    """Knoten einer Flaechenangabe: {"body": i} oder Auswahl (ids/points/select)."""
    if spec.get("body") is not None:
        b = int(spec["body"])
        if not (0 <= b < model.nbodies):
            raise FemError(f"Koerper {b} existiert nicht (vorhanden: {model.nbodies}).")
        return model.nodes_of_tris(model.tri_body == b)
    return core.resolve_ids(model, spec)


def master_tris_of_spec(model, spec):
    if spec.get("body") is not None:
        return np.flatnonzero(model.tri_body == int(spec["body"]))
    ids = core.resolve_ids(model, spec)
    inS = np.zeros(model.nn, bool)
    inS[ids] = True
    t = np.flatnonzero(inS[model.tri].all(1))
    if len(t) == 0:
        raise FemError("Die Master-Auswahl enthaelt keine vollstaendige Oberflaechenflaeche.")
    return t


class Pairs:
    """Knoten-zu-Flaeche-Paare: Slave-Knoten, Master-Dreieck, Projektion, Normale, Spalt."""

    def __init__(self, model, slave_ids, master_tris, tol, require_opposed=True):
        slave_ids = np.intersect1d(slave_ids, model.surf_nodes)
        self.model = model
        tris = np.asarray(master_tris)
        A, B, C = (model.nodes[model.tri[tris, k]] for k in range(3))
        cen = model.tri_centroid[tris]
        rad = np.maximum.reduce([np.linalg.norm(A - cen, axis=1), np.linalg.norm(B - cen, axis=1),
                                 np.linalg.norm(C - cen, axis=1)])
        k = min(10, len(tris))
        X = model.nodes[slave_ids]
        d0, cand = cKDTree(cen).query(X, k=k)
        cand = cand.reshape(len(X), -1)
        n_s = len(X)
        rr = np.repeat(np.arange(n_s), cand.shape[1])
        cc = cand.ravel()
        Q, bary = closest_point_tri(X[rr], A[cc], B[cc], C[cc])
        dist = np.linalg.norm(X[rr] - Q, axis=1)
        dist = dist.reshape(n_s, -1)
        if require_opposed:                    # nur Master-Dreiecke, die dem Slave-Knoten zugewandt sind
            dots = np.einsum("ij,ij->i", model.node_normal[slave_ids][rr], model.tri_normal[tris[cc]])
            dist = np.where(dots.reshape(n_s, -1) < -0.2, dist, np.inf)
        best = np.argmin(dist, axis=1)
        sel = np.arange(n_s) * cand.shape[1] + best
        Qb, Lb, db, tb = Q[sel], bary[sel], dist[np.arange(n_s), best], cc[sel]
        ok = db <= tol
        nT = model.tri_normal[tris[tb]]
        self.s = slave_ids[ok]
        self.tri = tris[tb[ok]]
        self.L = Lb[ok]
        self.n = nT[ok]
        self.g0 = np.einsum("ij,ij->i", X[ok] - Qb[ok], self.n)
        ref = np.where(np.abs(self.n[:, [0]]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
        t1 = np.cross(self.n, ref)
        self.t1 = t1 / np.linalg.norm(t1, axis=1)[:, None]
        self.t2 = np.cross(self.n, self.t1)
        self.mnodes = model.tri_all[self.tri]
        self.N = shape_weights(model.order, self.L)
        self.area = lumped_area(model, slave_ids)[ok] if ok.any() else np.zeros(0)
        self.count = int(ok.sum())

    def rows_for(self, d):
        """Dof-/Koeffizienten-Arrays fuer die relative Verschiebung entlang d (n,3)."""
        n = self.count
        dofs = np.concatenate([3 * self.s[:, None] + np.arange(3),
                               (3 * self.mnodes[:, :, None] + np.arange(3)).reshape(n, -1)], axis=1)
        coefs = np.concatenate([d, (-self.N[:, :, None] * d[:, None, :]).reshape(n, -1)], axis=1)
        return dofs, coefs


def detect_body_contacts(model, tol, kind="frictionless"):
    """Automatische Kontaktpaare zwischen allen Koerperpaaren mit Abstand <= tol."""
    out = []
    for a in range(model.nbodies):
        for b in range(a + 1, model.nbodies):
            ta, tb = np.flatnonzero(model.tri_body == a), np.flatnonzero(model.tri_body == b)
            if len(ta) == 0 or len(tb) == 0:
                continue
            pa = Pairs(model, model.nodes_of_tris(model.tri_body == a), tb, tol)
            if pa.count == 0:
                continue
            out.append(dict(name=f"Koerper {a} / {b}", type=kind,
                            slave=dict(body=a), master=dict(body=b), tol=tol, pairs=pa.count))
    return out


# ==========================================================================
# Kontakt
# ==========================================================================
def _contact_stiffness(model, fem, pairs, alpha):
    return alpha * fem.E / h_ref(model) * pairs.area


def add_tied_rows(model, fem, rows, spec):
    """Verbundkontakt: relative Verschiebung zwischen Slave-Knoten und Master-Flaeche = 0 (Penalty)."""
    pairs = Pairs(model, surface_nodes_of_spec(model, spec["slave"]),
                  master_tris_of_spec(model, spec["master"]), float(spec.get("tol", 0.01 * model.diag)),
                  require_opposed=bool(spec.get("require_opposed", True)))
    if pairs.count == 0:
        raise FemError(f"Kontakt '{spec.get('name', '')}': keine Kontaktpaare innerhalb der Toleranz gefunden.")
    k = _contact_stiffness(model, fem, pairs, float(spec.get("penalty", ALPHA_TIED)))
    for d in (pairs.n, pairs.t1, pairs.t2):
        dofs, coefs = pairs.rows_for(d)
        rows.add(dofs, coefs, k, 0.0)
    return pairs


class ContactGroup:
    """Reibungsfreier oder reibungsbehafteter Kontakt (Penalty, Active-Set / Return-Mapping)."""

    def __init__(self, model, fem, spec, nd):
        self.kind = spec["type"]
        self.name = spec.get("name") or "Kontakt"
        self.mu = float(spec.get("mu", 0.0)) if self.kind == "friction" else 0.0
        self.pairs = Pairs(model, surface_nodes_of_spec(model, spec["slave"]),
                           master_tris_of_spec(model, spec["master"]),
                           float(spec.get("tol", 0.01 * model.diag)),
                           require_opposed=bool(spec.get("require_opposed", True)))
        p = self.pairs
        if p.count == 0:
            raise FemError(f"Kontakt '{self.name}': keine Kontaktpaare innerhalb der Toleranz gefunden.")
        self.k = _contact_stiffness(model, fem, p, float(spec.get("penalty", ALPHA_CONTACT)))
        self.G = []
        for d in (p.n, p.t1, p.t2):
            r = Rows(nd)
            dofs, coefs = p.rows_for(d)
            r.add(dofs, coefs, 1.0)
            self.G.append(r.matrix()[0])
        self.GT = [g.T.tocsr() for g in self.G]
        self.slip_c = np.zeros((p.count, 2))
        self.stick = False
        self.eps_t = 1e-4 * h_ref(model)      # Haft-Regularisierung [mm]
        self.nd = nd
        self.eps = 1e-6 * h_ref(model)         # Beruehrung (Spalt ~ 0) gilt als geschlossen

    def reference_K(self):
        """Steifigkeit mit allen Paaren geschlossen (nur Normalrichtung) - fuer die Vorspann-Referenz."""
        return (self.GT[0] @ sp.diags(self.k) @ self.G[0]).tocsr()

    def eval(self, u):
        p, k = self.pairs, self.k
        gn = p.g0 + self.G[0] @ u
        act = gn < self.eps
        f = self.GT[0] @ (k * np.minimum(gn, 0.0) * act)
        K = self.GT[0] @ sp.diags(k * np.where(gn <= 0, 1.0, 1e-6) * act) @ self.G[0]   # konsistent zu f
        fn = -k * np.minimum(gn, 0.0) * act
        slip_new = None
        sl = None
        ft = np.zeros(p.count)
        if self.kind == "friction":
            # regularisiertes Coulomb-Gesetz: q = lim * dt / sqrt(|dt|^2 + eps^2), lim = mu * fn
            # (glatt -> volles Newton-Verfahren mit konsistenter Tangente inkl. d(lim)/d(gn))
            raw = np.stack([self.G[1] @ u, self.G[2] @ u], axis=1)
            dt = raw - self.slip_c
            lim = self.mu * fn
            epsv = np.maximum(self.eps_t, lim / k)                 # nie steifer als der Penalty-Wert
            rho = np.sqrt((dt ** 2).sum(1) + epsv ** 2)
            c = lim / rho
            q = (c * act)[:, None] * dt
            f = f + self.GT[1] @ q[:, 0] + self.GT[2] @ q[:, 1]
            sl = act & (np.linalg.norm(dt, axis=1) > epsv)
            Tm = np.zeros((p.count, 2, 2))
            for a in range(2):
                for b in range(2):
                    Tm[:, a, b] = c * ((a == b) - dt[:, a] * dt[:, b] / rho ** 2) * act
                    if a == b:
                        Tm[:, a, b] += (k if self.stick else 1e-10 * k) * act
            for a in range(2):
                for b in range(2):
                    K = K + self.GT[1 + a] @ sp.diags(Tm[:, a, b]) @ self.G[1 + b]
                if FRICTION_COUPLING:                              # dq/dgn = -mu*k*dt/rho (unsymmetrisch)
                    K = K + self.GT[1 + a] @ sp.diags(np.where(gn < 0, -self.mu * k * dt[:, a] / rho, 0.0) * act) @ self.G[0]
            slip_new = np.where(act[:, None], raw - (epsv / rho)[:, None] * dt, raw)
            ft = np.linalg.norm(q, axis=1)
        return f, K.tocsr(), dict(act=act, fn=fn, slip=slip_new, ft=ft, sl=sl if self.kind == "friction" else None)

    def commit(self, st):
        self.last_ft = float(st["ft"].sum())            # Reibkraft des konvergierten Zustands
        if st["slip"] is not None:
            self.slip_c = st["slip"].copy()

    def summary(self, u):
        _, _, st = self.eval(u)
        return dict(name=self.name, type=self.kind, pairs=self.pairs.count, active=int(st["act"].sum()),
                    fn_total=float(st["fn"].sum()), ft_total=getattr(self, "last_ft", 0.0))

    def nodal_force(self, u, nn):
        _, _, st = self.eval(u)
        out = np.zeros(nn)
        np.add.at(out, self.pairs.s, st["fn"])
        return out


# ==========================================================================
# Schrauben
# ==========================================================================
class BoltSet:
    """Schraube = 3D-Balken (Euler-Bernoulli) zwischen zwei Referenzknoten (je 6 FG), die ueber
    starre Kopplungen (Penalty) an die Kopf- bzw. Mutterauflage angebunden sind. Vorspannung
    ueber eine Anzugsverkuerzung Delta (axiale Eigendehnung)."""

    def __init__(self, model, fem, specs):
        self.model, self.fem, self.specs = model, fem, specs
        self.n = len(specs)
        self.nd0 = fem.ndof
        self.nextra = 12 * self.n
        self.data = []
        for i, s in enumerate(specs):
            head, nut = core.resolve_ids(model, s["head"]), core.resolve_ids(model, s["nut"])
            wh, wn = lumped_area(model, head), lumped_area(model, nut)
            Ch = (wh[:, None] * model.nodes[head]).sum(0) / wh.sum()
            Cn = (wn[:, None] * model.nodes[nut]).sum(0) / wn.sum()
            a = Cn - Ch
            L = float(np.linalg.norm(a))
            if L < 1e-9:
                raise FemError(f"Schraube '{s.get('name', i)}': Kopf- und Mutterauflage liegen aufeinander.")
            a = a / L
            Lb = float(s.get("length") or L)
            d = float(s["diameter"])
            Eb = float(s.get("E", 210000.0))
            nub = float(s.get("nu", 0.3))
            A = math.pi * d * d / 4
            I = math.pi * d ** 4 / 64
            J = 2 * I
            G = Eb / (2 * (1 + nub))
            self.data.append(dict(name=s.get("name") or f"Schraube {i + 1}", head=head, nut=nut, Ch=Ch, Cn=Cn,
                                  a=a, L=Lb, A=A, I=I, J=J, E=Eb, G=G, kax=Eb * A / Lb,
                                  preload=float(s.get("preload", 0.0)), base=self.nd0 + 12 * i,
                                  Kl=self._local_K(Eb, G, A, I, J, Lb)))

    @staticmethod
    def _local_K(E, G, A, I, J, L):
        K = np.zeros((12, 12))
        k, kt = E * A / L, G * J / L
        K[0, 0] = K[6, 6] = k
        K[0, 6] = K[6, 0] = -k
        K[3, 3] = K[9, 9] = kt
        K[3, 9] = K[9, 3] = -kt
        c = E * I / L ** 3
        for dofs, sg in (((1, 5, 7, 11), 1.0), ((2, 4, 8, 10), -1.0)):
            blk = c * np.array([[12, 6 * L * sg, -12, 6 * L * sg],
                                [6 * L * sg, 4 * L * L, -6 * L * sg, 2 * L * L],
                                [-12, -6 * L * sg, 12, -6 * L * sg],
                                [6 * L * sg, 2 * L * L, -6 * L * sg, 4 * L * L]])
            K[np.ix_(dofs, dofs)] = blk
        return K

    def _T(self, a):
        ref = np.array([0.0, 0, 1]) if abs(a[2]) < 0.9 else np.array([1.0, 0, 0])
        ey = np.cross(ref, a)
        ey /= np.linalg.norm(ey)
        ez = np.cross(a, ey)
        R = np.array([a, ey, ez])
        T = np.zeros((12, 12))
        for b in range(4):
            T[3 * b:3 * b + 3, 3 * b:3 * b + 3] = R
        return T

    def assemble(self, nd, rows):
        """Rueckgabe: K_beam (nd x nd), F_pre_unit je Schraube (Liste von nd-Vektoren)."""
        model, fem = self.model, self.fem
        kc = PEN_CONSTRAINT * fem.E * h_ref(model)
        ri, ci, vi = [], [], []
        Fpre = []
        for b in self.data:
            T = self._T(b["a"])
            Kg = T.T @ b["Kl"] @ T                                  # lokal -> global
            idx = np.arange(b["base"], b["base"] + 12)
            ri.append(np.repeat(idx, 12))
            ci.append(np.tile(idx, 12))
            vi.append(Kg.ravel())
            kreg = 1e-8 * b["E"] * b["I"] / b["L"]
            rot = np.r_[b["base"] + 3:b["base"] + 6, b["base"] + 9:b["base"] + 12]
            ri.append(rot)
            ci.append(rot)
            vi.append(np.full(6, kreg))
            f = np.zeros(nd)
            f[b["base"]:b["base"] + 3] = b["kax"] * b["a"]            # Kopf: Zug zur Mutter
            f[b["base"] + 6:b["base"] + 9] = -b["kax"] * b["a"]
            Fpre.append(f)
            for patch, C, ref in ((b["head"], b["Ch"], b["base"]), (b["nut"], b["Cn"], b["base"] + 6)):
                P = model.nodes[patch]
                r = P - C
                for d in range(3):
                    dofs_d = np.concatenate([3 * patch[:, None] + d, np.full((len(patch), 1), ref + d),
                                             np.tile(np.arange(ref + 3, ref + 6), (len(patch), 1))], axis=1)  # (n,5)
                    skew = np.zeros((len(patch), 3))
                    if d == 0:
                        skew[:, 1], skew[:, 2] = -r[:, 2], r[:, 1]
                    elif d == 1:
                        skew[:, 0], skew[:, 2] = r[:, 2], -r[:, 0]
                    else:
                        skew[:, 0], skew[:, 1] = -r[:, 1], r[:, 0]
                    cf = np.concatenate([np.ones((len(patch), 1)), -np.ones((len(patch), 1)), skew], axis=1)
                    rows.add(dofs_d, cf, kc, 0.0)
        Kb = sp.coo_matrix((np.concatenate(vi), (np.concatenate(ri), np.concatenate(ci))), shape=(nd, nd)).tocsr()
        return Kb, Fpre

    def tensions(self, u, delta):
        """Axialkraft, Querkraft, Biegemoment je Schraube."""
        out = []
        for i, b in enumerate(self.data):
            ue = u[b["base"]:b["base"] + 12]
            T = self._T(b["a"])
            fl = b["Kl"] @ (T @ ue)
            axial = b["kax"] * ((ue[6:9] - ue[0:3]) @ b["a"] + delta[i])
            shear = max(math.hypot(fl[1], fl[2]), math.hypot(fl[7], fl[8]))
            bend = max(math.hypot(fl[4], fl[5]), math.hypot(fl[10], fl[11]))
            out.append(dict(name=b["name"], axial=float(axial), shear=float(shear), bending=float(bend),
                            preload=b["preload"], delta=float(delta[i])))
        return out


# ==========================================================================
# Lineare Loeser (mit Wiederverwendung der Faktorisierung)
# ==========================================================================
class FreeSolver:
    """Loest K_ff x = b fuer die freien Freiheitsgrade; Faktorisierung wird wiederverwendet."""

    def __init__(self, K, free):
        self.free = free
        self.Kff = K[free][:, free].tocsc()
        self.lu = None
        if self.Kff.shape[0] <= 60000:
            self.lu = spla.splu(self.Kff)

    def solve(self, b):
        x = self.lu.solve(b) if self.lu is not None else core.linear_solve(self.Kff, b)
        if not np.all(np.isfinite(x)):
            raise FemError("Loesung ungueltig - Lagerung ausreichend? (Starrkoerperbewegung moeglich)")
        return x


# ==========================================================================
# Nichtlineares Material: von-Mises-Plastizitaet, isotrope (mehrfach-)lineare Verfestigung
# ==========================================================================
def plastic_curve(mat, E):
    """Fliesskurve als Arrays (plastische Vergleichsdehnung, Fliessspannung)."""
    if mat.get("curve"):
        c = np.asarray(mat["curve"], float).reshape(-1, 2)
        c = c[np.argsort(c[:, 0])]
        if c[0, 0] > 0:
            c = np.vstack([[0.0, c[0, 1]], c])
        if np.any(np.diff(c[:, 0]) <= 0):
            raise FemError("Fliesskurve: plastische Dehnungen muessen streng aufsteigend sein.")
        if np.any(np.diff(c[:, 1]) < 0):
            raise FemError("Fliesskurve: Entfestigung (fallende Spannung) wird nicht unterstuetzt.")
    elif mat.get("rp"):
        et = float(mat.get("et") or E / 100.0)
        if not 0 <= et < E:
            raise FemError("Tangentenmodul Et muss zwischen 0 und E liegen.")
        H = E * et / (E - et)
        c = np.array([[0.0, float(mat["rp"])], [1.0, float(mat["rp"]) + H]])
    else:
        raise FemError("Plastizitaet braucht eine Streckgrenze (rp) oder eine Fliesskurve im Material.")
    return c[:, 0], c[:, 1]


class PlasticModel:
    """J2-Plastizitaet an den Gausspunkten (Return-Mapping, konsistente Tangente)."""

    ID = np.array([[2 / 3, -1 / 3, -1 / 3, 0, 0, 0], [-1 / 3, 2 / 3, -1 / 3, 0, 0, 0],
                   [-1 / 3, -1 / 3, 2 / 3, 0, 0, 0], [0, 0, 0, .5, 0, 0], [0, 0, 0, 0, .5, 0],
                   [0, 0, 0, 0, 0, .5]])

    def __init__(self, fem, curve, nd):
        self.fem, self.nd = fem, nd
        self.ca, self.cs = curve
        self.G = fem.E / (2 * (1 + fem.nu))
        self.Kb = fem.E / (3 * (1 - 2 * fem.nu))
        Lg, wg = core.gauss_points(fem.order)
        self.P = len(wg)
        self.chunks, self.B, self.wd = [], [], []
        for s in range(0, fem.m, core.CHUNK):
            sl = slice(s, min(s + core.CHUNK, fem.m))
            B, detJ = fem._B(sl, Lg)
            self.chunks.append(sl)
            self.B.append(B)
            self.wd.append(np.abs(detJ) * wg[None, :])
        self.epsp = np.zeros((fem.m, self.P, 6))
        self.alpha = np.zeros((fem.m, self.P))
        self._new = None
        self.one = np.zeros((6, 6))
        self.one[:3, :3] = 1.0
        fem.assemble()                                   # stellt rows/cols bereit

    def yield_slope(self, a):
        i = np.clip(np.searchsorted(self.ca, a, side="right") - 1, 0, len(self.ca) - 2)
        sl = (self.cs[i + 1] - self.cs[i]) / (self.ca[i + 1] - self.ca[i])
        return self.cs[i] + sl * (a - self.ca[i]), sl

    def eval(self, u):
        fem, G = self.fem, self.G
        f = np.zeros(self.nd)
        Kdata = np.empty((fem.m, fem.ne * fem.ne))
        epsp_n, alpha_n = np.empty_like(self.epsp), np.empty_like(self.alpha)
        self._sig = np.empty_like(self.epsp)
        for sl, B, wd in zip(self.chunks, self.B, self.wd):
            ue = u[fem.edofs[sl]]
            eps = np.einsum("cpij,cj->cpi", B, ue)
            sig_tr = np.einsum("ij,cpj->cpi", fem.D, eps - self.epsp[sl])
            p = sig_tr[..., :3].sum(-1) / 3
            dev = sig_tr.copy()
            dev[..., :3] -= p[..., None]
            sn2 = (dev[..., :3] ** 2).sum(-1) + 2 * (dev[..., 3:] ** 2).sum(-1)
            q_tr = np.sqrt(1.5 * sn2)
            an = self.alpha[sl]
            sy_n, _ = self.yield_slope(an)
            pl = q_tr > sy_n * (1 + 1e-12)
            dg = np.zeros_like(q_tr)
            D = np.broadcast_to(fem.D, sig_tr.shape[:2] + (6, 6)).copy()
            if pl.any():
                qt, a0 = q_tr[pl], an[pl]
                x = (qt - sy_n[pl]) / (3 * G + 1e-3 * G)
                for _ in range(40):
                    sy, H = self.yield_slope(a0 + x)
                    xn = x + (qt - 3 * G * x - sy) / (3 * G + H)
                    done = np.max(np.abs(xn - x)) < 1e-14
                    x = xn
                    if done:
                        break
                dg[pl] = x
                sy, H = self.yield_slope(a0 + x)
                theta = 1 - 3 * G * x / qt
                Nv = dev[pl] / np.sqrt(sn2[pl])[:, None]
                c = 6 * G * G * (x / qt - 1 / (3 * G + H))
                D[pl] = (self.Kb * self.one[None] + (2 * G * theta)[:, None, None] * self.ID[None]
                         + c[:, None, None] * np.einsum("ni,nj->nij", Nv, Nv))
            theta_all = np.where(q_tr > 0, 1 - 3 * G * dg / np.maximum(q_tr, 1e-300), 1.0)
            sig = dev * theta_all[..., None]
            sig[..., :3] += p[..., None]
            ntens = 1.5 * dev / np.maximum(q_tr, 1e-300)[..., None]
            ntens[..., 3:] *= 2.0                                  # technische Scherdehnung
            epsp_n[sl] = self.epsp[sl] + dg[..., None] * ntens
            alpha_n[sl] = an + dg
            self._sig[sl] = sig
            fe = np.einsum("cp,cpji,cpj->ci", wd, B, sig)
            f += np.bincount(fem.edofs[sl].ravel(), weights=fe.ravel(), minlength=self.nd)
            DB = np.matmul(D, B)
            Kdata[sl] = np.einsum("cp,cpji,cpjl->cil", wd, B, DB, optimize=True).reshape(len(ue), -1)
        self._new = (epsp_n, alpha_n)
        K = sp.coo_matrix((Kdata.ravel(), (fem.rows, fem.cols)), shape=(self.nd, self.nd)).tocsr()
        return f, K

    def commit(self):
        self.epsp, self.alpha = self._new[0].copy(), self._new[1].copy()

    def nodal(self, u):
        """Knotenwerte (Mittel ueber Elemente): von Mises und plastische Vergleichsdehnung."""
        self.eval(u)
        fem = self.fem
        s = self._sig
        p = s[..., :3].sum(-1) / 3
        dev = s.copy()
        dev[..., :3] -= p[..., None]
        vm_e = np.sqrt(1.5 * ((dev[..., :3] ** 2).sum(-1) + 2 * (dev[..., 3:] ** 2).sum(-1))).mean(1)
        ep_e = self._new[1].mean(1)
        vm, ep, cnt = (np.zeros(len(fem.nodes)) for _ in range(3))
        for a in range(fem.nen):
            np.add.at(vm, fem.tets[:, a], vm_e)
            np.add.at(ep, fem.tets[:, a], ep_e)
            np.add.at(cnt, fem.tets[:, a], 1)
        return vm / np.maximum(cnt, 1), ep / np.maximum(cnt, 1)


# ==========================================================================
# Allgemeiner Newton-Loeser mit Laststeigerung
# ==========================================================================
def _pad(K, nd):
    n = K.shape[0]
    if n == nd:
        return K.tocsr()
    return sp.bmat([[K, None], [None, sp.csr_matrix((nd - n, nd - n))]], format="csr")


class NonlinearSystem:
    def __init__(self, fem, nd, Kel, plastic, Kx, Fx, contacts, F, Fpre, cmask, cval):
        self.fem, self.nd, self.nm = fem, nd, fem.ndof
        self.Kel = _pad(Kel, nd)
        self.plastic, self.Kx, self.Fx, self.contacts = plastic, Kx, Fx, contacts
        self.F, self.Fpre, self.cmask, self.cval = F, Fpre, cmask, cval
        self.free = np.flatnonzero(~cmask)
        self.nonlinear = plastic is not None or bool(contacts)
        self.friction = any(getattr(c, 'kind', '') == 'friction' for c in contacts)
        self.react = None

    def residual(self, u, le, lp):
        if self.plastic is not None:
            f, K = self.plastic.eval(u[:self.nm])
        else:
            f, K = self.Kel @ u, self.Kel
        f = f + self.Kx @ u - le * self.Fx
        K = K + self.Kx
        states = []
        for c in self.contacts:
            fc, Kc, st = c.eval(u)
            f = f + fc
            K = K + Kc
            states.append(st)
        Fe = le * self.F + lp * self.Fpre
        return Fe - f, K, states, Fe

    def newton(self, u, le, lp, tol, maxit):
        cm = self.cmask
        u[cm] = le * self.cval[cm]
        prev = None
        cache = None
        for it in range(maxit + 1):
            if cache is None:
                for c in self.contacts:
                    c.stick = (it == 0)              # Haft-Praediktor im ersten Schritt
                r, K, states, Fe = self.residual(u, le, lp)
            else:
                r, K, states, Fe = cache
            for c in self.contacts:
                c.stick = False
            rf = r[self.free]
            ref = max(np.linalg.norm(Fe[self.free]), 1e-6 * np.linalg.norm(K[self.free][:, self.free] @ u[self.free]), 1e-30)
            stable = prev is not None and all(np.array_equal(a["act"], b["act"]) for a, b in zip(states, prev)) \
                if states else True
            if (not self.nonlinear and it >= 1) or (np.linalg.norm(rf) <= tol * ref and (stable or not states)
                                                      and (it > 0 or not self.nonlinear)):
                self.react = -r[cm]
                return True, u, states
            if it == maxit:
                break
            try:
                du = core.linear_solve(K[self.free][:, self.free], rf, sym=not self.friction)
            except FemError:
                return False, u, states
            cache = None
            u[self.free] += du
            prev = states
        return False, u, states

    def solve_phase(self, u, le0, le1, lp0, lp1, steps, tol, maxit, label=""):
        t, dt = 0.0, 1.0 / max(1, steps)
        while t < 1 - 1e-12:
            tt = min(1.0, t + dt)
            le, lp = le0 + (le1 - le0) * tt, lp0 + (lp1 - lp0) * tt
            ok, un, states = self.newton(u.copy(), le, lp, tol, maxit)
            if ok:
                u = un
                if self.plastic is not None:
                    self.plastic.commit()
                for c, st in zip(self.contacts, states):
                    c.commit(st)
                t = tt
                if self.nonlinear:
                    log(f"  {label}Laststufe {tt:.3f} konvergiert")
            else:
                dt /= 2
                log(f"  {label}keine Konvergenz - Schrittweite halbiert ({dt:.4f})")
                if dt < 1.0 / (max(1, steps) * 64):
                    raise FemError("Das Newton-Verfahren konvergiert nicht. Mehr Laststufen oder weichere "
                                   "Kontakt-/Materialparameter versuchen.")
        return u


# ==========================================================================
# Topologieoptimierung: Ziele, Symmetrie, Extrusion
# ==========================================================================
def symmetry_operator(model, sym, extrusion):
    """Mittelungsoperator S (m x m) fuer Spiegelebenen und Extrusionsrichtung. Rueckgabe: (S, Text)."""
    m = len(model.tets)
    cen = model.nodes[model.tets[:, :4]].mean(1)
    tree = cKDTree(cen)
    spacing = float(tree.query(cen, k=2)[0][:, 1].mean())
    lo, hi = model.nodes.min(0), model.nodes.max(0)
    planes = []
    for ax, name in enumerate("xyz"):
        if sym.get(name):
            pos = (sym.get("pos") or {}).get(name)
            planes.append((ax, 0.5 * (lo[ax] + hi[ax]) if pos is None else float(pos)))
    perms, msgs = [np.arange(m)], []
    for mask in range(1, 2 ** len(planes)):
        mir = cen.copy()
        for k, (ax, pos) in enumerate(planes):
            if mask >> k & 1:
                mir[:, ax] = 2 * pos - mir[:, ax]
        d, idx = tree.query(mir)
        perms.append(idx)
        msgs.append(d.mean() / spacing)
    S = sp.csr_matrix((m, m))
    for idx in perms:
        S = S + sp.coo_matrix((np.ones(m), (np.arange(m), idx)), shape=(m, m)).tocsr()
    S = S / len(perms)
    txt = []
    if planes:
        txt.append("Symmetrie " + ",".join("xyz"[ax] for ax, _ in planes)
                   + f" (mittlere Spiegelabweichung {max(msgs):.2f} Elementabstaende)")
        if max(msgs) > 0.5:
            log("WARNUNG: Das Netz ist nicht symmetrisch zur gewaehlten Ebene - Symmetrie nur naeherungsweise.")
    if extrusion:
        ax = "xyz".index(str(extrusion).lower())
        other = [i for i in range(3) if i != ax]
        pr = cen[:, other]
        pairs = cKDTree(pr).query_pairs(0.1 * spacing, output_type="ndarray")
        g = sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(m, m))
        _, gid = connected_components(g, directed=False)
        cnt = np.bincount(gid)
        Ind = sp.coo_matrix((np.ones(m), (np.arange(m), gid)), shape=(m, len(cnt))).tocsr()
        S = (Ind @ sp.diags(1 / cnt) @ Ind.T) @ S
        txt.append(f"Extrusion in {extrusion}-Richtung")
    S = (S + S.T) / 2
    return S.tocsr(), "; ".join(txt)


def _oc_update(rho, dc, dv, vol, A, passive, vf_total, move=0.2):
    """OC-Aktualisierung fuer: min c bei Volumenanteil <= vf (Bisektion auf den Multiplikator)."""
    lo_b, hi_b = np.maximum(rho - move, 1e-3), np.minimum(rho + move, 1.0)
    l1, l2 = 0.0, 1e9
    for _ in range(200):
        lm = 0.5 * (l1 + l2)
        rn = np.clip(rho * np.sqrt(np.maximum(-dc, 0) / (dv * lm + 1e-300)), lo_b, hi_b)
        rtn = A @ rn
        rtn[passive] = 1.0
        if (vol * rtn).sum() > vf_total:
            l1 = lm
        else:
            l2 = lm
        if (l2 - l1) / (l1 + l2 + 1e-300) < 1e-5:
            break
    return rn


def _min_volume_update(rho, g, dg, dv, passive, gmax, move=0.2):
    """min V bei g(rho) <= gmax mit reziproker Naeherung; Bisektion (logarithmisch) auf lambda."""
    dg = np.minimum(dg, -1e-30)
    lo_b, hi_b = np.maximum(rho - move, 1e-3), np.minimum(rho + move, 1.0)
    a = -rho ** 2 * dg                                  # dg/dy mit y = 1/rho  (>0)
    l1, l2 = 1e-20, 1e20
    rn = hi_b.copy()
    for _ in range(300):
        lm = math.sqrt(l1 * l2)
        rn = np.clip(rho * np.sqrt(lm * (-dg) / np.maximum(dv, 1e-300)), lo_b, hi_b)
        rn[passive] = 1.0
        g_new = g + np.sum(a * (1 / rn - 1 / rho))
        if g_new > gmax:
            l1 = lm
        else:
            l2 = lm
        if l2 / l1 < 1 + 1e-6:
            break
    return rn


def topopt_ext(setup, model, fem, nd, Kx, F, cmask, passive, callback):
    """Topologieoptimierung mit Zielwahl, Symmetrie und Extrusion (lineare Zusatzterme erlaubt)."""
    prm = setup["analysis"]["topopt"]
    obj = prm.get("objective", "compliance")
    vf, p, maxit = float(prm["volfrac"]), float(prm["penal"]), int(prm["maxit"])
    rmin = float(prm["rmin"]) if prm.get("rmin") else core.default_rmin(model)
    vol, m, nm = fem.vol, fem.m, fem.ndof
    Emin = fem.EMIN
    Hn = fem.density_filter(rmin)
    S, txt = symmetry_operator(model, prm.get("symmetry") or {}, prm.get("extrusion"))
    A = (Hn @ S).tocsr()
    AT = A.T.tocsr()
    free = np.flatnonzero(~cmask)
    zero = np.zeros(nd)

    def solve_design(rt):
        K = _pad(fem.assemble(fem.stiffness_factor(rt, p)), nd) + Kx
        fs = FreeSolver(K, free)
        u = zero.copy()
        u[free] = fs.solve(F[free])
        return u, fs

    def energy(u):
        ue = u[:nm][fem.edofs]
        return np.einsum("ci,cij,cj->c", ue, fem.Ke0, ue, optimize=True), ue

    L = None
    if obj == "volume_disp":
        dsel = prm.get("disp_sel")
        if not dsel:
            raise FemError("Verschiebungsgrenze: bitte Messknoten (disp_sel) angeben.")
        if not prm.get("disp_limit"):
            raise FemError("Verschiebungsgrenze: bitte disp_limit (mm) angeben.")
        ids = core.resolve_ids(model, dsel)
        ax = "xyz".index(str(prm.get("disp_dir", "z")).lower())
        L = np.zeros(nd)
        L[3 * ids + ax] = 1.0 / len(ids)

    log(f"Topologieoptimierung ({obj}), Filterradius {rmin:.3g} mm, p={p}" + (f"; {txt}" if txt else ""))
    # Ausgangsentwurf und Grenzwerte
    if obj == "compliance":
        rho = np.full(m, vf)
    else:
        rho = np.ones(m)
    rho[passive] = 1.0
    rt_full = np.ones(m)
    u_full, _ = solve_design(rt_full)
    c_full = float(F @ u_full)
    cmax = c_full / (float(prm.get("stiffness_pct", 50.0)) / 100.0) if obj == "volume_compliance" else None
    gmax = float(prm["disp_limit"]) if obj == "volume_disp" else None
    if obj == "volume_disp":
        g_full = abs(float(L @ u_full))
        if g_full > gmax:
            log(f"WARNUNG: schon die Vollstruktur ueberschreitet die Verschiebungsgrenze ({g_full:.4g} > {gmax:g} mm).")
    vtot = vol.sum()
    rt_new = rho
    for it in range(1, maxit + 1):
        rt = A @ rho
        rt[passive] = 1.0
        u, fs = solve_design(rt)
        ce, ue = energy(u)
        fac = fem.stiffness_factor(rt, p)
        dfac = p * (1 - Emin) * rt ** (p - 1)
        comp = float(F @ u)
        dc_rt = -dfac * ce                                     # d c / d rt
        dc = AT @ dc_rt
        dv = AT @ vol
        dvn = dv / dv.max()
        if obj == "compliance":
            dcn = dc / max(np.abs(dc).max(), 1e-300)
            rn = _oc_update(rho, dcn, dvn, vol, A, passive, vf * vtot)
            g_val, g_ok = comp, True
        elif obj == "volume_compliance":
            rn = _min_volume_update(rho, comp, dc, dvn, passive, cmax)
            g_val, g_ok = comp, comp <= cmax * 1.01
        else:
            lam = np.zeros(nd)
            lam[free] = fs.solve(L[free])
            sgn = 1.0 if float(L @ u) >= 0 else -1.0
            le = lam[:nm][fem.edofs]
            ge = np.einsum("ci,cij,cj->c", le, fem.Ke0, ue, optimize=True)
            dg = AT @ (-dfac * ge * sgn)
            g_val = sgn * float(L @ u)
            rn = _min_volume_update(rho, g_val, dg, dvn, passive, gmax)
            g_ok = g_val <= gmax * 1.01
        change = float(np.abs(rn - rho).max())
        rho = rn
        rt_new = A @ rho
        rt_new[passive] = 1.0
        vfrac = float((vol * rt_new).sum() / vtot)
        stop = callback(it, comp, vfrac, change, rt_new, u[:nm], rt) if callback else False
        if stop or (change < 0.01 and it >= 15 and g_ok):
            break
    u, _ = solve_design(rt_new)
    if obj == "volume_compliance":
        log(f"Nachgiebigkeit {float(F @ u):.4g} (Grenze {cmax:.4g}, Vollstruktur {c_full:.4g})")
    if obj == "volume_disp":
        log(f"Verschiebung am Messpunkt {abs(float(L @ u)):.4g} mm (Grenze {gmax:g} mm)")
    return rt_new, u


# ==========================================================================
# Hauptfunktion
# ==========================================================================
def _expand_contacts(model, specs):
    out = []
    for c in specs:
        if c.get("auto"):
            a = c["auto"]
            kind = a.get("type", "frictionless")
            tol = float(a.get("tol", 0.01 * model.diag))
            found = detect_body_contacts(model, tol, kind)
            if not found:
                raise FemError(f"Automatische Kontakterkennung: keine Koerperpaare innerhalb {tol:g} mm gefunden "
                               f"(Koerper im Modell: {model.nbodies}).")
            for d in found:
                d.pop("pairs", None)
                d["mu"] = a.get("mu", 0.0)
                if a.get("penalty"):
                    d["penalty"] = a["penalty"]
                out.append(d)
                if kind != "tied":                      # beide Richtungen (symmetrischer Kontakt)
                    r = dict(d)
                    r["name"] = d["name"] + " (umgekehrt)"
                    r["slave"], r["master"] = d["master"], d["slave"]
                    out.append(r)
        else:
            out.append(c)
    return out


def _saver_wrapper(setup, model, fem, base_dir, callback):
    prm = setup["analysis"]["topopt"]
    saver = None
    if prm.get("save_dir"):
        saver = core.IterationSaver(core.resolve_path(base_dir, prm["save_dir"]),
                                    prm.get("save_every", 5), prm.get("save_vtk", True))
        log(f"Zwischenergebnisse werden gespeichert in {saver.dir} (alle {saver.every} Iterationen)")

    def cb(it, comp, vfrac, change, rt_new, u, rt_used):
        if saver is not None:
            saver.row(it, comp, vfrac, change)
            if saver.vtk and saver.wanted(it):
                saver.save_vtk(f"{it:04d}", model, fem, u, rt_used)
        return callback(it, comp, vfrac, change, rt_new, u, rt_used) if callback else False
    return cb, saver


def run_advanced(setup, model, fem, callback=None, base_dir="."):
    a = setup["analysis"]
    nl = a.get("nonlinear", {})
    kind = a["type"]
    cmask0, cval0, F0 = core.build_bc(model, setup)
    bolts = BoltSet(model, fem, setup["bolts"]) if setup.get("bolts") else None
    nb = bolts.nextra if bolts else 0
    nm = fem.ndof
    nd = nm + nb
    cmask = np.r_[cmask0, np.zeros(nb, bool)]
    cval = np.r_[cval0, np.zeros(nb)]
    F = np.r_[F0, np.zeros(nb)]
    rows = Rows(nd)
    for line in add_support_rows(model, fem, rows, setup["supports"]):
        log(line)
    contacts_nl, tied_info = [], []
    for spec in _expand_contacts(model, setup.get("contacts") or []):
        typ = spec.get("type", "tied")
        if typ == "tied":
            pr = add_tied_rows(model, fem, rows, spec)
            log(f"Kontakt '{spec.get('name', '')}' (verbunden): {pr.count} Paare")
        elif typ in ("frictionless", "friction"):
            cg = ContactGroup(model, fem, spec, nd)
            contacts_nl.append(cg)
            log(f"Kontakt '{cg.name}' ({typ}{', mu=%g' % cg.mu if typ == 'friction' else ''}): "
                f"{cg.pairs.count} Paare")
        else:
            raise FemError(f"Unbekannte Kontaktart: {typ}")
    Fpre_list = []
    Kb = None
    if bolts:
        Kb, Fpre_list = bolts.assemble(nd, rows)
        for b in bolts.data:
            log(f"Schraube '{b['name']}': Laenge {b['L']:.2f} mm, Vorspannung {b['preload']:g} N, "
                f"{len(b['head'])}/{len(b['nut'])} Auflageknoten")
    Kx, Fx = rows.assemble()
    if Kb is not None:
        Kx = Kx + Kb
    if not cmask.any() and not any(s.get("kind", "fixed") != "fixed" or True for s in setup["supports"]):
        raise FemError("Kein Lager definiert.")
    if not setup["supports"]:
        raise FemError("Kein Lager definiert.")
    Kel = fem.assemble()

    if kind == "topopt":
        if contacts_nl or nl.get("plasticity"):
            raise FemError("Topologieoptimierung ist mit reibungsfreiem/Reibkontakt und Plastizitaet "
                           "nicht kombinierbar (verbundener Kontakt, Federn, Sonderlager gehen).")
        if bolts and any(b["preload"] for b in bolts.data):
            raise FemError("Topologieoptimierung unterstuetzt keine Schraubenvorspannung.")
        frozen = cmask0.reshape(-1, 3).any(1) | (F0.reshape(-1, 3) != 0).any(1)
        for s in setup["supports"]:
            if s.get("kind", "fixed") != "fixed":
                frozen[core.resolve_ids(model, s)] = True
        passive = frozen[model.tets].any(1)
        cb, saver = _saver_wrapper(setup, model, fem, base_dir, callback)
        rt, u = topopt_ext(setup, model, fem, nd, Kx, F, cmask, passive, cb)
        if saver is not None and saver.vtk:
            saver.save_vtk("final", model, fem, u[:nm], rt)
        res = dict(u=u[:nm].reshape(-1, 3), vm=fem.vonmises_nodes(u[:nm]), rho=rt, cmask=cmask0, F=F0)
        if bolts:
            res["bolts"] = bolts.tensions(u, np.zeros(bolts.n))
        return res

    # ---- statische / nichtlineare Rechnung ----
    plastic = None
    if nl.get("plasticity"):
        plastic = PlasticModel(fem, plastic_curve(setup["material"], fem.E), nd)
        log(f"Plastizitaet: von-Mises-Fliesskurve mit {len(plastic.ca)} Stuetzstellen")
    delta = np.zeros(bolts.n if bolts else 0)
    Fpre = np.zeros(nd)
    if bolts and any(b["preload"] for b in bolts.data):
        K = _pad(Kel, nd) + Kx
        for c in contacts_nl:
            K = K + c.reference_K()
        fs = FreeSolver(K, np.flatnonzero(~cmask))
        N = np.zeros((bolts.n, bolts.n))
        for i in range(bolts.n):
            u1 = np.zeros(nd)
            fr = fs.free
            u1[fr] = fs.solve(Fpre_list[i][fr])
            for j, b in enumerate(bolts.data):
                ue = u1[b["base"]:b["base"] + 12]
                N[j, i] = b["kax"] * ((ue[6:9] - ue[0:3]) @ b["a"] + (1.0 if i == j else 0.0))
        target = np.array([b["preload"] for b in bolts.data])
        try:
            delta = np.linalg.solve(N, target)
        except np.linalg.LinAlgError:
            raise FemError("Schraubenvorspannung nicht bestimmbar (Lagerung/Anbindung pruefen).")
        Fpre = sum(d * f for d, f in zip(delta, Fpre_list))
        log("Anzugsverkuerzung je Schraube: " + ", ".join(f"{d * 1000:.2f} um" for d in delta))
    sysm = NonlinearSystem(fem, nd, Kel, plastic, Kx, Fx, contacts_nl, F, Fpre, cmask, cval)
    friction = any(c.kind == "friction" for c in contacts_nl)
    steps = int(nl.get("steps", 10)) if (plastic is not None or friction) else 1
    tol, maxit = float(nl.get("tol", 1e-6)), int(nl.get("maxit", 40))
    if friction:
        maxit = max(maxit, 300)                     # Gleiten konvergiert linear, nicht quadratisch
    u = np.zeros(nd)
    has_pre = bool(np.any(Fpre))
    if sysm.nonlinear and has_pre:
        log("Vorspannen ...")
        u = sysm.solve_phase(u, 0.0, 0.0, 0.0, 1.0, steps, tol, maxit, "Vorspannung: ")
        log("Betriebslast ...")
        u = sysm.solve_phase(u, 0.0, 1.0, 1.0, 1.0, steps, tol, maxit, "Last: ")
    else:
        u = sysm.solve_phase(u, 0.0, 1.0, 1.0 if has_pre else 0.0, 1.0 if has_pre else 0.0,
                             steps, tol, maxit, "")
    um = u[:nm]
    Rf = np.zeros(nd)
    if sysm.react is not None:
        Rf[cmask] = sysm.react
    log("Summe Lasten (x,y,z):       " + str(F0.reshape(-1, 3).sum(0).round(3)))
    log("Summe Reaktionskraefte (feste Lager): " + str(Rf[:nm].reshape(-1, 3).sum(0).round(3)))
    if plastic is not None:
        vm, ep = plastic.nodal(um)
    else:
        vm, ep = fem.vonmises_nodes(um), None
    res = dict(u=um.reshape(-1, 3), vm=vm, rho=None, cmask=cmask0, F=F0, eps_p=ep)
    if contacts_nl:
        res["contact"] = sum(c.nodal_force(u, model.nn) for c in contacts_nl)
        res["contacts"] = [c.summary(u) for c in contacts_nl]
    if bolts:
        res["bolts"] = bolts.tensions(u, delta)
        for b in res["bolts"]:
            if b["preload"] and abs(b["axial"] - b["preload"]) > 0.05 * b["preload"] + 1.0:
                log(f"Hinweis: Axialkraft '{b['name']}' weicht nach der Last von der Vorspannung ab "
                    f"({b['axial']:.1f} N) - normale Lastaufteilung der Verbindung.")
    return res