"""Decoupe une seule image contenant 6 personnages (3 gris + 3 en couleur) en 6 images separees."""
import numpy as np
from scipy import ndimage as nd


def _fond(im):
    e = max(2, min(im.shape[:2]) // 100)
    bord = np.concatenate([im[:e].reshape(-1, 3), im[-e:].reshape(-1, 3), im[:, :e].reshape(-1, 3), im[:, -e:].reshape(-1, 3)])
    return np.median(bord, 0)


def _personnages(im, nb, seuil):
    """Liste de nb (masque, boite, fond) ou None."""
    h, w = im.shape[:2]
    fond = _fond(im)
    m = np.abs(im - fond).max(-1) > seuil
    m = nd.binary_opening(m, iterations=max(1, min(h, w) // 700))        # enleve les filets et le grain
    lab, n = nd.label(m, np.ones((3, 3)))
    if n < nb:
        return None
    boites = nd.find_objects(lab)
    aires = nd.sum_labels(m, lab, range(1, n + 1))
    dim = [(b[0].stop - b[0].start, b[1].stop - b[1].start) for b in boites]
    plein = [a / (d[0] * d[1]) for a, d in zip(aires, dim)]
    cand = [i for i in range(n) if plein[i] > .12 and dim[i][0] > .15 * h and dim[i][0] > .6 * dim[i][1]]
    if not cand:
        return None
    haut = max(dim[i][0] for i in cand)
    gros = [i for i in cand if dim[i][0] > .6 * haut]
    if len(gros) != nb:
        return None
    if max(aires[i] for i in gros) > .9 * h * w / nb:                    # un cadre plein, pas un personnage
        return None
    masques = [lab == i + 1 for i in gros]
    pres = max(2, int(.03 * haut))
    for j in range(n):                                                   # morceaux detaches : rendus au personnage qui les entoure
        if j in gros or aires[j] < 9:
            continue
        cy, cx = [(s.start + s.stop) / 2 for s in boites[j]]
        for k, i in enumerate(gros):
            y, x = boites[i]
            if y.start - pres <= cy <= y.stop + pres * .3 and x.start - pres <= cx <= x.stop + pres and dim[j][0] < .5 * haut:
                masques[k] |= lab == j + 1
                break
    out = []
    for q in masques:
        q = nd.binary_fill_holes(q)
        ys, xs = np.where(q)
        out.append((q, (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1), fond))
    return out


def _chercher(im, nb):
    for seuil in (.09, .06, .13, .04, .18, .25):
        r = _personnages(im, nb, seuil)
        if r:
            return r
    return None


def trouver(im):
    h, w = im.shape[:2]
    moities = (((0, h // 2, 0, w), (h // 2, h, 0, w)), ((0, h, 0, w // 2), (0, h, w // 2, w)))
    def ecart(z):
        a, b = [_fond(im[y0:y1, x0:x1]) for y0, y1, x0, x1 in z]
        return float(np.abs(a - b).max())
    differents = [z for z in moities if ecart(z) > .025]                 # deux moities de fonds differents : chacune a part
    r = None if differents else _chercher(im, 6)
    if r:
        return r
    for zones in differents or moities:
        tout = []
        for y0, y1, x0, x1 in zones:
            r = _chercher(im[y0:y1, x0:x1], 3)
            if not r:
                break
            for q, b, f in r:
                g = np.zeros((h, w), bool)
                g[y0:y1, x0:x1] = q
                tout.append((g, (b[0] + y0, b[1] + y0, b[2] + x0, b[3] + x0), f))
        if len(tout) == 6:
            return tout
    r = _chercher(im, 6) if differents else None
    if r:
        return r
    raise ValueError("Je ne trouve pas 6 personnages bien separes sur la planche. Il faut 3 vues grises + 3 vues en couleur, en entier, "
                     "avec un fond uni et de l'espace entre elles (les mains ne doivent pas se toucher).")


def _ordre(t):
    """face, profil, dos : le profil est le plus etroit, puis sens de lecture."""
    haut = max(b[1] - b[0] for _, b, _ in t)
    cy = [(b[0] + b[1]) / 2 for _, b, _ in t]
    cle = (lambda x: x[1][0]) if max(cy) - min(cy) > .5 * haut else (lambda x: x[1][2])
    t = sorted(t, key=cle)
    larg = [(b[3] - b[2]) / (b[1] - b[0]) for _, b, _ in t]
    i = int(np.argmin(larg))
    if larg[i] < .8 * sorted(larg)[1]:
        p = t.pop(i)
        t.insert(1, p)
    return t


def decouper(im):
    """im : H x W x 3 (0..1). Rend [face, profil, dos] gris puis [face, profil, dos] couleur, toutes de meme taille."""
    t = trouver(im)
    vif = [float((im[q].max(-1) - im[q].min(-1)).mean()) for q, _, _ in t]
    rang = sorted(range(6), key=lambda i: vif[i])
    if vif[rang[3]] < vif[rang[2]] * 1.3 + .01:
        raise ValueError("Je ne distingue pas les 3 vues grises des 3 vues en couleur : les vues grises doivent etre vraiment grises.")
    t = _ordre([t[i] for i in rang[:3]]) + _ordre([t[i] for i in rang[3:]])
    ht = max(b[1] - b[0] for _, b, _ in t)
    lt = max(b[3] - b[2] for _, b, _ in t)
    H = int(ht * 1.16) // 16 * 16 + 16
    W = max(int(lt * 1.12), int(H * .75)) // 16 * 16 + 16
    out = []
    marge = max(4, ht // 40)                                             # large bord garde : cheveux clairs sur fond blanc
    proche = np.argmin([nd.distance_transform_edt(~q) for q, _, _ in t], 0)
    for i, (q, (y0, y1, x0, x1), fond) in enumerate(t):
        large = (nd.distance_transform_edt(~q) <= marge) & (proche == i)
        Y0, Y1, X0, X1 = max(0, y0 - marge), min(im.shape[0], y1 + marge), max(0, x0 - marge), min(im.shape[1], x1 + marge)
        c = np.where(large[Y0:Y1, X0:X1, None], im[Y0:Y1, X0:X1], fond)
        toile = np.ones((H, W, 3), np.float32) * fond.astype(np.float32)
        oy, ox = (H - c.shape[0]) // 2, (W - c.shape[1]) // 2
        toile[oy:oy + c.shape[0], ox:ox + c.shape[1]] = c
        out.append(toile)
    return out
