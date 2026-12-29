"""Projection de texture par IA sur un modele 3D sans couleur (100 % local, avec les noeuds natifs de ComfyUI et Qwen Image Edit).

- AtelierCalerPhotos : cale tout seul les photos (face, profil, dos) sur le modele et prepare les cameras.
- AtelierPeindreForme : Qwen Image Edit peint chaque vue du modele d'apres les photos.
La projection elle-meme est faite par le noeud natif « Bake Texture From Views ».
"""
import math

import torch
import torch.nn.functional as F

import comfy.model_management as mm
import comfy.utils
import node_helpers
import nodes

ANGLES = (0, 90, 180, 270, 45, 135, 225, 315)          # face, profil gauche, dos, profil droit, puis les vues de trois quarts
NOMS = ("front view", "left side view", "back view", "right side view", "front left three-quarter view",
        "back left three-quarter view", "back right three-quarter view", "front right three-quarter view")
GRIS = 128 / 255


def _axes(angle):
    a = math.radians(angle)
    return torch.tensor([math.cos(a), 0.0, -math.sin(a)]), torch.tensor([math.sin(a), 0.0, math.cos(a)])   # droite de l'image, vers la camera


def _camera(cible, angle, demi, recul):
    """Camera sans perspective ; demi = moitie de la hauteur visible."""
    pos = cible + _axes(angle)[1] * recul
    xyz = lambda v: {"x": float(v[0]), "y": float(v[1]), "z": float(v[2])}
    a = math.radians(angle) / 2
    return {"position": xyz(pos), "target": xyz(cible), "quaternion": {"x": 0.0, "y": math.sin(a), "z": 0.0, "w": math.cos(a)},
            "fov": math.degrees(2 * math.atan(demi / recul)), "cameraType": "orthographic", "zoom": 1.0}


class AtelierCalerPhotos:
    DESCRIPTION = ("Détoure tes photos et les cale sur le modèle 3D (même hauteur, même place), puis prépare 8 caméras pour le corps "
                   "et 8 pour la tête. Le modèle doit être debout, de face vers la caméra.")
    CATEGORY = "3d/Atelier"
    FUNCTION = "run"
    RETURN_TYPES = ("LOAD3D_CAMERA", "LOAD3D_CAMERA", "LOAD3D_CAMERA", "IMAGE", "MASK", "IMAGE", "IMAGE")
    RETURN_NAMES = ("4 caméras photos", "8 caméras corps", "8 caméras tête", "photos calées", "masques", "photos tête", "aperçu")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
                    "mesh": ("MESH",), "bg_removal_model": ("BACKGROUND_REMOVAL",),
                    "face": ("IMAGE",), "profil_vers_gauche": ("IMAGE",), "dos": ("IMAGE",),
                    "hauteur_tete": ("FLOAT", {"default": 0.17, "min": 0.05, "max": 0.6, "step": 0.01,
                                               "tooltip": "Hauteur de la tête (cheveux compris) par rapport au corps. 0,17 = humain réaliste. Monte pour un style chibi."})},
                "optional": {"profil_vers_droite": ("IMAGE", {"tooltip": "Facultatif : sans elle, le profil gauche est retourné."})}}

    def run(self, mesh, bg_removal_model, face, profil_vers_gauche, dos, hauteur_tete, profil_vers_droite=None):
        v = mesh.vertices[0].float().cpu()
        v = v[torch.isfinite(v).all(-1)]
        lo, hi = v.amin(0), v.amax(0)
        haut, milieu = float(hi[1] - lo[1]), (lo + hi) / 2
        etendue = [v @ _axes(a)[0] for a in ANGLES]
        large = max(float(u.amax() - u.amin()) for u in etendue)
        recul = 4 * max(haut, large)
        demi = .553 * max(haut, large)
        crane = v[v[:, 1] > hi[1] - .75 * hauteur_tete * haut]
        ct = (crane.amin(0) + crane.amax(0)) / 2
        ct[1] = hi[1] - .48 * hauteur_tete * haut
        demi_t = .72 * hauteur_tete * haut

        photos, masques, tetes = [], [], []
        vues = [face, profil_vers_gauche, dos, profil_vers_droite]
        for i, img in enumerate(vues):
            retourne = img is None
            img = (vues[1] if retourne else img)[:1, ..., :3].float().cpu()
            m = bg_removal_model.encode_image(img)[0].float().cpu().clamp(0, 1)
            if retourne:
                img, m = img.flip(2), m.flip(1)
            ys, xs = torch.where(m > .5)
            if ys.numel() < 64:
                raise ValueError(f"Aucun personnage trouvé sur la photo n° {i + 1}.")
            y0, y1, x0, x1 = float(ys.min()), float(ys.max()) + 1, float(xs.min()), float(xs.max()) + 1
            pas = (y1 - y0) / haut                                  # pixels de la photo par unite du modele
            u, r = etendue[i], _axes(ANGLES[i])[0]
            um = float(u.amax() + u.amin()) / 2
            couche = torch.cat([img[0] * m[..., None] + GRIS * (1 - m[..., None]), m[..., None]], -1)

            def fenetre(cible, d, n=1024):
                cx = (x0 + x1) / 2 + (float(cible @ r) - um) * pas
                cy = y0 + (float(hi[1]) - float(cible[1])) * pas
                g = ((torch.arange(n) + .5) / n * 2 - 1) * d * pas
                h, w = couche.shape[:2]
                gx, gy = (cx + g) / w * 2 - 1, (cy + g) / h * 2 - 1
                grille = torch.stack([gx[None].expand(n, n), gy[:, None].expand(n, n)], -1)[None]
                dec = torch.cat([couche[..., :3] - GRIS, couche[..., 3:]], -1).permute(2, 0, 1)[None]    # hors photo = gris
                s = F.grid_sample(dec, grille, mode="bicubic", padding_mode="zeros", align_corners=False)[0].permute(1, 2, 0)
                return (s[..., :3] + GRIS).clamp(0, 1), s[..., 3].clamp(0, 1)

            c, k = fenetre(milieu, demi)
            photos.append(c)
            k = -F.max_pool2d(-k[None, None], 5, 1, 2)[0, 0]          # un peu a l'interieur : pas de fond sur le modele
            masques.append((k > .9).float())
            tetes.append(fenetre(ct, demi_t)[0])
        cams = [_camera(milieu, a, demi, recul) for a in ANGLES]
        cams_t = [_camera(ct, a, demi_t, recul) for a in ANGLES]
        photos, tetes = torch.stack(photos), torch.stack(tetes)
        if profil_vers_droite is None:
            tetes[3] = tetes[0]                                       # une coiffure n'est pas symetrique : la face guide mieux
        return cams[:4], cams, cams_t, photos, torch.stack(masques), tetes, torch.cat([photos, tetes])


CORPS = ("Repair the texture of the 3D character in Picture 1 ({vue}). Picture 2 shows how the character really looks. Remove smears, gaps, gray "
         "patches, doubled details and blur, and repaint clean sharp skin, hair, cloth and leather with the exact colors and materials of Picture 2. "
         "Keep Picture 1 pixel-aligned: same silhouette, same scale, same position, same face shape, same hair volume, same folds and buckles. "
         "Even flat lighting, plain gray background.")
TETE = ("Apply the colors and materials of the character from Picture 2 onto the gray untextured 3D model of Picture 1, {vue} of the head. Keep "
        "Picture 1 pixel-aligned: same silhouette, same scale, same position, same face shape, same folds and buckles. The hair must follow exactly "
        "the hair shape and strands of Picture 1, covering the face exactly where it does in Picture 1. Only the surface color changes. Even flat "
        "lighting, realistic skin, hair, cloth and leather, plain gray background.")


def _flou(x, sigma=20):
    n = 2 * int(3 * sigma) + 1
    k = torch.exp(-((torch.arange(n) - n // 2).float() ** 2) / (2 * sigma ** 2))
    k = (k / k.sum()).to(x)
    x = x.permute(2, 0, 1)[:, None]
    x = F.conv2d(F.pad(x, (n // 2, n // 2, 0, 0), mode="reflect"), k[None, None, None])
    x = F.conv2d(F.pad(x, (0, 0, n // 2, n // 2), mode="reflect"), k[None, None, :, None])
    return x[:, 0].permute(1, 2, 0)


def _transforme(x, p, mode="bilinear"):
    """Deplace / agrandit une image C,H,W ; p = echelle x, echelle y, decalage x, decalage y (1 = demi-image)."""
    h, w = x.shape[-2:]
    gy, gx = torch.meshgrid((torch.arange(h) + .5) / h * 2 - 1, (torch.arange(w) + .5) / w * 2 - 1, indexing="ij")
    g = torch.stack([gx * p[0] + p[2], gy * p[1] + p[3]], -1)[None].to(x)
    return F.grid_sample(x[None], g, mode=mode, padding_mode="border", align_corners=False)[0]


def _caler(m_peint, m_rendu):
    """Trouve le petit decalage qui superpose le personnage peint au rendu 3D."""
    a = F.interpolate(m_peint[None, None], scale_factor=.25, mode="area")[0]
    b = F.interpolate(m_rendu[None, None], scale_factor=.25, mode="area")[0]
    flou = lambda x, n: F.avg_pool2d(F.avg_pool2d(x[None], n, 1, n // 2), n, 1, n // 2)[0] if n > 1 else x
    p = torch.tensor([1., 1., 0., 0.])
    with torch.inference_mode(False), torch.enable_grad():
        a, b = a.clone(), b.clone()
        d = torch.zeros(4, requires_grad=True)
        for n, pas in ((13, .004), (5, .0015), (1, .0006)):
            aa, bb = flou(a, n), flou(b, n)
            opt = torch.optim.Adam([d], lr=pas)
            for _ in range(120):
                opt.zero_grad()
                t = _transforme(aa, p + .08 * torch.tanh(d / .08))
                (1 - 2 * (t * bb).sum() / (t.sum() + bb.sum())).backward()
                opt.step()
        p = (p + .08 * torch.tanh(d / .08)).detach()
    return p


def _etendre(im, m, n=24):
    """Prolonge les couleurs du personnage hors de son bord : jamais de fond gris sur le modele."""
    m = F.max_pool2d(m[None, None], 1)[0, 0]
    m = (-F.max_pool2d(-m[None, None], 5, 1, 2)[0, 0] > .5).float()
    x, k = im * m, m
    for _ in range(n):
        s = F.avg_pool2d(x[None], 3, 1, 1)[0]; q = F.avg_pool2d(k[None, None], 3, 1, 1)[0, 0]
        neuf = (k < .5) & (q > 0)
        x = torch.where(neuf, s / q.clamp_min(1e-6), x); k = torch.where(neuf, torch.ones_like(k), k)
    return torch.where(k > .5, x, im)


def _couleurs(im, m, ref, m_ref):
    """Rend a l'image peinte les couleurs de la photo : meme repartition, avec melange des canaux."""
    if min(float((m > .5).sum()), float((m_ref > .5).sum())) < 500:
        return im
    a, b = im[:, m > .5].double(), ref[:, m_ref > .5].double()
    ma, mb = a.mean(1, keepdim=True), b.mean(1, keepdim=True)
    ca = (a - ma) @ (a - ma).T / a.shape[1] + 1e-5 * torch.eye(3).double(); cb = (b - mb) @ (b - mb).T / b.shape[1] + 1e-5 * torch.eye(3).double()
    def rac(c, e):
        v, u = torch.linalg.eigh(c); return u @ torch.diag(v.clamp_min(1e-8) ** e) @ u.T
    s = rac(ca, .5); t = rac(ca, -.5) @ rac(s @ cb @ s, .5) @ rac(ca, -.5)      # transport le plus court entre les deux
    h, w = im.shape[1:]
    return (t @ (im.reshape(3, -1).double() - ma) + mb).reshape(3, h, w).float().clamp(0, 1)

def _cadre(x, h, w):
    """Photo calee (carree) -> cadre du rendu 3D : meme hauteur, largeur coupee ou completee."""
    x = F.interpolate(x[None], size=(h, h), mode="bilinear", align_corners=False)[0]
    if h >= w:
        g = (h - w) // 2
        return x[:, :, g:g + w]
    g = (w - h) // 2
    return F.pad(x, (g, w - h - g, 0, 0))


def _couleurs_paires(im, m, ref, m_ref):
    """Corrige les couleurs en comparant les MEMES endroits du personnage : le blond reste blond, le gris reste gris."""
    n = 8                                                            # moyennes de 8 x 8 pixels, prises dans le personnage
    k = ((m > .5) & (m_ref > .5)).float()
    petit = lambda x: F.avg_pool2d(x[None], n)[0]
    q = petit(k[None])[0]
    ok = q > .9
    if int(ok.sum()) < 200:
        return im
    a = (petit(im * k)[:, ok] / q[ok]).double().T; b = (petit(ref * k)[:, ok] / q[ok]).double().T
    un = torch.ones(len(a), 1).double(); A = torch.cat([a, un], 1)
    base = torch.eye(4, 3).double()                                  # au depart : ne rien changer
    M, rappel = base.clone(), torch.diag(torch.tensor([.02, .02, .02, .02]).double()) * len(a)
    for tour in range(30):                                            # les endroits qui ne correspondent pas comptent de moins en moins
        p = 1 / (1 + ((A @ M - b) ** 2).sum(1) / max(.12, .5 * .85 ** tour) ** 2)
        M = torch.linalg.solve((A * p[:, None]).T @ A + rappel, (A * p[:, None]).T @ b + rappel @ base)
    h, w = im.shape[1:]
    x = im.reshape(3, -1).double().T
    return (torch.cat([x, torch.ones(len(x), 1).double()], 1) @ M).T.reshape(3, h, w).float().clamp(0, 1)

def _poser_photo(photo, m_photo, rendu, k):
    """Pose les vraies couleurs de la photo sur le rendu gris, avec ses ombres. None si la photo ne colle pas assez a la forme."""
    h, w = k.shape
    ph, mp = _cadre(photo, h, w), _cadre(m_photo[None], h, w)
    p = _caler(mp[0], k)
    ph, mp = _transforme(ph, p, "bicubic").clamp(0, 1), _transforme(mp, p)[0]
    a, b = mp > .5, k > .5
    if float((a & b).sum() / (a | b).sum().clamp_min(1)) < .86:
        return None
    x = _etendre(ph, mp, 60)
    n = 41
    lum = rendu.mean(0) * k
    doux = F.avg_pool2d(lum[None, None], n, 1, n // 2)[0, 0] / F.avg_pool2d(k[None, None], n, 1, n // 2)[0, 0].clamp_min(1e-3)
    ombre = (lum / doux.clamp_min(.05)).clamp(.9, 1.06)
    return (x * ombre * k + GRIS * (1 - k)).clamp(0, 1), x


def _garder_couleurs(im, ref, k, n=61):
    """Ramene doucement les grandes zones de couleur a celles de la photo, sans toucher aux details."""
    q = F.avg_pool2d(k[None, None], n, 1, n // 2)[0].clamp_min(1e-3)
    zone = lambda x: F.avg_pool2d((x * k)[None], n, 1, n // 2)[0] / q
    im = im + (zone(ref) - zone(im)).clamp(-.15, .15)
    # l'IA surexpose parfois la peau : pas plus clair ni plus sombre que la photo autour du meme endroit
    haut = F.max_pool2d(ref[None], 15, 1, 7)[0] + .03
    bas = -F.max_pool2d(-ref[None], 15, 1, 7)[0] - .06
    return torch.minimum(torch.maximum(im, bas), haut).clamp(0, 1)

STYLE = ("Copy the exact colors, the exact borders between skin and clothes, and the same painted style as Picture 2. Even flat lighting, plain gray "
         "background.")
ETAPES = {
    "1 - peindre la forme": ("Apply the colors and materials of the character from Picture 2 onto the gray untextured 3D model of Picture 1, {vue}. Keep "
        "Picture 1 pixel-aligned: same silhouette, same scale, same position, same pose, same folds, straps and buckles. Only the surface color "
        "changes. The character in Picture 2 wears the same clothes. "),
    "2 - réparer les raccords": ("Repair the texture of the 3D character in Picture 1, {vue}. Picture 2 shows how the character really looks. Remove "
        "smears, stains, hand and finger marks on the legs, gaps, doubled details and blur, and repaint clean sharp skin, hair, cloth and leather. Keep "
        "Picture 1 pixel-aligned: same silhouette, same scale, same position, same pose, same clothes. "),
    "3 - finir la tête": ("Repair the texture of the 3D head in Picture 1, {vue}. Picture 2 shows how the character really looks. Remove smears, gaps, "
        "stains and blur, and repaint clean sharp skin, eyes, eyebrows, lips, hair, cloth and leather. The eyes are open. Keep Picture 1 "
        "pixel-aligned: same silhouette, same scale, same position, same face shape, same hair shape. ")}


def _enlever_debord(im, prof, masque, bande):
    """Efface la peinture qui a deborde d'un element de devant (le gant) sur ce qu'il cache (la cuisse), avec les couleurs voisines de derriere."""
    vote = lambda x, n: F.max_pool2d(x[None, None], 2 * n + 1, 1, n)[0, 0]
    dedans = masque > .5
    p = torch.where(dedans, prof, torch.zeros_like(prof))                            # proche = clair
    cote, bas = max(2, bande // 4), 2 * bande                                       # fin sur les cotes, plus long sous les doigts
    haut = F.max_pool2d(F.pad(p[None, None], (cote, cote, bas, 2)), (bas + 3, 2 * cote + 1), 1)[0, 0]
    pres = vote(p, cote) - p > .12
    dessous = (haut - p > .12) & ~pres
    derriere = dedans & (pres | dessous)
    devant = dedans & (p + vote(torch.where(dedans, -prof, torch.full_like(prof, -9.)), bande) > .12) & ~derriere
    def moyenne(zone):
        n = 2 * bande + 1
        k = F.avg_pool2d(zone.float()[None, None], n, 1, bande)[0, 0]
        return F.avg_pool2d((im * zone)[None], n, 1, bande)[0] / k.clamp_min(1e-6), k > 1e-4
    a, ka = moyenne(devant)
    b, kb = moyenne(dedans & ~derriere & ~devant)
    ecart = lambda c: ((im - c) ** 2).sum(0)
    tache = derriere & ka & (~kb | (ecart(a) < torch.where(pres, .7, .45) * ecart(b)))
    tache = derriere & (vote(tache.float(), 2) > .5)
    x = im * (dedans & ~devant & ~tache); k = (dedans & ~devant & ~tache).float()
    for _ in range(3 * bande):
        s = F.avg_pool2d(x[None], 5, 1, 2)[0]; q = F.avg_pool2d(k[None, None], 5, 1, 2)[0, 0]
        neuf = tache & (k < .5) & (q > 0)
        if not bool(neuf.any()):
            break
        x = torch.where(neuf, s / q.clamp_min(1e-6), x); k = torch.where(neuf, torch.ones_like(k), k)
    return torch.where(tache & (k > .5), x, im)


class AtelierPeindreForme:
    DESCRIPTION = ("Qwen Image Edit peint chaque vue de la forme d'après tes photos, puis chaque vue est recalée sur le modèle et ses couleurs "
                   "sont ramenées à celles des photos.")
    CATEGORY = "3d/Atelier"
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("vues peintes", "masques")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",), "clip": ("CLIP",), "vae": ("VAE",), "bg_removal_model": ("BACKGROUND_REMOVAL",),
            "rendus": ("IMAGE",), "masques": ("MASK",), "photos": ("IMAGE",),
            "etape": (list(ETAPES),),
            "force": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 1.0, "step": 0.05,
                                "tooltip": "Part laissée à l'IA. Forme : 1. Raccords : 0,5. Tête : 0,8."}),
            "seed": ("INT", {"default": 2, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
            "precision": ("STRING", {"default": "", "multiline": True,
                                     "tooltip": "Facultatif, en anglais : ce que l'IA ne doit pas rater (ex. : dark green shirt, brown hair)."})},
            "optional": {"profondeur": ("IMAGE",),
                         "profil_regarde_a_gauche": ("BOOLEAN", {"forceInput": True, "tooltip": "Quand un seul profil existe : dit lequel est le vrai, l'autre est retourné."})}}

    def run(self, model, clip, vae, bg_removal_model, rendus, masques, photos, etape, force, seed, precision, profondeur=None, profil_regarde_a_gauche=None):
        from comfy_extras.nodes_qwen import TextEncodeQwenImageEditPlus as Encodeur
        texte = ETAPES[etape] + STYLE + (" " + precision.strip() if precision.strip() else "")
        rendus, photos = rendus[..., :3].float().cpu(), photos[..., :3].float().cpu()
        masques = (masques.float().cpu() > .5).float()
        nb = rendus.shape[0]
        # autres workflows, sans profil droit : la gauche retournee a sa sacoche du mauvais cote, on montre la face
        retourne = profil_regarde_a_gauche is None and bool((photos[3] - photos[1].flip(1)).abs().mean() < .004)
        choix = (0, 1, 2, 0 if retourne else 3, 0, 2, 2, 0)
        detoure = lambda x: bg_removal_model.encode_image(x.movedim(0, -1)[None])[0].float().cpu().clamp(0, 1)
        conds, departs, sources, poses = [], [], [], []
        for i in range(nb):
            mm.throw_exception_if_processing_interrupted()
            texte_i, image = texte, rendus[i:i + 1]
            if profil_regarde_a_gauche is not None and etape.startswith("1") and i < 4:                      # la photo colle a la forme : l'IA part des vraies couleurs, pas du gris
                pose = _poser_photo(photos[i].movedim(-1, 0), detoure(photos[i].movedim(-1, 0)), rendus[i].movedim(-1, 0), masques[i])
                poses.append(pose)
                if pose is not None:
                    image = pose[0].movedim(0, -1)[None]
                    texte_i = ETAPES["2 - réparer les raccords"] + texte[len(ETAPES[etape]):]
            sources.append(image)
            c = Encodeur.execute(clip, texte_i.replace("{vue}", NOMS[i % 8]), vae=vae, image1=image, image2=photos[choix[i % 8]][None])[0]
            conds.append(node_helpers.conditioning_set_values(c, {"reference_latents_method": "index_timestep_zero"}))
        for i in range(nb):
            departs.append(vae.encode(sources[i]))
        latents = [nodes.common_ksampler(model, seed, 4, 1.0, "euler", "simple", c, nodes.ConditioningZeroOut().zero_out(c)[0], {"samples": d},
                                         denoise=min(force, .5) if i < len(poses) and poses[i] is not None else force)[0]["samples"]
                   for i, (c, d) in enumerate(zip(conds, departs))]
        images = []
        for l in latents:
            im = vae.decode(l)
            im = im.reshape(-1, *im.shape[-3:])[:1].float().cpu().movedim(-1, 1)
            images.append(comfy.utils.common_upscale(im, rendus.shape[2], rendus.shape[1], "lanczos", "disabled")[0].clamp(0, 1))
        out, sortie_m = [], []
        for i, im in enumerate(images):
            m, k, rendu = detoure(im), masques[i], rendus[i].movedim(-1, 0)
            iou = lambda x: float(((x > .5) & (k > .5)).sum() / ((x > .5) | (k > .5)).sum().clamp_min(1))
            p = _caler(m, k)
            m2 = _transforme(m[None], p)[0]
            if iou(m2) > iou(m):
                im, m = _transforme(im, p, "bicubic").clamp(0, 1), m2
            if etape.startswith("1"):
                ref = photos[i % 8 if i % 8 < 4 else choix[i % 8]].movedim(-1, 0)
                if i < len(poses) and poses[i] is not None:
                    im = _garder_couleurs(im, poses[i][1], k)
                elif i % 8 < 4:                                      # photo et rendu sont cales : on compare endroit par endroit
                    h, w = im.shape[1:]
                    im = _couleurs_paires(im, m * k, _cadre(ref, h, w), _cadre(detoure(ref)[None], h, w)[0])
            elif etape.startswith("2"):                              # couleurs d'ensemble gardees : une chaussure brune reste brune
                im = _etendre(im, m)
                fond = _etendre(rendu, k)
                im = (im.movedim(0, -1) + _flou(fond.movedim(0, -1)) - _flou(im.movedim(0, -1))).movedim(-1, 0).clamp(0, 1)
            else:
                im = _couleurs_paires(im, m * k, rendu, k)
            im = _etendre(im, m)
            if profondeur is not None and not etape.startswith("3") and i % 8 in (1, 3):     # de profil, la main cache la cuisse
                im = _enlever_debord(im, profondeur[i, ..., 0].float().cpu(), k, max(4, rendus.shape[1] // 60))
            out.append((im * k + GRIS * (1 - k)).movedim(0, -1))
            sortie_m.append(k)
        return torch.stack(out).clamp(0, 1), torch.stack(sortie_m)


class AtelierArgile:
    DESCRIPTION = "Transforme un rendu « normal » en rendu argile lisse et éclairé, pour bien juger la forme."
    CATEGORY = "3d/Atelier"
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"normales": ("IMAGE",), "masque": ("MASK",)}}

    def run(self, normales, masque):
        n = F.normalize(normales[..., :3].float() * 2 - 1, dim=-1)
        lum = lambda x, y, z: (n @ F.normalize(torch.tensor([x, y, z], device=n.device), dim=0)).clamp(0)
        cle, contre = lum(-.5, .65, .6), lum(.8, .1, .35)
        reflet = lum(-.25, .35, .9) ** 24
        teinte = torch.tensor([.80, .74, .68], device=n.device)
        im = teinte * (.10 + .78 * cle + .22 * contre)[..., None] + .10 * reflet[..., None]
        m = (masque.to(im) > .5).float()[..., None]
        return ((im.clamp(0, 1) ** .85) * m + .16 * (1 - m),)


class AtelierDecouperPlanche:
    DESCRIPTION = ("Découpe une seule image avec 6 personnages (face, profil, dos en gris, et les 3 mêmes en couleur). La disposition est libre : "
                   "le gris, la couleur et le profil sont reconnus tout seuls. La face doit venir avant le dos.")
    CATEGORY = "3d/Atelier"
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE",) * 7
    RETURN_NAMES = ("gris face", "gris profil", "gris dos", "couleur face", "couleur profil", "couleur dos", "aperçu")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"planche": ("IMAGE",)}}

    def run(self, planche):
        from .planche import decouper
        v = [torch.from_numpy(x).float()[None] for x in decouper(planche[0, ..., :3].float().cpu().numpy())]
        return (*v, torch.cat([torch.cat(v[:3], 2), torch.cat(v[3:], 2)], 1))


class Pixal3DPreparerVues:
    DESCRIPTION = ("Détoure 1 à 4 vues d'un même objet et les met toutes à la même échelle, comme Pixal3D l'attend. "
                   "Seule la vue de face est obligatoire.")
    CATEGORY = "3d/Pixal3D"
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE",) * 5
    RETURN_NAMES = ("front", "left", "back", "right", "aperçu")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"bg_removal_model": ("BACKGROUND_REMOVAL",), "face": ("IMAGE",)},
            "optional": {
                "profil_vers_gauche": ("IMAGE", {"tooltip": "Vue de côté où l'objet regarde vers la GAUCHE de l'image."}),
                "dos": ("IMAGE", {"tooltip": "Vue de derrière."}),
                "profil_vers_droite": ("IMAGE", {"tooltip": "Vue de côté où l'objet regarde vers la DROITE de l'image."}),
            },
        }

    def run(self, bg_removal_model, face, profil_vers_gauche=None, dos=None, profil_vers_droite=None):
        names = ("face", "profil vers la gauche", "dos", "profil vers la droite")
        cut = []
        for name, img in zip(names, (face, profil_vers_gauche, dos, profil_vers_droite)):
            if img is None:
                cut.append(None)
                continue
            img = img[:1, ..., :3]
            mask = bg_removal_model.encode_image(img)[0].float().cpu().clamp(0, 1)
            ys, xs = torch.where(mask > 0.5)
            if ys.numel() < 64:
                raise ValueError(f"Aucun objet trouvé sur la vue « {name} ».")
            box = (int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1)
            cut.append((img[0].float().cpu() * mask[..., None], box))
        # Seen from any side the object keeps its height, so height sets the common scale.
        # The frame is 1.1 x the largest extent over all views.
        extent = max(max(1.0, (b[3] - b[2]) / (b[1] - b[0])) for _, b in filter(None, cut))
        out = [None if c is None else self.frame(*c, extent) for c in cut]
        sheet = torch.cat([v for v in out if v is not None], dim=2)
        return (*out, sheet)

    @staticmethod
    def frame(img, box, extent, size=1024):
        y0, y1, x0, x1 = box
        side = math.ceil(1.1 * extent * (y1 - y0))
        top, left = round((y0 + y1 - side) / 2), round((x0 + x1 - side) / 2)
        canvas = torch.zeros((side, side, 3))
        sy, sx = max(top, 0), max(left, 0)
        ey, ex = min(top + side, img.shape[0]), min(left + side, img.shape[1])
        canvas[sy - top:ey - top, sx - left:ex - left] = img[sy:ey, sx:ex]
        out = comfy.utils.common_upscale(canvas.permute(2, 0, 1)[None], size, size, "lanczos", "disabled")
        return out.permute(0, 2, 3, 1).clamp(0, 1)


NODE_CLASS_MAPPINGS = {
    "AtelierDecouperPlanche": AtelierDecouperPlanche,
    "Pixal3DPreparerVues": Pixal3DPreparerVues,
    "AtelierCalerPhotos": AtelierCalerPhotos,
    "AtelierPeindreForme": AtelierPeindreForme,
    "AtelierArgile": AtelierArgile,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "AtelierDecouperPlanche": "SixView | Split sheet",
    "Pixal3DPreparerVues": "SixView | Prepare views",
    "AtelierCalerPhotos": "SixView | Align references",
    "AtelierPeindreForme": "SixView | Paint mesh",
    "AtelierArgile": "SixView | Clay preview"
}
