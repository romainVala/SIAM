# Copy of synthgen/video/region_colors.py (colors of the synthgen videos), used by make_slicer_ctbl.py.
# Keep in sync with synthgen/video : copy the new version here and rerun scripts/make_slicer_ctbl.py

"""Couleurs des sous-regions pour les videos d'explosion (pastel).

region_group(tissue, region) -> (groupe, rgb_base, mode)
  mode 'shade' : nuances claires / sombres autour de rgb_base au sein du groupe (attribution
                 gloutonne pour que des voisins aient des nuances eloignees) ;
  mode 'fixed' : couleur imposee (ex. gradient des lobules du cervelet, labels "flashy").
Les noms de region sont ceux du CSV sans le prefixe R_/L_.
"""
import colorsys


def pastel(rgb, k=0.35):
    """melange vers le blanc."""
    return tuple(c + (1 - c) * k for c in rgb)


def fs(r, g, b, k=0.25):
    return pastel((r / 255, g / 255, b / 255), k)


FLASHY = [(1.0, 0.1, 0.8), (0.1, 1.0, 0.3), (1.0, 0.55, 0.0), (0.0, 0.9, 1.0),
          (1.0, 1.0, 0.1), (0.6, 0.2, 1.0), (1.0, 0.15, 0.15)]

# ---------------------------------------------------------------- GM : lobes --
LOBES = {
    'frontal': (fs(100, 150, 230), ['anterior_orbital_gyrus', 'frontal_operculum', 'frontal_pole',
        'gyrus_rectus', 'lateral_orbital_gyrus', 'medial_frontal_cortex', 'middle_frontal_gyrus',
        'medial_orbital_gyrus', 'opercular_inf_frontal_gyrus', 'orbital_inf_frontal_gyrus',
        'posterior_orbital_gyrus', 'precentral_gyrus', 'precentral_gyrus_medial_segment',
        'sup_frontal_gyrus', 'sup_frontal_gyrus_medial_segment', 'supplementary_motor_cortex',
        'triangular_inf_frontal_gyrus', 'subcallosal_area', 'central_operculum']),
    'parietal': (fs(240, 210, 80), ['angular_gyrus', 'postcentral_gyrus',
        'postcentral_gyrus_medial_segment', 'precuneus', 'supramarginal_gyrus',
        'sup_parietal_lobule', 'parietal_operculum']),
    'temporal': (fs(110, 200, 110), ['inf_temporal_gyrus', 'middle_temporal_gyrus',
        'sup_temporal_gyrus', 'temporal_pole', 'transverse_temporal_gyrus', 'planum_polare',
        'planum_temporale', 'fusiform_gyrus']),
    'occipital': (fs(230, 100, 110), ['calcarine_cortex', 'cuneus', 'inf_occipital_gyrus',
        'lingual_gyrus', 'middle_occipital_gyrus', 'occipital_pole', 'occipital_fusiform_gyrus',
        'sup_occipital_gyrus']),
    'limbic': (fs(170, 120, 220), ['anterior_cingulate_gyrus', 'middle_cingulate_gyrus',
        'posterior_cingulate_gyrus', 'entorhinal_area', 'parahippocampal_gyrus', 'basal_Forebrain']),
    'insula': (fs(245, 150, 70), ['anterior_insula', 'posterior_insula']),
}


LOBE_OF = {}  # region GM (sans L_) -> lobe / hippo / amygdala, lu dans la table SIAM


def lobes_from_csv(path=None):
    """Repartition des regions GM en lobes lue dans la table SIAM a jour (colonne Lobes_Name),
    a la place des listes ci-dessus (couleurs conservees). insular -> insula ; hippo / Amyg geres a part."""
    import csv, os
    path = path or os.environ.get('SIAM_LABELS_CSV',
                                  os.path.expanduser('~/SIAM/SIAMpred/vascular_All_label_remaps.csv'))
    if not os.path.exists(path):
        return False
    lob = {k: [] for k in LOBES}
    LOBE_OF.clear()
    for r in csv.DictReader(open(path)):
        if r.get('targetReg_Name') != 'GM' or not r['Name'].startswith('L_'):
            continue
        col = 'Lobes_Name' if 'Lobes_Name' in r else 'Region'  # table vascular / table allen
        lb = r[col][2:].lower()
        lb = {'insular': 'insula', 'amyg': 'amygdala'}.get(lb, lb)
        LOBE_OF[r['Name'][2:]] = lb
        if lb in lob:
            lob[lb].append(r['Name'][2:])
    for k in LOBES:
        if lob[k]:
            LOBES[k] = (LOBES[k][0], lob[k])
    return True


LOBES_FROM_CSV = lobes_from_csv()

HIPPO = fs(220, 216, 20)     # FreeSurfer Hippocampus
AMYG = fs(103, 255, 255)     # FreeSurfer Amygdala

# ----------------------------------------------------- noyaux gris (FreeSurfer) --
DEEP = {
    'caudate': (fs(122, 186, 220), ['head_of_caudate', 'body_of_caudate', 'tail_of_caudate']),
    'putamen': (fs(236, 13, 176, 0.45), ['putamen', 'posteroventral_putamen']),
    'pallidum': (fs(12, 48, 255, 0.45), ['external_segment_of_globus_pallidus',
                                         'internal_segment_of_globus_pallidus']),
    'accumbens': (fs(255, 165, 0), ['nucleus_accumbens']),
}
DEEP_NEW = ['claustrum', 'basal_forebrain', 'septal_nuclei', 'bed_nucleus_of_stria_terminalis',
            'RU', 'SN', 'STN']   # pas dans volBrain / SIAM modele 3 (Caud Put Pal Accu) -> groupe vert
DEEP_NEW_RGB = (0.45, 0.78, 0.42)
STN_RU_SN = {'STN': (0.98, 0.48, 0.38), 'RU': (0.86, 0.16, 0.20), 'SN': (0.58, 0.10, 0.22)}  # variantes de rouge

# ------------------------------------------------------------ cervelet ----------
CEREB_ORDER = ['Lobules_I-II', 'Lobule_III', 'Lobule_IV', 'Lobule_V', 'Lobule_VI', 'Crus_I',
               'Crus_II', 'Lobule_VIIB', 'Lobule_VIIIA', 'Lobule_VIIIB', 'Lobule_IX', 'Lobule_X']

# -------------------------------------------------------------------- crane -----
SKULL = {   # regions bien separees : vert / bleu / jaune, muqueuse rose
    'Skull': (0.55, 0.80, 0.50), 'Skull_diploe': (0.95, 0.85, 0.40),
    'maxilar_inf': (0.50, 0.68, 0.92), 'maxilar_inf_diploe': (0.95, 0.74, 0.38),
    'nose_Skull': (0.42, 0.78, 0.72), 'nose_Skull_diploe': (0.80, 0.88, 0.40),
    'nose_mucose': (0.95, 0.58, 0.70), 'ears_skull': (0.72, 0.94, 0.28),
    'Vertebra': (0.64, 0.55, 0.90), 'Vertebra_diploe': (0.92, 0.80, 0.34),
    'Eye_ball': (0.62, 0.86, 1.00), 'nerve_II_optic': (1.00, 0.88, 0.32),
}

# ---------------------------------------------------------- WM : groupes spatiaux
WM = {
    'tronc': ((0.66, 0.46, 0.30), ['white_matter_of_hindbrain', 'basilar_part_of_pons',
        'pontine_tegmentum', 'pyramidal_part_of_medulla_oblongata',
        'tegmentum_of_medulla_oblongata', 'inferior_olive']),
    'cereb': ((0.96, 0.62, 0.30), ['inferior_cerebellar_peduncle', 'middle_cerebellar_peduncle',
        'superior_cerebellar_peduncle_brachium_conjunctivum']),
    # haut du tronc / region sous-thalamique : 3 sous-groupes de teintes distinctes
    'mesencephale': ((0.80, 0.60, 0.26), ['midbrain_tegmentum', 'cerebral_peduncle_crus_cerebri',
        'superior_colliculus', 'inferior_colliculus', 'pretectal_region']),
    'hypothalamus': ((0.96, 0.50, 0.28), ['hypothalamus', 'preoptic_region_of_HTH',
        'supraoptic_region_of_HTH', 'tuberal_region_of_HTH', 'mammillary_region_of_HTH', 'hypophysis']),
    'epithalamus': ((0.98, 0.78, 0.18), ['pineal_body', 'dorsal_lateral_geniculate_nucleus']),
    'fibres': ((0.98, 0.90, 0.55), ['corpus_callosum', 'fornix', 'anterior_commissure',
        'optic_radiation', 'Brain_optical_track', 'WM']),
}


# ------------------------------------------------- CSF : ventricules bleu -> CSF bleu-rouge
CSF = {
    'lateral': ((0.45, 0.62, 0.96), ['anterior_horn_of_lateral_ventricle', 'body_of_lateral_ventricle',
        'atrium_of_lateral_ventricle', 'posterior_horn_of_lateral_ventricle',
        'inferior_horn_of_lateral_ventricle']),
    'median': ((0.52, 0.50, 0.94), ['third_ventricle', 'cerebral_aqueduct', 'fourth_ventricle']),
    'choroid': ((0.96, 0.58, 0.66), ['choroid_anterior_horn_of_lateral_ventricle',
        'choroid_body_of_lateral_ventricle', 'choroid_atrium_of_lateral_ventricle']),
    'csf': ((0.74, 0.52, 0.86), ['CSF']),
    'dura': ((0.76, 0.72, 0.86), ['Dura']),
    'vessels': ((0.86, 0.16, 0.16), ['vascular_brain']),
}
HEAD = {
    'skin_epidermis': (0.90, 0.72, 0.62), 'FAT_SKIN': (0.98, 0.88, 0.55),
    'Muscles_Superior': (0.80, 0.40, 0.38), 'vascular_head': (0.86, 0.16, 0.16),
    'Eye_muscle': (0.88, 0.48, 0.46), 'Eye_Fat': (0.98, 0.84, 0.48), 'head_gland': (0.80, 0.60, 0.86),
    'BodyOther': (0.72, 0.72, 0.72), 'BodyFat': (0.95, 0.80, 0.48), 'CSF_head': (0.74, 0.52, 0.86),
    'Dura_head': (0.76, 0.72, 0.86), 'WM_head': (0.97, 0.93, 0.72),
}
THAL_IN, THAL_OUT = (0.62, 0.86, 0.58), (0.16, 0.46, 0.22)  # gradient centre clair -> exterieur fonce


def region_group(tissue, region, default_rgb):
    r = region[2:] if region[:2] in ('L_', 'R_') else region
    if tissue == 'GM' and r in LOBE_OF:  # table SIAM chargee : lobe donne par la table
        g = LOBE_OF[r]
        rgb = HIPPO if g == 'hippo' else AMYG if g == 'amygdala' else LOBES.get(g, (default_rgb,))[0]
        return g, rgb, 'shade'
    if tissue in ('GM', 'deep_nuclei'):
        if 'hippocampus' in r:
            return 'hippo', HIPPO, 'shade'
        if 'amygd' in r or r.endswith('_nucleus') or 'nuclear_group' in r or 'cortical_nucleus' in r:
            return 'amygdala', AMYG, 'shade'
    if tissue == 'GM':
        for lobe, (rgb, names) in LOBES.items():
            if r in names:
                return lobe, rgb, 'shade'
    if tissue == 'deep_nuclei':
        if r in STN_RU_SN:  # couleurs distinctes
            return 'stn_ru_sn', STN_RU_SN[r], 'fixed'
        for g, (rgb, names) in DEEP.items():
            if r in names:
                return g, rgb, 'shade'
        if r in DEEP_NEW:
            return 'non_volbrain', DEEP_NEW_RGB, 'shade'
    if tissue == 'Cereb':
        if r in CEREB_ORDER:
            t = CEREB_ORDER.index(r) / (len(CEREB_ORDER) - 1)
            return r, colorsys.hsv_to_rgb(0.0 + 0.78 * t, 0.55, 0.86), 'fixed'
        return 'cereb_nuclei', FLASHY[0], 'fixed'
    if r in ('Eye_ball', 'nerve_II_optic'):  # yeux : memes couleurs dans crane et WM
        return r, SKULL[r], 'fixed'
    if tissue == 'Head' and r in HEAD:
        return r, HEAD[r], 'fixed'
    if r in ('ears_air', 'nose_Air'):
        return r, (0.74, 0.92, 0.98), 'fixed'
    if tissue == 'Skull':
        if r in SKULL:
            return r, SKULL[r], 'fixed'
    if tissue == 'WM':
        for g, (rgb, names) in WM.items():
            if r in names:
                return g, rgb, 'shade'
    if tissue == 'CSF':
        for g, (rgb, names) in CSF.items():
            if r in names:
                return g, rgb, 'shade'
    if tissue == 'Thal':
        return 'thal', THAL_OUT, 'radial'
    return 'other', default_rgb, 'shade'


def shades(rgb, n, spread=0.09, hue_jit=0.02, lmax=0.74, lmin=0.35):
    """n nuances pastel autour de rgb : luminosite +/- spread, legere variation de teinte."""
    h, l, s = colorsys.rgb_to_hls(*rgb)
    out = []
    for j in range(n):
        t = j / max(n - 1, 1) - 0.5
        li = min(lmax, max(lmin, l + 2 * spread * t))
        out.append(colorsys.hls_to_rgb((h + hue_jit * ((j % 3) - 1)) % 1.0, li, min(1.0, s)))
    return out


GROUP_NAMES = {'thal': 'thalamus', 'hippo': 'hippocampus', 'amygdala': 'amygdala', 'caudate': 'caudate',
               'putamen': 'putamen', 'pallidum': 'pallidum', 'accumbens': 'accumbens',
               'non_volbrain': 'other nuclei', 'stn_ru_sn': 'STN / RU / SN'}


def assign_colors(tissues, regions, cs, w, base, shell=None, n_shades=8, spread=0.09, hue_jit=0.02):
    """Couleur de chaque region (meme logique que video_explode) : groupe -> 'fixed' / 'radial' /
    'shade' (nuances attribuees glouton, voisins du meme groupe eloignes). tissues = tissu d'origine
    de chaque region. Renvoie (couleurs, groupes)."""
    import numpy as np
    n = len(regions)
    shell = np.zeros(n, bool) if shell is None else np.asarray(shell)
    groups = []
    for ti, r in zip(tissues, regions):
        g = region_group(ti, r, base)
        groups.append(g)
    cols, shade_idx = {}, {}
    D = np.linalg.norm(cs[:, None] - cs[None], axis=2)
    for i in np.argsort(-np.asarray(w)):
        g, rgb, mode = groups[i]
        if shell[i]:
            cols[i] = rgb if g != 'other' else base
        elif mode == 'fixed':
            cols[i] = rgb
        elif mode == 'radial':
            idx = [j for j in range(n) if groups[j][0] == g and not shell[j]]
            cg = (cs[idx] * np.asarray(w)[idx, None]).sum(0) / np.asarray(w)[idx].sum()
            dmax = max(np.linalg.norm(cs[j] - cg) for j in idx) or 1.0
            tt = float(np.linalg.norm(cs[i] - cg) / dmax) ** 0.8
            cols[i] = tuple((1 - tt) * x + tt * y for x, y in zip(THAL_IN, THAL_OUT))
        else:
            pal = shades(rgb, n_shades, spread=spread, hue_jit=hue_jit, lmax=0.74 + max(0, spread - 0.09))
            same = [j for j in np.argsort(D[i])[1:] if groups[j][0] == g][:5]
            neigh = [shade_idx[j] for j in same if j in shade_idx]
            best, best_score = 0, -1
            for j in range(n_shades):
                score = min([abs(j - k) for k in neigh], default=n_shades) + 0.01 * ((j * 7 + i) % n_shades)
                if score > best_score:
                    best, best_score = j, score
            shade_idx[i] = best
            cols[i] = pal[best]
    return [cols[i] for i in range(n)], [g[0] for g in groups]


def spread_colors(rgb, cs, w, hue_span=0.36, seed_order=None):
    """Couleurs distinctes autour d'une teinte (planches de doc, un seul groupe affiche) : n teintes
    sur +/- hue_span/2, luminosite alternee ; attribution gloutonne pour eloigner les voisins."""
    import numpy as np
    n = len(cs)
    h, l, s = colorsys.rgb_to_hls(*rgb)
    pal = [colorsys.hls_to_rgb((h + hue_span * (k / max(n - 1, 1) - 0.5)) % 1.0,
                               0.55 + 0.14 * (k % 2), 0.45) for k in range(n)]
    D = np.linalg.norm(cs[:, None] - cs[None], axis=2)
    used, idx = set(), {}
    for i in np.argsort(-np.asarray(w)):
        neigh = [idx[j] for j in np.argsort(D[i])[1:6] if j in idx]
        best = max((k for k in range(n) if k not in used),
                   key=lambda k: min([abs(k - m) for m in neigh], default=n))
        used.add(best); idx[i] = best
    return [pal[idx[i]] for i in range(n)]
