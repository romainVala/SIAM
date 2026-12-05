"""Generate the Slicer color tables (.ctbl) shipped next to the label csv files in SIAMpred/.

    python scripts/make_slicer_ctbl.py

The .ctbl files are committed in the code (used by the --slicer_scene option), this script only needs to be
rerun when a csv file or the colors below change. Written files (in SIAMpred/) :
    vascular_All_label_remaps.ctbl : labels of the regrouped map All_lab_* (label / Name of vascular_All csv)
    allen_All_label_remaps.ctbl    : labels of the Allen csv (GM_allen region names)
    vascular_Lobes.ctbl            : lobe maps Lobes_GMAllen_* / Lobes_GMAssN_* (Lobes / Lobes_Name of vascular_All)
    tissue_V04.ctbl                : tissue labels of model 4 (dataset.json of the tissue model)

Slicer color table format : one line per label "value name R G B A" (0-255), names without spaces.

Colors : one base color per tissue (TISSUE_COLORS) ; the labels of a tissue group (tissueRegion_Name column)
get shades around this base color (hue / lightness variation), so that a region stays recognisable in the
regrouped map while its sub-regions can be told apart.
"""
import colorsys
import os

import pandas as pd

CODE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'SIAMpred')

# base color (R, G, B 0-255) of each tissue group (tissueRegion_Name / targetReg_Name / tissue model names)
TISSUE_COLORS = {
    'background': (0, 0, 0),
    'GM': (205, 62, 78),
    'WM': (245, 245, 220),
    'CSF': (60, 110, 200),
    'Thal': (0, 118, 14),
    'deep_nuclei': (122, 186, 220),
    'Cereb': (230, 148, 34),
    'Cereb_nu': (200, 120, 20),
    'Skull': (200, 200, 170),
    'Head': (205, 160, 120),
    'Amyg': (103, 255, 255),
    'Hippo': (220, 216, 20),
    'Caud': (122, 186, 220),
    'Stri': (100, 160, 220),
    'Put': (236, 13, 176),
    'Pal': (12, 48, 255),
    'ACC': (255, 165, 0),
    'Claus': (150, 100, 200),
    'RU': (180, 30, 30),
    'SN': (60, 30, 30),
    'STN': (120, 80, 160),
    'colliculus': (170, 120, 60),
    'Lesion': (255, 0, 0),
    'lesion': (255, 0, 0),
}
LESION_COLOR = (255, 0, 0)
DEFAULT_COLOR = (128, 128, 128)

# model 4 tissue model labels (dataset.json of Dataset782 cascade_fullres) + Lesion model
TISSUE_V04 = {'background': 0, 'GM': 1, 'Thal': 2, 'deep_nuclei': 3, 'WM': 4, 'Cereb': 5, 'CSF': 6, 'Skull': 7,
              'Head': 8}

# lobes : one hue per lobe, the left side is darker
LOBE_COLORS = {
    'frontal': (220, 60, 60), 'temporal': (60, 160, 60), 'parietal': (60, 100, 220), 'occipital': (230, 200, 40),
    'limbic': (200, 80, 200), 'insular': (40, 200, 200), 'hippo': (220, 216, 20), 'Amyg': (103, 255, 255),
}


def tissue_color(group):
    if group in TISSUE_COLORS:
        return TISSUE_COLORS[group]
    if 'Lesion' in group or 'Tumor' in group or 'Edema' in group:
        return LESION_COLOR
    return DEFAULT_COLOR


def shade(rgb, k, n):
    """k-th shade (0 <= k < n) around the base color rgb : hue +-0.06, lightness +-0.18"""
    if n <= 1:
        return rgb
    h, l, s = colorsys.rgb_to_hls(*[c / 255 for c in rgb])
    # golden ratio sequence in [-0.5 0.5] : neighbours (often R / L of the same structure) look different
    t = ((k * 0.618034) % 1) - 0.5
    u = ((k * 0.381966 + 0.25) % 1) - 0.5
    h = (h + 0.12 * t) % 1
    l = min(max(l + 0.36 * u, 0.15), 0.92)
    s = min(max(s, 0.35), 1)
    return tuple(int(round(c * 255)) for c in colorsys.hls_to_rgb(h, l, s))


def ctbl_name(name):
    return str(name).strip().replace(' ', '_')


def write_ctbl(entries, path):
    """entries : list of (value, name, (R, G, B)) ; background (0) written fully transparent"""
    with open(path, 'w') as f:
        for value, name, (r, g, b) in sorted(entries, key=lambda e: e[0]):
            alpha = 0 if value == 0 else 255
            f.write(f'{int(value)} {ctbl_name(name)} {r} {g} {b} {alpha}\n')
    print(f'written {path} ({len(entries)} labels)')


def labels_with_group_shades(df, value_col, name_col, group_col):
    entries = []
    for group, dfg in df.groupby(group_col, sort=False):
        base = tissue_color(group)
        dfg = dfg.sort_values(value_col)
        for k, (_, row) in enumerate(dfg.iterrows()):
            color = (0, 0, 0) if row[value_col] == 0 else shade(base, k, len(dfg))
            entries.append((int(row[value_col]), row[name_col], color))
    return entries


def main():
    dfv = pd.read_csv(os.path.join(CODE_DIR, 'vascular_All_label_remaps.csv'))
    dfa = pd.read_csv(os.path.join(CODE_DIR, 'allen_All_label_remaps.csv'))

    write_ctbl(labels_with_group_shades(dfv, 'label', 'Name', 'tissueRegion_Name'),
               os.path.join(CODE_DIR, 'vascular_All_label_remaps.ctbl'))
    write_ctbl(labels_with_group_shades(dfa, 'label', 'Name', 'tissueRegion_Name'),
               os.path.join(CODE_DIR, 'allen_All_label_remaps.ctbl'))

    lobes = dfv[['Lobes', 'Lobes_Name']].dropna().drop_duplicates().sort_values('Lobes')
    entries = []
    for _, row in lobes.iterrows():
        name = row.Lobes_Name
        if row.Lobes == 0:
            entries.append((0, name, (0, 0, 0)))
            continue
        side, lobe = name.split('_', 1)
        rgb = LOBE_COLORS.get(lobe, DEFAULT_COLOR)
        if side == 'L':
            rgb = tuple(int(c * 0.7) for c in rgb)
        entries.append((int(row.Lobes), name, rgb))
    write_ctbl(entries, os.path.join(CODE_DIR, 'vascular_Lobes.ctbl'))

    write_ctbl([(v, n, tissue_color(n)) for n, v in TISSUE_V04.items()],
               os.path.join(CODE_DIR, 'tissue_V04.ctbl'))


if __name__ == '__main__':
    main()
