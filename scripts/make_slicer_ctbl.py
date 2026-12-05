"""Generate the Slicer color tables (.ctbl) shipped next to the label csv files in SIAMpred/.

    python scripts/make_slicer_ctbl.py

The .ctbl files are committed in the code (used by the --slicer_scene option), this script only needs to be
rerun when a csv file or the colors change. Written files (in SIAMpred/) :
    vascular_All_label_remaps.ctbl : labels of the regrouped map All_lab_* (label / Name of vascular_All csv)
    allen_All_label_remaps.ctbl    : labels of the Allen csv (GM_allen region names)
    vascular_Lobes.ctbl            : lobe maps Lobes_GMAllen_* / Lobes_GMAssN_* (Lobes / Lobes_Name of vascular_All)
    tissue_V04.ctbl                : tissue labels of model 4 (dataset.json of the tissue model)

Slicer color table format : one line per label "value name R G B A" (0-255), names without spaces.

Colors : the ones of the synthgen videos (synthgen/video, copied in video_region_colors.py) :
    - tissues : COLORS of synthgen/video/blender_common.py (TISSUE_COLORS below)
    - sub-regions : region_group(tissue, region) of video_region_colors.py, the tissue being the
      targetReg_Name column ; GM lobes read from the csv (Lobes_Name / Region column, lobes_from_csv)
      'fixed' groups keep their color ; 'shade' groups get the pastel shades of shades() ; the thalamus
      ('radial', centre light -> outside dark in the videos) gets the THAL_IN -> THAL_OUT gradient.
    In the videos the shades are given from the 3D position of the meshes (neighbours far apart) : no mesh here,
    so the shades are given in the label order of each group, R/L of a structure sharing the same color, and two
    consecutive structures of a group getting shades far apart.
"""
import colorsys
import os
import sys

import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.join(SCRIPT_DIR, '..', 'SIAMpred')
sys.path.insert(0, SCRIPT_DIR)
import video_region_colors as rc  # noqa: E402

# synthgen/video/blender_common.py COLORS, per SIAM tissue name
TISSUE_COLORS = {
    'GM': (0.80, 0.55, 0.55), 'WM': (0.97, 0.93, 0.72), 'CSF': (0.40, 0.85, 0.95), 'Thal': (0.30, 0.70, 0.40),
    'deep_nuclei': (0.35, 0.55, 0.90), 'Cereb': (0.85, 0.65, 0.35), 'Skull': (0.86, 0.91, 0.78),
    'Head': (0.85, 0.66, 0.55), 'Lesion': (1.0, 0.15, 0.15), 'lesion': (1.0, 0.15, 0.15),
}
DEFAULT_COLOR = (0.72, 0.72, 0.72)
N_SHADES = 8
SHADE_STEP = 3  # consecutive structures of a group : shades 0, 3, 6, 1, 4, 7, 2, 5 (far apart)

# model 4 tissue model labels (dataset.json of Dataset782 cascade_fullres)
TISSUE_V04 = {'background': 0, 'GM': 1, 'Thal': 2, 'deep_nuclei': 3, 'WM': 4, 'Cereb': 5, 'CSF': 6, 'Skull': 7,
              'Head': 8}


def to255(rgb):
    return tuple(int(round(min(max(c, 0), 1) * 255)) for c in rgb)


def ctbl_name(name):
    return str(name).strip().replace(' ', '_')


def write_ctbl(entries, path):
    """entries : list of (value, name, (r, g, b) in [0 1]) ; background (0) written black, fully transparent"""
    with open(path, 'w') as f:
        for value, name, rgb in sorted(entries, key=lambda e: e[0]):
            r, g, b = (0, 0, 0) if value == 0 else to255(rgb)
            f.write(f'{int(value)} {ctbl_name(name)} {r} {g} {b} {0 if value == 0 else 255}\n')
    print(f'written {os.path.normpath(path)} ({len(entries)} labels)')


def structure(name):
    return name[2:] if name[:2] in ('L_', 'R_') else name


def region_colors(df):
    """label -> color for a SIAM label csv (label, Name, targetReg_Name columns)"""
    df = df[df.label > 0].sort_values('label')
    groups = {}  # (tissue, group) -> [structure names in label order]
    info = []
    for _, row in df.iterrows():
        tissue = row.targetReg_Name
        group, rgb, mode = rc.region_group(tissue, row.Name, TISSUE_COLORS.get(tissue, DEFAULT_COLOR))
        key = (tissue, group)
        st = structure(row.Name)
        groups.setdefault(key, [])
        if st not in groups[key]:
            groups[key].append(st)
        info.append((int(row.label), row.Name, key, st, rgb, mode))

    entries = [(0, 'background', (0, 0, 0))]
    for value, name, key, st, rgb, mode in info:
        k, n = groups[key].index(st), len(groups[key])
        if mode == 'fixed':
            col = rgb
        elif mode == 'radial':
            t = k / max(n - 1, 1)
            col = tuple((1 - t) * a + t * b for a, b in zip(rc.THAL_IN, rc.THAL_OUT))
        else:
            col = rc.shades(rgb, N_SHADES)[(k * SHADE_STEP) % N_SHADES] if n > 1 else rgb
        entries.append((value, name, col))
    return entries


def lobe_colors(dfv):
    lobe_rgb = {'frontal': rc.LOBES['frontal'][0], 'parietal': rc.LOBES['parietal'][0],
                'temporal': rc.LOBES['temporal'][0], 'occipital': rc.LOBES['occipital'][0],
                'limbic': rc.LOBES['limbic'][0], 'insular': rc.LOBES['insula'][0],
                'hippo': rc.HIPPO, 'Amyg': rc.AMYG}
    lobes = dfv[['Lobes', 'Lobes_Name']].dropna().drop_duplicates().sort_values('Lobes')
    entries = []
    for _, row in lobes.iterrows():
        if row.Lobes == 0:
            entries.append((0, row.Lobes_Name, (0, 0, 0)))
            continue
        side, lobe = row.Lobes_Name.split('_', 1)
        rgb = lobe_rgb.get(lobe, DEFAULT_COLOR)
        if side == 'L':  # same color as the videos for R, a little darker for L (hemispheres told apart)
            h, l, s = colorsys.rgb_to_hls(*rgb)
            rgb = colorsys.hls_to_rgb(h, l * 0.8, s)
        entries.append((int(row.Lobes), row.Lobes_Name, rgb))
    return entries


def main():
    fv = os.path.join(CODE_DIR, 'vascular_All_label_remaps.csv')
    fa = os.path.join(CODE_DIR, 'allen_All_label_remaps.csv')
    dfv, dfa = pd.read_csv(fv), pd.read_csv(fa)

    rc.lobes_from_csv(fv)  # GM lobes of the vascular table (Lobes_Name)
    write_ctbl(region_colors(dfv), os.path.join(CODE_DIR, 'vascular_All_label_remaps.ctbl'))
    write_ctbl(lobe_colors(dfv), os.path.join(CODE_DIR, 'vascular_Lobes.ctbl'))
    rc.lobes_from_csv(fa)  # GM lobes of the Allen table (Region)
    write_ctbl(region_colors(dfa), os.path.join(CODE_DIR, 'allen_All_label_remaps.ctbl'))

    write_ctbl([(v, n, TISSUE_COLORS[n] if v else (0, 0, 0)) for n, v in TISSUE_V04.items()],
               os.path.join(CODE_DIR, 'tissue_V04.ctbl'))


if __name__ == '__main__':
    main()
