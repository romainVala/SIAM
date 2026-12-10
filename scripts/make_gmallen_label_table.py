"""
Build the label table of the regrouped map (All_lab_*) when the GM sub-regions come from GM_allen
(--regroup_regions with -r ...,GM_allen,... and without GM_AssN) :
    SIAMpred/labels/vascular_GMallen_All_label_remaps.csv
    SIAMpred/labels/vascular_GMallen_All_label_remaps_colormap1.ctbl

vascular_All_label_remaps.csv has the GM of AssemblyNet (GM_AssN, labels 39-138). The other region models
(CSF, WM, Cereb, deep_nuclei, Thal, Head, Skull, Lesion) all use the vascular label names, so the new table is
vascular_All_label_remaps.csv with its cortical GM rows (tissueRegion_Name == GM) replaced by the GM rows of
allen_All_label_remaps.csv. The allen GM labels are added after the last vascular label (368 ...) so that all
the other labels keep the same value in both tables. Hippocampus / amygdala (predicted by both GM models) have
the same names in both tables : they keep their vascular label.
Columns (vascular ones) of the allen GM rows : copied from a vascular GM row of the same side, except
label, Name, label_RL, label_RL_Name (new values) and Lobes, Lobes_Name (from the Region column of the allen csv).
Colors : allen colors for the allen GM labels, vascular colors for the others.

    python scripts/make_gmallen_label_table.py
"""
import csv
import os

LABEL_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', 'SIAMpred', 'labels')
VASC, ALLEN, OUT = 'vascular_All_label_remaps', 'allen_All_label_remaps', 'vascular_GMallen_All_label_remaps'
CTBL_SUFFIX = '_colormap1.ctbl'


def read_csv(name):
    with open(os.path.join(LABEL_DIR, name + '.csv'), newline='') as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def read_ctbl(name):
    with open(os.path.join(LABEL_DIR, name + CTBL_SUFFIX)) as f:
        return {p[1]: p[2:6] for p in (line.split() for line in f) if p and not p[0].startswith('#')}


def main():
    fields, vrows = read_csv(VASC)
    _, arows = read_csv(ALLEN)
    vcol, acol = read_ctbl(VASC), read_ctbl(ALLEN)

    lobe_val = {r['Lobes_Name']: r['Lobes'] for r in vrows if r['Lobes_Name']}
    template = {r['RightLeft_Name']: r for r in vrows if r['tissueRegion_Name'] == 'GM'}  # Right / Left GM row
    rows = [r for r in vrows if r['tissueRegion_Name'] != 'GM']
    names = {r['Name'] for r in rows}

    next_label = max(int(r['label']) for r in vrows) + 1
    next_rl = max(int(r['label_RL']) for r in vrows) + 1
    rl_of = {}  # name without side -> label_RL
    colors = {r['Name']: vcol[r['Name']] for r in rows}
    for a in sorted((r for r in arows if r['tissueRegion_Name'] == 'GM'), key=lambda r: int(r['label'])):
        if a['Name'] in names:
            raise ValueError(f"allen GM label {a['Name']} already in {VASC}")
        row = dict(template[a['RightLeft_Name']])
        short = a['Name'][2:]
        if short not in rl_of:
            rl_of[short], next_rl = next_rl, next_rl + 1
        row.update(label=str(next_label), Name=a['Name'], label_RL=str(rl_of[short]), label_RL_Name=short,
                   Lobes=lobe_val[a['Region']], Lobes_Name=a['Region'])
        colors[a['Name']] = acol[a['Name']]
        rows.append(row)
        next_label += 1

    with open(os.path.join(LABEL_DIR, OUT + '.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(LABEL_DIR, OUT + CTBL_SUFFIX), 'w') as f:
        for r in rows:
            f.write(f"{r['label']} {r['Name']} {' '.join(colors[r['Name']])}\n")
    print(f'{len(rows)} labels written in {OUT}.csv (allen GM labels up to {next_label - 1})')


if __name__ == '__main__':
    main()
