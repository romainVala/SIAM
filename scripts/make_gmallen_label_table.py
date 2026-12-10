"""
Build the label table of the regrouped map (All_lab_*) when the GM sub-regions come from GM_allen
(--regroup_regions with -r ...,GM_allen,... and without GM_AssN) :
    SIAMpred/labels/allen_regroup_label_remaps.csv
    SIAMpred/labels/allen_regroup_label_remaps_colormap1.ctbl

The labels are those of allen_All_label_remaps.csv (continuous labels 1-299, GM of GM_allen included) : the
labels of the other regions are then not the same as in vascular_All_label_remaps.csv (GM_AssN version).
The other region models (CSF, WM, Cereb, deep_nuclei, Thal, Head, Skull) use the vascular label names :
  - names with an other name in the allen csv (RENAMED : RU, SN, STN) : the allen row is renamed to the
    vascular name (name predicted by the model), the allen label is kept
  - names not in the allen csv (choroid plexus, cerebellum lobules, Skull, Head, hypophysis ...) : added after
    the last allen label (300 ...), in the vascular label order, colors of the vascular table
The allen placeholder rows (not_there, not_there2, labels 400 401) are removed.
Columns of the added rows : the *_Name columns are copied from the vascular csv, the code columns are the allen
code of that name (empty if the name is not in the allen csv), Region = vascular Lobes_Name or tissueRegion_Name.

    python scripts/make_gmallen_label_table.py
"""
import csv
import os

LABEL_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', 'SIAMpred', 'labels')
VASC, ALLEN, OUT = 'vascular_All_label_remaps', 'allen_All_label_remaps', 'allen_regroup_label_remaps'
CTBL_SUFFIX = '_colormap1.ctbl'
PLACEHOLDERS = ('not_there', 'not_there2')
RENAMED = {'red_nucleus': 'RU', 'substantia_nigra': 'SN', 'subthalamic_nucleus': 'STN'}  # allen -> vascular
# vascular region models predicting labels that are in the regrouped map (GM : GM_allen, Lesion : fixed values)
OTHER_REGIONS = ('CSF', 'WM', 'Cereb', 'Thal', 'RU', 'SN', 'STN', 'Skull', 'Head', 'Hippo', 'Amyg', 'Caud', 'Put',
                 'ACC', 'Claus', 'Stri', 'Pal', 'Cereb_nu', 'colliculus')


def read_csv(name):
    with open(os.path.join(LABEL_DIR, name + '.csv'), newline='') as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def read_ctbl(name):
    with open(os.path.join(LABEL_DIR, name + CTBL_SUFFIX)) as f:
        return {p[1]: p[2:6] for p in (line.split() for line in f) if p and not p[0].startswith('#')}


def main():
    fields, arows = read_csv(ALLEN)
    _, vrows = read_csv(VASC)
    acol, vcol = read_ctbl(ALLEN), read_ctbl(VASC)

    rows, colors = [], {}
    for a in arows:
        if a['Name'] in PLACEHOLDERS:
            continue
        a = dict(a)
        color = acol[a['Name']]
        side, short = (a['Name'][:2], a['Name'][2:]) if a['Name'][:2] in ('L_', 'R_') else ('', a['Name'])
        if short in RENAMED:
            a['Name'] = side + RENAMED[short]
        colors[a['Name']] = color
        rows.append(a)
    names = {r['Name'] for r in rows}

    # allen code of a name, per code column (ex tissueRegion_Name Cereb -> tissueRegion 3)
    code_cols = [c for c in fields if c + '_Name' in fields]
    code_of = {c: {r[c + '_Name']: r[c] for r in rows} for c in code_cols}

    next_label = max(int(r['label']) for r in rows) + 1
    for v in vrows:
        if v['Name'] in names or v['tissueRegion_Name'] not in OTHER_REGIONS:
            continue
        row = {c: '' for c in fields}
        for c in fields:
            if c.endswith('_Name') and c in v:
                row[c] = v[c]
        for c in code_cols:
            row[c] = code_of[c].get(row[c + '_Name'], '')
        row.update(Name=v['Name'], label=str(next_label), Region=v['Lobes_Name'] if v['Lobes_Name'] not in ('', 'background') else v['tissueRegion_Name'],
                   Stratified_Tissue_Region=v['Stratified_Tissue_Region'])
        colors[v['Name']] = vcol[v['Name']]
        rows.append(row)
        next_label += 1

    with open(os.path.join(LABEL_DIR, OUT + '.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(LABEL_DIR, OUT + CTBL_SUFFIX), 'w') as f:
        for r in rows:
            f.write(f"{r['label']} {r['Name']} {' '.join(colors[r['Name']])}\n")
    print(f'{len(rows)} labels written in {OUT}.csv (labels up to {next_label - 1})')


if __name__ == '__main__':
    main()
