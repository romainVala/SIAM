"""3D Slicer scenes (.mrml) of the SIAM predictions (option --slicer_scene).

Two scenes per input file, in the sub-folder 'slicer_scene' of the output folder :
    <prediction name>.mrml             (with All_lab_AssN_* or All_lab_Allen_*, --regroup_regions) : the regrouped map
        input image (background) + All_lab_* as a segmentation (3D surfaces + outlines in the slice views)
        + the label maps All_lab_*, Lobes_GMAllen_*, Lobes_GMAssN_*
    <prediction name>_all_region.mrml  : the predictions themselves (not the merged values)
        input image + the tissue prediction and each sub-region prediction (cropped volumes pred_reg_*/) as
        segmentations, in folders of the Data module : <subject> > Regions > GM > reg_GM_allen, reg_GM_vascular ;
        Regions > WM > reg_WM_vascular ... (both GM parcellations in the same view)
    *.ctbl : the color tables used by the scenes
    segment_groups.json : lobe of each GM label (hierarchy level built by open_scene.py)
No image is written : the segmentations are read directly from the nifti predictions (names and colors from their
color table). The scenes refer to the nifti files with paths relative to the scene folder : keep the output folder
structure (and the input image location) when moving the results.
The colors come from the *_colormap1.ctbl files shipped in SIAMpred/labels/, looked up by label name.

3D surfaces : a segmentation read from a nifti only has its labelmap, Slicer computes the 3D surfaces on demand (button
"Show 3D" of the Segmentations module). The script slicer_scene/open_scene.py, written next to the scenes, loads a
scene and computes the surfaces of the visible segmentations, and of the others as soon as they are shown (eye of a
folder or segmentation in the Data module) :
    Slicer --python-script slicer_scene/open_scene.py slicer_scene/<name>_all_region.mrml
(opening the .mrml alone also works, without the 3D surfaces until "Show 3D")
"""
import hashlib
import json
import os
import shutil
from xml.sax.saxutils import quoteattr

CODE_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'labels')  # label tables (csv, ctbl)
SCENE_DIR_NAME = 'slicer_scene'
CTBL_SUFFIX = '_colormap1.ctbl'  # color tables shipped in SIAMpred/labels/ (Slicer format)
ALL_LAB_TABLE = 'vascular_All_label_remaps'  # labels of the regrouped map All_lab_* (GM of AssN)
# labels of All_lab_Allen_* : same order as ALL_LAB_TABLE, the AssN GM (39-138) replaced by the GM_allen GM (39-144),
# the next labels shifted by +6 (allen_All_label_remaps is the table of the training labels, other parcellation)
ALL_LAB_TABLE_GMALLEN = 'All_lab_Allen_label_remaps'
CTBL_ALL_LAB = ALL_LAB_TABLE + CTBL_SUFFIX
CTBL_LOBES = 'vascular_Lobes' + CTBL_SUFFIX
CTBL_TISSUE = 'tissue_V04' + CTBL_SUFFIX
# name -> color lookup order (first file containing the name wins)
CTBL_NAME_SOURCES = (CTBL_TISSUE, CTBL_ALL_LAB, 'allen_All_label_remaps' + CTBL_SUFFIX, CTBL_LOBES)
LESION_COLOR = (255, 0, 0)
# GM label -> lobe (level of the hierarchy under L / R) : column of the csv giving the lobe of each GM label
GROUP_SOURCES = (('vascular_All_label_remaps.csv', 'Lobes_Name'), ('allen_All_label_remaps.csv', 'Region'))
GROUPS_FILE = 'segment_groups.json'


# ============================================================================
# Color tables
# ============================================================================
def read_ctbl(path):
    """Slicer color table -> list of (value, name, (R, G, B, A))"""
    entries = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if not parts or parts[0].startswith('#'):
                continue
            entries.append((int(parts[0]), parts[1], tuple(int(c) for c in parts[2:6])))
    return entries


def write_ctbl(entries, path):
    """entries : list of (value, name, (R, G, B, A)), names without spaces"""
    with open(path, 'w') as f:
        for value, name, rgba in sorted(entries, key=lambda e: e[0]):
            f.write(f"{int(value)} {str(name).replace(' ', '_')} {' '.join(str(int(c)) for c in rgba)}\n")


def name_colors():
    """label name -> (R, G, B, A), from the .ctbl files of the code (CTBL_NAME_SOURCES order)"""
    dic = {}
    for fname in CTBL_NAME_SOURCES:
        fpath = os.path.join(CODE_DIR, fname)
        if os.path.isfile(fpath):
            for _, name, rgba in read_ctbl(fpath):
                dic.setdefault(name, rgba)
    return dic


def _fallback_color(name):
    """unknown label name : red for lesions, otherwise a fixed color drawn from the name"""
    if 'lesion' in name.lower():
        return LESION_COLOR + (255,)
    h = hashlib.md5(name.encode()).digest()
    return (64 + h[0] % 192, 64 + h[1] % 192, 64 + h[2] % 192, 255)


def ctbl_from_labels(labels, path, colors=None):
    """Write the color table of a label map from its dataset.json labels {name: value}"""
    colors = name_colors() if colors is None else colors
    entries = []
    for name, value in labels.items():
        if not isinstance(value, int):  # nnUNet region based labels (list of values) : not a label value
            continue
        name = str(name).replace(' ', '_')
        if value == 0:
            entries.append((0, name, (0, 0, 0, 0)))
        else:
            entries.append((value, name, colors.get(name) or _fallback_color(name)))
    write_ctbl(entries, path)


def _dataset_labels(folder):
    fjson = os.path.join(folder, 'dataset.json')
    if not os.path.isfile(fjson):
        return None
    with open(fjson) as f:
        return json.load(f).get('labels')


# ============================================================================
# MRML scene
# ============================================================================
def _strip_side(name):
    return name[2:] if name[:2] in ('L_', 'R_') else name


def segment_groups():
    """{GM label name without L_ / R_ : lobe (frontal, temporal, ...)} from the label csv of SIAMpred/labels"""
    import csv
    groups = {}
    for fcsv, column in GROUP_SOURCES:
        with open(os.path.join(CODE_DIR, fcsv), newline='') as f:
            for row in csv.DictReader(f):
                if row.get('targetReg_Name') == 'GM' and row.get(column) not in (None, '', 'background'):
                    groups.setdefault(_strip_side(row['Name']), _strip_side(row[column]))
    return groups


def _ref(**roles):
    return ''.join(f'{role}:{node_id};' for role, node_id in roles.items() if node_id)


def write_mrml(scene_path, image_file, labelmaps=(), segmentations=(), shown_label=None, subject=None,
               label_opacity=0.6, preferred_3d='Closed surface'):
    """
    scene_path    : .mrml file written
    image_file    : background (scalar) volume
    labelmaps     : list of (nifti file, node name, color table .ctbl)
    segmentations : list of (nifti label file, node name, color table .ctbl, folder path (tuple of names), visible) :
                    (visible applies to the folder of the segmentation : the folders without visible segmentation
                    are hidden, one click on their eye shows them)
                    segmentations read from the nifti (segment names / colors from the color table), shown in 3D and
                    as outlines in the slice views, placed in folders of the subject hierarchy (Data module : the eye
                    of a folder shows / hides all its content)
    shown_label   : index (in labelmaps) of the label map shown in the slice views at start (None : none)
    subject       : name of the top folder of the subject hierarchy (default : scene file name)
    File paths are written relative to the scene folder.
    """
    scene_dir = os.path.dirname(os.path.abspath(scene_path))

    def rel(f):
        return os.path.relpath(os.path.abspath(f), scene_dir)

    def name_of(f):
        base = os.path.basename(f)
        for ext in ('.nii.gz', '.nii', '.ctbl', '.mrml'):
            if base.endswith(ext):
                return base[:-len(ext)]
        return base

    lines = ['<?xml version="1.0" encoding="UTF-8"?>', '<MRML version="Slicer4.4.0" userTags="">']

    def node(tag, **atts):
        lines.append(f' <{tag} ' + ' '.join(f'{k}={quoteattr(str(v))}' for k, v in atts.items()) + ' />')

    # color tables first (read before the label maps / segmentations that use them), one node per file
    ctbl_ids = {}
    for ctbl in [e[2] for e in labelmaps] + [e[2] for e in segmentations]:
        if ctbl and ctbl not in ctbl_ids:
            k = len(ctbl_ids) + 1
            ctbl_ids[ctbl] = f'vtkMRMLColorTableNode{k}'
            node('ColorTableStorage', id=f'vtkMRMLColorTableStorageNode{k}', name=f'ColorTableStorage{k}',
                 fileName=rel(ctbl))
            node('ColorTable', id=ctbl_ids[ctbl], name=name_of(ctbl), type='14',  # 14 : File
                 references=_ref(storage=f'vtkMRMLColorTableStorageNode{k}'))

    # input image
    node('VolumeArchetypeStorage', id='vtkMRMLVolumeArchetypeStorageNode1', name='VolumeArchetypeStorage1',
         fileName=rel(image_file), useCompression='1')
    node('VolumeDisplay', id='vtkMRMLScalarVolumeDisplayNode1', name='VolumeDisplay1',
         colorNodeID='vtkMRMLColorTableNodeGrey', autoWindowLevel='1', interpolate='1')
    node('Volume', id='vtkMRMLScalarVolumeNode1', name=name_of(image_file),
         references=_ref(display='vtkMRMLScalarVolumeDisplayNode1', storage='vtkMRMLVolumeArchetypeStorageNode1'))

    # label maps
    label_ids = []
    for k, (fnii, nname, ctbl) in enumerate(labelmaps, start=1):
        sid, did, vid = (f'vtkMRMLVolumeArchetypeStorageNode{k + 1}', f'vtkMRMLLabelMapVolumeDisplayNode{k}',
                         f'vtkMRMLLabelMapVolumeNode{k}')
        node('VolumeArchetypeStorage', id=sid, name=f'VolumeArchetypeStorage{k + 1}', fileName=rel(fnii),
             useCompression='1')
        node('LabelMapVolumeDisplay', id=did, name=f'LabelMapVolumeDisplay{k}',
             colorNodeID=ctbl_ids.get(ctbl, 'vtkMRMLColorTableNodeLabels'))
        node('LabelMapVolume', id=vid, name=nname or name_of(fnii), references=_ref(display=did, storage=sid))
        label_ids.append(vid)

    # segmentations, read from the nifti label maps
    seg_ids = []
    for k, (fnii, nname, ctbl, seg_folders, visible) in enumerate(segmentations, start=1):
        sid, did, nid = (f'vtkMRMLSegmentationStorageNode{k}', f'vtkMRMLSegmentationDisplayNode{k}',
                         f'vtkMRMLSegmentationNode{k}')
        node('SegmentationStorage', id=sid, name=f'SegmentationStorage{k}', fileName=rel(fnii), useCompression='1')
        # a segmentation in a folder is visible, its folder is hidden instead (one click on the folder eye shows it)
        visible = visible or bool(seg_folders)
        node('SegmentationDisplay', id=did, name=f'SegmentationDisplay{k}', visibility='true' if visible else 'false',
             visibility2D='true', visibility3D='true', PreferredDisplayRepresentationName2D='Binary labelmap',
             PreferredDisplayRepresentationName3D=preferred_3d, Visibility2DFill='false',
             Visibility2DOutline='true', Opacity3D='1')
        node('Segmentation', id=nid, name=nname,
             references=_ref(display=did, storage=sid, labelmapConversionColorTableNode=ctbl_ids.get(ctbl)))
        seg_ids.append(nid)

    # slice views : input image in background, the shown label map on top
    label_id = label_ids[shown_label] if (shown_label is not None and label_ids) else None
    node('Selection', id='vtkMRMLSelectionNodeSingleton', name='Selection', singletonTag='Singleton',
         references=_ref(activeVolume='vtkMRMLScalarVolumeNode1', activeLabelVolume=label_id))
    for view in ('Red', 'Yellow', 'Green'):
        node('SliceComposite', id=f'vtkMRMLSliceCompositeNode{view}', name=f'SliceComposite{view}',
             layoutName=view, labelOpacity=f'{label_opacity:g}',
             references=_ref(backgroundVolume='vtkMRMLScalarVolumeNode1', labelVolume=label_id))
    if segmentations:  # 3D view + 3 slices
        node('Layout', id='vtkMRMLLayoutNodevtkMRMLLayoutNode', name='Layout', singletonTag='vtkMRMLLayoutNode',
             currentViewArrangement='1')

    # subject hierarchy : subject folder > volumes, label maps, segmentation folders
    # (items are resolved by Slicer at import, parent ids refer to the ids of this file)
    items = []  # (id, parent, xml attributes)
    folder_ids = {}

    def item(parent, **atts):
        items.append((len(items) + 1, parent, atts))
        return len(items)

    scene_item = item(0, name='Scene', type='', attributes='Level^Scene|')
    subject_item = item(scene_item, name=subject or name_of(scene_path), type='Folder', attributes='Level^Folder|')
    item(subject_item, dataNode='vtkMRMLScalarVolumeNode1', type='Volumes')
    for vid in label_ids:
        item(subject_item, dataNode=vid, type='LabelMaps')
    for nid, seg in zip(seg_ids, segmentations):
        parent = subject_item
        folders = seg[3]
        for depth in range(len(folders)):
            key = tuple(folders[:depth + 1])
            if key not in folder_ids:
                # folder display node : the folder visibility (eye in the Data module, or
                # shNode.SetItemDisplayVisibility) applies to all the content of the folder
                fid = f'vtkMRMLFolderDisplayNode{len(folder_ids) + 1}'
                # folder shown at start if one of its segmentations is asked visible
                fvis = any(sg[4] and tuple(sg[3][:len(key)]) == key for sg in segmentations)
                node('FolderDisplay', id=fid, name=key[-1], hideFromEditors='false',
                     visibility='true' if fvis else 'false')
                folder_ids[key] = item(parent, dataNode=fid, type='Folder', attributes='Level^Folder|')
            parent = folder_ids[key]
        item(parent, dataNode=nid, type='Segmentations')
    lines.append(' <SubjectHierarchy id="vtkMRMLSubjectHierarchyNode1" name="SubjectHierarchy" '
                 'attributes="SubjectHierarchyVersion:2">')
    for iid, parent, atts in items:
        expanded = 'true' if iid <= subject_item or atts.get('type') == 'Folder' else 'false'  # segmentations folded
        extra = ' '.join(f'{k}={quoteattr(str(v))}' for k, v in atts.items())
        lines.append(f'  <SubjectHierarchyItem id="{iid}" {extra} parent="{parent}" expanded="{expanded}">'
                     '</SubjectHierarchyItem>')
    lines.append(' </SubjectHierarchy>')
    lines.append('</MRML>')

    with open(scene_path, 'w') as f:
        f.write('\n'.join(lines) + '\n')


# ============================================================================
# Script opening a scene in Slicer, with the 3D surfaces
# ============================================================================
OPEN_SCRIPT_NAME = 'open_scene.py'
OPEN_SCRIPT = '''"""Open SIAM Slicer scenes with their 3D surfaces (written by SIAM --slicer_scene)

    Slicer --python-script open_scene.py <scene>.mrml [<scene2>.mrml ...] [--show GM,Skull | all | none] [--no-split]

The segmentations are read from the nifti predictions (labelmap only) : the 3D surfaces (closed surface) of the visible
segmentations are computed after loading, and those of the other segmentations when they are shown (eye in the Data
module). --show : regions shown at start (default : those of the scene, GM), so the 3D surfaces computed at start ;
names as in the Data module (GM, WM, Skull, Lesion, tissue ...), 'all' or 'none'.
The region segmentations (reg_*) are split in one segmentation per side, the side just below Regions (its eye acts on
all the regions), segments named without their L_ / R_ prefix : Regions > L > Skull > Skull_diploe ..., and for GM one
segmentation per lobe : Regions > L > GM > reg_GM_allen_P4 > frontal > superior_frontal_gyrus ...
(--no-split to keep one segmentation per region).
Note : "Slicer <scene>.mrml --python-script ..." would not load the scene, it must be given after the script.
"""
import json
import os
import sys

import qt
import slicer
import vtk


def _visible(seg):
    dn = seg.GetDisplayNode()
    return bool(dn and dn.GetVisibility() and dn.GetVisibility3D()
                and slicer.vtkMRMLFolderDisplayNode.GetHierarchyVisibility(seg))


def update_surfaces(*args):
    for seg in slicer.util.getNodesByClass('vtkMRMLSegmentationNode'):
        if _visible(seg) and not seg.GetSegmentation().ContainsRepresentation('Closed surface'):
            print(f"computing the 3D surfaces of {seg.GetAttribute('SIAM_region') or seg.GetName()}")
            slicer.app.setOverrideCursor(qt.Qt.WaitCursor)
            slicer.app.pauseRender()  # no 3D redraw after each surface
            try:
                seg.CreateClosedSurfaceRepresentation()
            finally:
                slicer.app.resumeRender()
                slicer.app.restoreOverrideCursor()


SIDES = (('L', ('L_', 'L ')), ('R', ('R_', 'R ')))
GROUPS_FILE = '%GROUPS_FILE%'
GROUP_ORDER = ('frontal', 'temporal', 'parietal', 'occipital', 'insular', 'limbic', 'hippo', 'Amyg')


def _strip_side(name, side):
    for prefix in dict(SIDES)[side]:
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def _move_segments(seg, sids, name, parent, side, label):
    """move the segments sids of seg in a new segmentation name, child of the subject hierarchy item parent"""
    sh = slicer.mrmlScene.GetSubjectHierarchyNode()
    dn = seg.GetDisplayNode()
    new = slicer.mrmlScene.AddNewNodeByClass('vtkMRMLSegmentationNode', name)
    new.CreateDefaultDisplayNodes()
    ndn = new.GetDisplayNode()
    ndn.SetPreferredDisplayRepresentationName3D('Closed surface')
    ndn.SetVisibility2DFill(dn.GetVisibility2DFill())
    ndn.SetVisibility2DOutline(dn.GetVisibility2DOutline())
    ndn.SetVisibility(False)  # shown after the split (no display update while segments are moved)
    src, dst = seg.GetSegmentation(), new.GetSegmentation()
    was_modifying = new.StartModify()
    for sid in sids:
        dst.CopySegmentFromSegmentation(src, sid, True)  # move
        segment = dst.GetSegment(sid)
        segment.SetName(_strip_side(segment.GetName(), side))
    new.EndModify(was_modifying)
    new.SetAttribute('SIAM_region', label)
    sh.SetItemParent(sh.GetItemByDataNode(new), parent)
    return ndn


_EMPTIED = []


def _set_visibility(item, visible):
    """visibility of a subject hierarchy item (a folder created by CreateFolderItem has no folder display node yet)"""
    ph = slicer.qSlicerSubjectHierarchyPluginHandler.instance()
    ph.getOwnerPluginForSubjectHierarchyItem(item).setDisplayVisibility(item, int(bool(visible)))


def _child_folder(parent, name, visible=True):
    """folder name under the subject hierarchy item parent (created if needed)"""
    sh = slicer.mrmlScene.GetSubjectHierarchyNode()
    item = sh.GetItemChildWithName(parent, name)
    if not item:
        item = sh.CreateFolderItem(parent, name)
        if not visible:
            _set_visibility(item, False)
    return item


def _folder_visibility(item):
    dn = slicer.mrmlScene.GetSubjectHierarchyNode().GetItemDataNode(item)
    return dn.GetVisibility() if dn else True


def split_left_right(seg, groups=None):
    """
    Region segmentation (reg_*) -> one segmentation per side, segments named without their L_ / R_ prefix, the side
    just below Regions (the eye of a side acts on all the regions) :
        Regions > L > Skull > Skull_diploe ...   (region with one segmentation)
        Regions > L > WM > reg_WM_x > ...   (region with several segmentations)
    groups : {segment name without side prefix : group (lobe)}, the regions with grouped segments get one segmentation
    per group : Regions > L > GM > reg_GM_allen_P4 > frontal > superior_frontal_gyrus ...
    The segments without side prefix stay in the original segmentation (Regions > Lesion ...).
    """
    groups = groups or {}
    sh = slicer.mrmlScene.GetSubjectHierarchyNode()
    src = seg.GetSegmentation()
    by_side = {}
    for i in range(src.GetNumberOfSegments()):
        sid = src.GetNthSegmentID(i)
        name = src.GetSegment(sid).GetName()
        for side, prefixes in SIDES:
            if name.startswith(prefixes):
                by_side.setdefault(side, []).append(sid)
    if not by_side:
        return
    item = sh.GetItemByDataNode(seg)
    region_folder = sh.GetItemParent(item)
    region = sh.GetItemName(region_folder)
    regions_root = sh.GetItemParent(region_folder)
    region_visible = _folder_visibility(region_folder)
    children = vtk.vtkIdList()
    sh.GetItemChildren(region_folder, children)
    several = children.GetNumberOfIds() > 1  # several segmentations in the region : one level per segmentation
    shown = []
    seg_modifying = seg.StartModify()  # vtkMRMLNode (vtkSegmentation has no StartModify)
    for side, _ in SIDES:
        if side not in by_side:
            continue
        sids = by_side[side]
        by_group = {}
        for sid in sids:
            # Slicer replaces the _ of the color table names by spaces in the segment names
            group = groups.get(_strip_side(src.GetSegment(sid).GetName(), side).replace(' ', '_'))
            by_group.setdefault(group, []).append(sid)
        side_folder = _child_folder(regions_root, side)
        if set(by_group) == {None}:  # no group : one segmentation (region or segmentation name)
            if several:
                parent = _child_folder(side_folder, region, region_visible)
                name = seg.GetName()
            else:
                parent, name = side_folder, region
            ndn = _move_segments(seg, sids, name, parent, side, f'{side}/{region}' + (f'/{name}' if several else ''))
            shown.append((ndn, region_visible or several))
            continue
        parent = _child_folder(side_folder, region, region_visible)
        if several:
            parent = _child_folder(parent, seg.GetName())
        for group in sorted(by_group, key=lambda g: (g is None, GROUP_ORDER.index(g) if g in GROUP_ORDER else 99,
                                                     g or '')):
            gname = group or 'other'
            label = f'{side}/{region}/' + (f'{seg.GetName()}/' if several else '') + gname
            shown.append((_move_segments(seg, by_group[group], gname, parent, side, label), True))
    seg.EndModify(seg_modifying)
    for ndn, visible in shown:
        ndn.SetVisibility(visible)
    if src.GetNumberOfSegments() == 0:
        _EMPTIED.append(seg)  # removed after all the splits (the number of segmentations of a region is still right)


def remove_empty_folders(root):
    """remove the region folders emptied by the split"""
    sh = slicer.mrmlScene.GetSubjectHierarchyNode()
    children = vtk.vtkIdList()
    sh.GetItemChildren(root, children)
    for i in range(children.GetNumberOfIds()):
        item = children.GetId(i)
        if sh.GetItemDataNode(item) is None or sh.GetItemDataNode(item).IsA('vtkMRMLFolderDisplayNode'):
            remove_empty_folders(item)
            sub = vtk.vtkIdList()
            sh.GetItemChildren(item, sub)
            if sub.GetNumberOfIds() == 0 and sh.GetItemLevel(item) == 'Folder':
                sh.RemoveItem(item)


def _items_named(name):
    sh = slicer.mrmlScene.GetSubjectHierarchyNode()
    ids = vtk.vtkIdList()
    sh.GetItemChildren(sh.GetSceneItemID(), ids, True)
    return [ids.GetId(i) for i in range(ids.GetNumberOfIds()) if sh.GetItemName(ids.GetId(i)) == name]


def show_regions(show):
    """
    show : regions shown at start, as written in the Data module (GM, WM, Skull, Lesion, tissue ...), 'all' or 'none'
    The 3D surfaces are computed only for the shown regions (the others when their eye is clicked)
    """
    sh = slicer.mrmlScene.GetSubjectHierarchyNode()
    show = set(show)
    for root in _items_named('Regions'):
        tops = [root] + [i for side, _ in SIDES for i in [sh.GetItemChildWithName(root, side)] if i]
        for top in tops:
            children = vtk.vtkIdList()
            sh.GetItemChildren(top, children)
            for i in range(children.GetNumberOfIds()):
                item = children.GetId(i)
                name = sh.GetItemName(item)
                if top == root and name in dict(SIDES):
                    continue
                _set_visibility(item, 'all' in show or name in show)
    for seg in slicer.util.getNodesByClass('vtkMRMLSegmentationNode'):
        if seg.GetName() in ('tissue', 'All_lab_seg') and seg.GetDisplayNode():
            seg.GetDisplayNode().SetVisibility(seg.GetName() in show)


def read_groups(scene):
    """segment groups (GM lobes) written by SIAM next to the scene"""
    fgroups = os.path.join(os.path.dirname(os.path.abspath(scene)), GROUPS_FILE)
    if not os.path.isfile(fgroups):
        return {}
    with open(fgroups) as f:
        return json.load(f)


_observed = set()


def observe_display_nodes(*args):
    """compute the surfaces when a segmentation or a folder is shown (also for the folders created later)"""
    for cls in ('vtkMRMLSegmentationDisplayNode', 'vtkMRMLFolderDisplayNode'):
        for dn in slicer.util.getNodesByClass(cls):
            if dn.GetID() not in _observed:
                _observed.add(dn.GetID())
                dn.AddObserver(vtk.vtkCommand.ModifiedEvent, update_surfaces)


def main(scenes, split=True, show=None):
    groups = {}
    for scene in scenes:
        slicer.util.loadScene(os.path.abspath(scene))
        groups.update(read_groups(scene))
    if split:
        slicer.mrmlScene.StartState(slicer.mrmlScene.BatchProcessState)
        try:
            for seg in slicer.util.getNodesByClass('vtkMRMLSegmentationNode'):
                if seg.GetName().startswith(('reg_', 'Lesion')):
                    split_left_right(seg, groups)
            for seg in _EMPTIED:
                slicer.mrmlScene.RemoveNode(seg)
            for root in _items_named('Regions'):
                remove_empty_folders(root)
        finally:
            slicer.mrmlScene.EndState(slicer.mrmlScene.BatchProcessState)
    if show is not None:
        show_regions(show)
    update_surfaces()
    observe_display_nodes()
    slicer.mrmlScene.AddObserver(slicer.mrmlScene.NodeAddedEvent, observe_display_nodes)
    lm = slicer.app.layoutManager()
    if lm and lm.threeDViewCount:
        lm.threeDWidget(0).threeDView().resetFocalPoint()


def _show_arg(argv):
    for i, a in enumerate(argv):
        if a.startswith('--show='):
            return a.split('=', 1)[1].split(',')
        if a == '--show' and i + 1 < len(argv):
            return argv[i + 1].split(',')
    return None


main([a for a in sys.argv[1:] if a.endswith('.mrml')], split='--no-split' not in sys.argv, show=_show_arg(sys.argv))
'''


def write_open_script(scene_dir):
    fscript = os.path.join(scene_dir, OPEN_SCRIPT_NAME)
    with open(fscript, 'w') as f:
        f.write(OPEN_SCRIPT.replace('%GROUPS_FILE%', GROUPS_FILE))
    return fscript


# ============================================================================
# Scenes of a prediction
# ============================================================================
def _nii(f):
    for ext in ('.nii.gz', '.nii'):
        if os.path.isfile(f + ext):
            return f + ext
    return None


def _region_of(region_dir):
    """region (folder) of a sub-region output folder : pred_reg_GM_allen_P4 -> GM, pred_Lesion_P2 -> Lesion"""
    name = os.path.basename(os.path.normpath(region_dir)).removeprefix('pred_').removeprefix('reg_')
    for region in ('deep_nuclei', 'GM', 'WM', 'CSF', 'Cereb', 'Thal', 'Head', 'Skull', 'Lesion'):
        if name.startswith(region):
            return region
    return name.split('_')[0]


def all_lab_table(region_dirs):
    """
    label table (csv / ctbl name in SIAMpred/labels, without extension) of the regrouped map All_lab_* :
    the GM_allen one if the GM sub-regions regrouped are only from GM_allen, otherwise the vascular one (GM_AssN)
    region_dirs : sub-region output folders (or their names) of the regrouped regions
    """
    names = [os.path.basename(os.path.normpath(d)) for d in region_dirs]
    gm = [n for n in names if _region_of(n) == 'GM']
    if gm and all('allen' in n for n in gm):
        return ALL_LAB_TABLE_GMALLEN
    return ALL_LAB_TABLE


def check_one_gm(region_dirs):
    """--regroup_regions : only one GM parcellation can be regrouped (ValueError if GM_AssN and GM_allen)"""
    names = [os.path.basename(os.path.normpath(d)) for d in region_dirs]
    gm = [n for n in names if _region_of(n) == 'GM']
    if any('allen' in n for n in gm) and any('allen' not in n for n in gm):
        raise ValueError('--regroup_regions : the 2 GM parcellations (GM_AssN and GM_allen) are selected (default -r '
                         'all), only one can be regrouped : choose one with -r, ex -r CSF,GM_allen,WM,Cereb,'
                         'deep_nuclei,Thal,Head,Skull,Lesion (or GM_AssN instead of GM_allen)')


def all_lab_prefix(region_dirs):
    """prefix of the regrouped map : All_lab_Allen_ (GM of GM_allen) or All_lab_AssN_ (see all_lab_table)"""
    return 'All_lab_Allen_' if all_lab_table(region_dirs) == ALL_LAB_TABLE_GMALLEN else 'All_lab_AssN_'


REGION_ORDER = ('GM', 'WM', 'deep_nuclei', 'Thal', 'Cereb', 'CSF', 'Lesion', 'Skull', 'Head')


def write_scenes(input_files, output_files, region_dirs=(), scene_dir=None, visible_regions=('GM',)):
    """
    input_files     : input images
    output_files    : tissue predictions (same order), WITHOUT extension
    region_dirs     : sub-region output folders (pred_reg_*, pred_Lesion_*) for the all_region scene
    scene_dir       : default <output folder>/slicer_scene
    visible_regions : regions shown at start in the all_region scene (the others : one click on their eye)
    Return the list of the written scenes
    """
    if not output_files:
        return []
    pred_dir = os.path.dirname(output_files[0])
    scene_dir = scene_dir or os.path.join(pred_dir, SCENE_DIR_NAME)
    os.makedirs(scene_dir, exist_ok=True)
    colors = name_colors()

    # color tables : the shipped ones (All_lab, lobes) copied, the others generated from the dataset.json labels
    # (All_lab : the table used by regroup_regions, GM_allen or GM_AssN labels)
    ctbl_all_name = all_lab_table(region_dirs) + CTBL_SUFFIX
    ctbl_all, ctbl_lobes = os.path.join(scene_dir, ctbl_all_name), os.path.join(scene_dir, CTBL_LOBES)
    for src, dst in ((ctbl_all_name, ctbl_all), (CTBL_LOBES, ctbl_lobes)):
        shutil.copyfile(os.path.join(CODE_DIR, src), dst)

    ctbl_tissue = os.path.join(scene_dir, 'tissue.ctbl')
    labels = _dataset_labels(pred_dir)
    if labels:
        ctbl_from_labels(labels, ctbl_tissue, colors)
    else:
        print(f'WARNING no dataset.json in {pred_dir}, model 4 tissue colors used for the tissue prediction')
        shutil.copyfile(os.path.join(CODE_DIR, CTBL_TISSUE), ctbl_tissue)

    region_dirs = sorted(region_dirs, key=lambda d: (REGION_ORDER.index(_region_of(d))
                                                      if _region_of(d) in REGION_ORDER else 99, d))
    region_ctbl = {}
    for rdir in region_dirs:
        labels = _dataset_labels(rdir)
        rname = os.path.basename(os.path.normpath(rdir))
        if labels:
            region_ctbl[rdir] = os.path.join(scene_dir, rname + '.ctbl')
            ctbl_from_labels(labels, region_ctbl[rdir], colors)
        else:
            print(f'WARNING no dataset.json in {rdir}, default label colors for {rname}')
            region_ctbl[rdir] = None

    scenes = []
    for fin, fout in zip(input_files, output_files):
        ftissue = _nii(fout)
        if ftissue is None:
            print(f'WARNING missing prediction {fout}.nii.gz : no slicer scene')
            continue
        name = os.path.basename(fout)
        name_out = name.removeprefix('pred_')  # same naming as regroup_regions

        # scene 1 : regrouped map All_lab_* (segmentation) + label maps
        fall = _nii(os.path.join(pred_dir, all_lab_prefix(region_dirs) + name_out))
        if fall:
            labelmaps = [(fall, 'All_lab', ctbl_all)]
            for lobe in ('Lobes_GMAllen_', 'Lobes_GMAssN_'):
                flobe = _nii(os.path.join(pred_dir, lobe + name_out))
                if flobe:
                    labelmaps.append((flobe, lobe.rstrip('_'), ctbl_lobes))
            scene = os.path.join(scene_dir, name + '.mrml')
            # All_lab_seg hidden at start (3D surfaces of ~350 segments : ~2 min), All_lab label map in the slices
            write_mrml(scene, fin, labelmaps, segmentations=[(fall, 'All_lab_seg', ctbl_all, (), False)],
                       shown_label=0, subject=name)
            print(f'saving {scene}')
            scenes.append(scene)

        # scene 2 : all_region, the tissue prediction and the sub-region predictions (cropped volumes)
        segs = [(ftissue, 'tissue', ctbl_tissue, (), False)]
        for rdir in region_dirs:
            freg = _nii(os.path.join(rdir, name))
            if freg:
                region = _region_of(rdir)
                rname = os.path.basename(os.path.normpath(rdir)).removeprefix('pred_')
                segs.append((freg, rname, region_ctbl[rdir], ('Regions', region), region in visible_regions))
        scene = os.path.join(scene_dir, name + '_all_region.mrml')
        write_mrml(scene, fin, [(ftissue, 'tissue_labelmap', ctbl_tissue)], segmentations=segs, subject=name)
        print(f'saving {scene}')
        scenes.append(scene)
    if scenes:
        with open(os.path.join(scene_dir, GROUPS_FILE), 'w') as f:
            json.dump(segment_groups(), f, indent=1, sort_keys=True)
        fscript = write_open_script(scene_dir)
        print(f'open a scene with its 3D surfaces : Slicer --python-script {fscript} {scenes[-1]}')
    return scenes
