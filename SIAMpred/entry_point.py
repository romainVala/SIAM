import torch,os
from torch.optim.optimizer import required

from . import __version__

def test_cuda_memory_greate_than(min_memory_GB=12):
    cuda_ok=torch.cuda.is_available()
    if cuda_ok:
        mem_disp,mem_tot = torch.cuda.mem_get_info()
        mem_disp = mem_disp / 1024**3
        if mem_disp < min_memory_GB:
            cuda_ok = False
            print(f' NOT enought GPU mem disponible {mem_disp} over {mem_tot/1024**3} ')
        else :
            print(f' Cuda memory available is {mem_disp}')
    else :
        print(f'NO cuda is_available')
    return cuda_ok

def main():
    #print("\n########################")
    print(f"SIAM: Segment it all model, version {__version__}  \n")
    #print("########################\n")

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--input', help='input. Can be either a single file name or an input folder. If file: must be '
                                       'nifti (.nii.gz) and can only be 3D. No support for 4d images, use fslsplit to '
                                       'split 4d sequences into 3d images. If folder: all files ending with .nii.gz '
                                       'within that folder will be segmented.', required=True, type=str)
    parser.add_argument('-o', '--output', help='Optional. A relative string is added to the output prefix (outputs in '
                                          '<input folder>/<prefix><string>). An absolute path is used as the '
                                          'output folder (default prefix kept).', required=False, type=str)
    parser.add_argument('-device', default='cuda', type=str, required=False,
                        help='used to set on which device the prediction will run. Can be \'cuda\' (=GPU), \'cpu\' or '
                             '\'mps\'. Default: cuda')
    #parser.add_argument('--disable_tta', required=False, action='store_true',
    #                    help='Set this flag to disable test time augmentation. This will make prediction faster at a '
    #                         'slight decrease in prediction quality. Recommended for device cpu')

    parser.add_argument('--verbose', action='store_true', required=False,
                        help="Talk to me.")
    parser.add_argument('-m', '--model', help='Optional: model number : 4 (default, 0 is the same), 1, 2 or 3. '
                                              'Model 4 needs nnU-Net >= 2.9 (.safetensors weights), see docs/installation.md'
                        ,default=4, type=int, required=False)
    parser.add_argument('-n', '--nb_fold', help='Optional: only the first N folds of each model are used (and downloaded). '
                                                'Use 1 for a quick prediction. Default is 0 : all the folds'
                        ,default=0, type=int, required=False)

    parser.add_argument('-r', '--region', help='Optional (model 4): comma separated list of the region models to run '
                                               '(only those are downloaded), ex: -r CSF,GM_allen,WM '
                                               'available: CSF,GM_AssN,GM_allen,WM,Cereb,deep_nuclei,Thal,Head,Skull,Lesion '
                                               'default is all, use -r none for the tissue only. '
                                               'An unknown name prints the list of the available regions '
                                               '(note the Lesion region, to add Lesion detection)'
                        ,default='all', type=str, required=False)
    parser.add_argument('--lowres', action='store_true', required=False,
                        help="model 4 only : skip the second (0.5mm) cascade stage : the tissue is predicted "
                             "at 1mm by the low res model only, and the region models (-r, default all) use this 1mm "
                             "tissue segmentation, with the 1mm version of the region models when it exists (CSF, Head, deep_nuclei ; "
                             "Lesion still runs at 0.5mm). Faster. '_res1mm_' is added to the output prefix "
                             "(ex: siamV04_res1mm_*, or with -o test : siamV04test_res1mm_*), so that the default and "
                             "the --lowres predictions never share a file. --lowres -r none : tissue only, "
                             "with -n 1 this is a very light version (ex: for a brain mask)")

    parser.add_argument('--fast', action='store_true', required=False,
                        help="faster prediction of the second (0.5mm) cascade stage and of the region models (not Lesion) : "
                             "the tiles overlap as little as possible instead of by one half (most voxels are predicted once "
                             "per fold instead of up to 8 times), and for the cascade they cover the head only instead "
                             "of the whole field of view. Same models and folds (see also -n and --lowres)")

    parser.add_argument('--save_proba', action='store_true', required=False,
                        help="add this flag, to also save 4D model output (probabilities per class) : proba_<prediction name> "
                             "for the tissue, and for each sub-region model of -r in its region folder (reg_*/, "
                             "on the cropped grid of the region prediction, background probability 1 outside the "
                             "region mask)")
    parser.add_argument('--regroup_regions', action='store_true', required=False,
                        help="add this flag to regroup the tissue and sub-region predictions into one label map "
                             "(All_lab_*) at the end of the prediction (already existing predictions are "
                             "not recomputed, so it can be rerun with the same -i -o -m options to only regroup). "
                             "Only the regions of the -r option of this command are regrouped : all the wanted "
                             "regions must be given with -r (ex: -r CSF then -r WM --regroup_regions only regroups WM). "
                             "Tissues without sub-region prediction are set to the first final label of their region : "
                             "CSF 1, WM 3, Cereb 5, Head 11, GM 39, Thal 239, deep_nuclei 273, Skull 329, Lesion 353")

    parser.add_argument('--slicer_scene', action='store_true', required=False,
                        help="add this flag to write 3D Slicer scenes (.mrml) in the sub-folder slicer_scene of the "
                             "output folder : <name>_all_region.mrml shows all the predictions (tissue and each "
                             "sub-region) separately, organised by region and side ; <name>.mrml (with "
                             "--regroup_regions) shows the merged file All_lab_*. Same label names and colors in both. "
                             "Existing predictions are not recomputed (rerun with the same options to only write the "
                             "scenes). Open with: Slicer --python-script slicer_scene/open_scene.py "
                             "slicer_scene/<scene>.mrml (computes the 3D surfaces)")

    parser.add_argument('--zoom', default=0, type=float, required=False,
                        help="float, default 0 : the voxel size is read from the nifti header. "
                             "x.x > 0 : the voxel size is the header voxel size * x.x, per axis (!!without reslicing!!), "
                             "ex: 1.3 enlarges the head by 30%% (small baby heads), 0.8 shrinks it. "
                             "-1 : automatic zoom = resolution of the final tissue model (0.5mm model 4, 1mm with --lowres, "
                             "0.75mm models 2 3) / real voxel size, so that this model sees the image without resampling "
                             "(isotropic voxels only, with a zoom in [0.7 1.3], otherwise error before any prediction). "
                             "The models were trained with a scaling factor in [0.7 1.3]. "
                             "The result is converted back to the original resolution and orientation")
    parser.add_argument('--zoom_highres_only', action='store_true', required=False,
                        help="with --zoom (x.x or -1) : the zoom is only applied to the models at the resolution of the "
                             "final tissue model (model 4 : the 0.5mm models), the other models (model 4 : the 1mm first "
                             "stage) see the header voxel size. Ex: a 0.35mm volume, zoomed for the 0.5mm models but "
                             "not for the 1mm one. Error with a single resolution model (models 0-3, --lowres)")
    parser.add_argument('-nbworker', default=4, type=int, required=False,
                        help=" gpu only : number of worker processes reading/preprocessing and writing the cases "
                             "(each one holds a whole case in RAM), default is 4, reduce if memory issues. "
                             "On cpu, at most 2 workers, and the network uses all the available cpus")
    parser.add_argument('--HR', action='store_true', required=False,
                        help="also save the segmentation at the resolution of the final tissue model, without interpolation back to the input grid (prefix r05_ for model 4, r075_ for 0.75mm models)")

    args = parser.parse_args()
    if args.zoom < 0 and args.zoom != -1:
        parser.error(f'--zoom {args.zoom:g} : must be 0 (header voxel size), > 0 (header voxel size * zoom) or -1')

    device_arg = args.device
    if device_arg == 'cuda':
        check_mem = test_cuda_memory_greate_than()
        if check_mem is False:
            if torch.backends.mps.is_available():
                print('Falling back to Apple Metal (MPS)')
                device_arg = 'mps'
            else:
                print('Warning : forcing to cpu')
                device_arg = 'cpu'

    if device_arg == 'mps':
        if not torch.backends.mps.is_available():
            print('MPS not available on this system; forcing to cpu')
            device_arg = 'cpu'
        else:
            # A handful of 3D ops aren't implemented on Metal yet; let them
            # transparently fall back to CPU instead of crashing.
            os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

    if device_arg == 'cpu':
        # all the cpus allocated to this process (taskset / SLURM), not all the cpus of the node
        try:
            nb_cpu = len(os.sched_getaffinity(0))
        except AttributeError:  # macOS / Windows
            nb_cpu = os.cpu_count()
        torch.set_num_threads(nb_cpu)
        # nnUNet caps the network threads with nnUNet_def_n_proc (default 8), read once when nnunetv2 is imported
        os.environ['nnUNet_def_n_proc'] = str(nb_cpu)
        print(f'cpu prediction with {nb_cpu} threads')
    # I put the import here so the default_num_processes set by nnunet does use the env set done here
    from SIAMpred.nn_prediction import nn_predict
    from SIAMpred.paths import parse_region_list
    regions = parse_region_list(args.region)

    nn_predict(args.input,args.output,
               device=torch.device(device_arg),
               num_model = args.model,
               nb_fold = args.nb_fold,
               regions = regions,
               lowres = args.lowres,
               verbose=args.verbose,
               zoom=args.zoom,
               zoom_highres_only=args.zoom_highres_only,
               num_process=args.nbworker,
               save_proba = args.save_proba,
               save_highres = args.HR,
               do_merge_regions = args.regroup_regions,
               do_slicer_scene = args.slicer_scene,
               fast = args.fast,
               )


if __name__ == '__main__':
    main()

    #create model zip
    # nnUNetv2_export_model_to_zip -d 710 -o nn710_nnP50G_f5.zip -c 3d_fullres -tr nnUNetTrainer -p nnUNetPlans_50G

