function [nii, dk] = siamize(varargin)
% SIAMIZE  Run SIAM full-head MRI/CT segmentation on a NIfTI volume.
%
%   labels = siamize(input)
%   labels = siamize(input, outputfile)
%   labels = siamize(input, outputfile, models)
%   labels = siamize(input, outputfile, models, opts)
%   labels = siamize(input, models)
%   labels = siamize(input, models, opts)
%   labels = siamize(img,   affine)
%   labels = siamize(img,   affine, outputfile)
%   labels = siamize(img,   affine, outputfile, models, opts)
%   [labels, dk] = siamize(..., 'parcel', 'dk')
%   labels = siamize(img,   affine, models)
%   labels = siamize(img,   affine, models, opts)
%
%   input    can be any of:
%     - a file path readable by jsonlab's loadjd():
%         .nii, .nii.gz   - NIfTI-1/2 (read via loadnifti)
%         .jnii           - text JNIfTI (read via loadjson)
%         .bnii           - binary JNIfTI (read via loadbj)
%       For the JNIfTI text/binary container format, see the spec at
%       https://neurojson.org/jnifti
%       jsonlab must be on the MATLAB/Octave path; if not, siamize
%       auto-adds the bundled copy at <siamize_dir>/matlab/jsonlab
%       (`git submodule update --init` populates it).
%     - a jnifti struct (.NIFTIData + .NIFTIHeader.Affine), as returned
%       by loadnifti(file) / loadjnifti(file).
%     - a readnifti-style struct (.img + .hdr with raw srow_x/y/z), as
%       returned by loadnifti(file, 'nii') or nii2jnii(file, 'nii').
%     - a 3D numeric array of voxel intensities. If the next argument
%       isn't a 3x4/4x4 affine, an identity-rotation affine with the
%       world origin at the volume center is synthesized:
%             A = [1 0 0 -(Nx-1)/2;
%                  0 1 0 -(Ny-1)/2;
%                  0 0 1 -(Nz-1)/2]
%       Translation doesn't affect SIAM predictions (the pipeline only
%       consumes axes orientation + voxel spacing); the default is
%       cosmetic for header round-tripping.
%
%   outputfile  optional char. When present, the predicted label volume
%               is written to disk. Extension picks the writer:
%                 .nii, .nii.gz - jnii2nii(jnii, outputfile)
%                 .jnii, .bnii  - savejnifti(jnii, outputfile)
%               Examples:
%                 siamize('in.nii.gz', 'labels.nii.gz')
%                 siamize('in.jnii',   'labels.bnii', 0:4)
%               When the input is a struct or file, its full NIFTIHeader
%               is preserved in the output (with NIFTIData swapped to
%               the labels). When the input is a bare array, a minimal
%               header is synthesized via jnifticreate and the affine
%               (custom or default-centered) is written into it.
%
%   img      3D numeric array (uint8/int16/int32/single/double/...).
%            Interpreted as a NIfTI voxel grid with axes [X, Y, Z] in
%            MATLAB's natural column-major layout.
%
%   affine   3x4 or 4x4 matrix mapping voxel axes to RAS world
%            coordinates (single or double). Same convention as
%            jsonlab's loadnifti():
%               nii = loadnifti('input.nii.gz');
%               affine = nii.NIFTIHeader.Affine;
%
%   models   [] | numeric | char | cellstr -- one .onnx fold per entry;
%            logits are averaged across the list. Defaults to
%            {'fold_0_fp16.onnx'} when omitted or empty. Each entry can
%            be a full path, a bare basename, or a single-digit
%            shortcut (numeric 0..9 or char '0'..'9') which expands to
%            'fold_<N>_fp16.onnx'. Examples:
%                siamize(in, out, 0)        % single-fold fold_0
%                siamize(in, out, 0:4)      % full 5-fold ensemble
%                siamize(in, out, '0,2,4')  % comma string shortcut
%                siamize(in, out, {'0','2'})
%            Bare basenames / shortcuts are looked up in the shared
%            cache $SIAMIZE_CACHE_DIR (default $HOME/.cache/siamize/
%            models on POSIX, %LOCALAPPDATA%/siamize/models on Windows)
%            and auto-downloaded from $SIAMIZE_WEIGHTS_BASE_URL (default
%            https://neurojson.org/io/stat.cgi?action=get&db=siam_v03&doc=dynshape&size=95360591&file=)
%            via MATLAB/Octave's urlwrite + gunzip. The URL prefix is
%            concatenated with `<basename>.gz` directly (no `/` between).
%
%   opts     optional. Either a struct, a series of 'name', value
%            pairs, or any mix of structs and 'name', value pairs that
%            jsonlab's varargin2struct can merge. All keys are case-
%            insensitive (varargin2struct lowercases). Recognized
%            (each name mirrors the corresponding siamize CLI long
%            flag, with hyphens swapped for underscores):
%
%               'compute'             'auto' (default), 'cpu', 'cuda', 'tensorrt'
%               'thread'              int. 0 (default) = auto:
%                                      min(hardware_concurrency, 16). The
%                                      16-thread cap matches the CLI; pass
%                                      an explicit count to override.
%               'siam'                0.3 (default, 18 classes) or 0.4 (9
%                                      classes: a 1 mm stage, then a 0.5 mm
%                                      stage). Mirrors the CLI's --siam.
%               'lowres'              logical (default false). With 'siam',
%                                      0.4: the 1 mm stage only.
%               'models_lowres'       with 'siam', 0.4: the 1 mm stage's
%                                      models (default: matching `models`)
%               'patch'               [pz, py, px] (default [256 256 192];
%                                      SIAM v0.4: [192 192 192])
%               'spacing'             double mm (default 0.75; SIAM v0.4:
%                                      0.5, or 1.0 with 'lowres')
%               'classes'             int or char (default 18). Pass an integer
%                                      to drive a non-SIAM model with that many
%                                      output channels. Pass 'spm' to remap
%                                      SIAM v0.3's 18 classes into SPM12's 6
%                                      TPM channels (GM, WM, CSF, Bone, Soft,
%                                      Air -- in that channel order); works for
%                                      both label and TPM output. Anomalies
%                                      (SIAM class 17) fold into GM.
%               'trt_cache'           char (default ~/.cache/siamize/trt)
%               'arena'               logical (default true). False disables
%                                      ORT's CPU memory arena + memory-
%                                      pattern optimizer; mirrors the CLI
%                                      --no-arena flag. Saves ~16 GB peak
%                                      RSS on the 18-class network at the
%                                      cost of ~1.5x wall time.
%               'lowmem'              logical (default false). True forces
%                                      the FULL lowmem preset (smaller
%                                      patch + no arena + smaller thread
%                                      cap + tight VRAM knobs); mirrors
%                                      CLI --lowmem. The patch shrink
%                                      REQUIRES a dynamic-shape ONNX
%                                      export -- pass 'lowmem', true only
%                                      when your weights support it.
%                                      Without 'lowmem', auto-detect
%                                      applies the SAFE SUBSET (everything
%                                      except 'patch') when available RAM
%                                      < 14 GB or VRAM < 12 GB, so the
%                                      defaults never break inference.
%               'verbose'             logical (default true)
%
%            CUDA EP tuning (only used when compute involves CUDA,
%            see the CLI flags --cudnn-* for the same knobs):
%
%               'cudnn_max_workspace' 0 or 1 (default 1 = ORT default).
%                                      Use 0 on tight-VRAM GPUs.
%               'arena_extend'        'power' (default) or 'same'.
%               'cudnn_algo'          'default' (default) | 'heuristic'
%                                      | 'exhaustive'.
%               'gpu_mem_limit'       bytes (double, e.g. 6*1024^3 for 6GB).
%                                      Default 0 = no cap.
%               'gpu'                 int (0-based CUDA device id; default
%                                      0 = first visible GPU). Honors any
%                                      CUDA_VISIBLE_DEVICES filter set in
%                                      the environment. Use `nvidia-smi`
%                                      to see what each index maps to.
%                                      A 0/1 string of 2+ digits, e.g.
%                                      '11', runs on several GPUs at once
%                                      (digit i = GPU i-1), each taking a
%                                      share of the tiles.
%               'workload'            [w1 w2 ...] relative tile shares of
%                                      the opts.gpu mask's devices; default
%                                      [] = shared queue (faster takes more).
%               'step'                sliding-window stride as a fraction
%                                      of the patch, default 0.5; 0.75 or 1
%                                      is faster with slightly more seam
%                                      error.
%
%            TPM output mode (4D float32 tissue probability map,
%            softmax over the 18 fold-averaged class logits):
%
%               'tpm'                 logical (default false). When true,
%                                      siamize returns the 4D TPM as
%                                      nii.NIFTIData INSTEAD of the
%                                      discrete labels. The labels are
%                                      not computed in this mode.
%               'tpm_t'               double (default 1.0). T>1 softens
%                                      the softmax (more graded
%                                      boundaries, better calibration).
%                                      Only meaningful when 'tpm' is true.
%               'parcel_merge'        logical (default false). True also
%                                      parcellates SIAM's cerebral GM into
%                                      the 68 Desikan-Killiany regions
%                                      (brainchop's DKatlas; ~2 s on an
%                                      OpenCL GPU, ~30 s on the CPU) and
%                                      merges them into the labels: the
%                                      cortical GM takes 100 + the DK
%                                      index (101..134 left, 135..168
%                                      right), still uint8; the LabelTable
%                                      names them (with FreeSurferID).
%                                      Labels only (not 'tpm'). Mirrors
%                                      the CLI's --parcel-merge.
%               'parcel'              'dk': also return the DK cortical
%                                      parcellation separately, as the 2nd
%                                      output `dk` (a jnifti struct on the
%                                      labels' grid: uint8, the DK index
%                                      1..34 left, 35..68 right on SIAM's
%                                      cerebral GM, 0 elsewhere, with its
%                                      LabelTable), and, with an
%                                      outputfile, write it next to it as
%                                      <output>_dk.<ext>. Labels only (not
%                                      'tpm'). Mirrors the CLI's --parcel
%                                      dk; 'parcel_merge' merges instead.
%               'parcel_weights'      char: other DKatlas weights (the
%                                      CLI's --parcel-weights).
%               'upsample'            logical (default false). When true,
%                                      siamize returns the labelmap / TPM
%                                      at the network's internal
%                                      inference resolution (0.75 mm by
%                                      default, or whatever 'spacing' is
%                                      set to) on the FULL canonical-RAS
%                                      grid, instead of resampling back
%                                      to the input voxel grid. The
%                                      output nii.NIFTIHeader.Affine is
%                                      updated to describe the new grid;
%                                      the orientation is canonical RAS
%                                      (X-major), independent of the
%                                      input file's storage order.
%                                      Mirrors the CLI's --upsample flag.
%
%   nii      jnifti struct with two fields:
%             .NIFTIHeader   cloned from the input's NIFTIHeader when
%                            the input was a file path or struct;
%                            otherwise synthesized via jnifticreate.
%                            The working affine is written into
%                            .NIFTIHeader.Affine for round-tripping.
%             .NIFTIData     the segmentation result, either
%                              uint8 [X, Y, Z]         when opts.tpm=false
%                              single [X, Y, Z, C]     when opts.tpm=true
%            where C = 18 in the default class set, or C = 6 when
%            opts.classes='spm' is set.
%            Default labels: integers 0..17 per SIAM v0.3 (0=background,
%            1=GM, 2=WM, 3=CSF, ..., 17=Anomalies).
%            SPM labels (opts.classes='spm'): integers 0..5, 0 the
%            background (0=Air, 1=GM, 2=WM, 3=CSF, 4=Bone, 5=Soft); the
%            SPM TPM keeps spm12's channel order (GM, WM, CSF, Bone,
%            Soft, Air).
%            Default TPM: per-class softmax probabilities over 18
%            channels, sums to 1 per voxel; argmax along the 4th axis
%            (minus 1) reproduces the default label volume.
%            SPM TPM (opts.classes='spm'): probabilities over 6 SPM12
%            channels in spm12/tpm/TPM.nii order (GM, WM, CSF, Bone,
%            Soft, Air); also sums to 1 per voxel.
%            Always returned; also written to outputfile if one was
%            provided.
%
% Examples
%
%   % --- Basic file -> file, single-fold, CPU auto-detect ----------------
%   siamize('input.nii.gz', 'labels.nii.gz');
%
%   % --- Full 5-fold ensemble, verbose progress, CUDA EP -----------------
%   siamize('input.nii.gz', 'labels.nii.gz', 0:4, ...
%           'compute', 'cuda', 'verbose', true);
%
%   % --- Multi-GPU host: pick GPU 1 of N (see `nvidia-smi`) --------------
%   siamize('input.nii.gz', 'labels.nii.gz', 0:4, ...
%           'compute', 'cuda', 'gpu', 1);
%
%   % --- Tight-VRAM 8 GB consumer card: smaller patch + lean cuDNN -------
%   siamize('input.nii.gz', 'labels.nii.gz', 0:4, ...
%           'compute', 'cuda', ...
%           'cudnn_max_workspace', 0, 'arena_extend', 'same', ...
%           'patch', [192 192 128]);
%
%   % --- Throttle CPU usage to 4 intra-op threads ------------------------
%   siamize('input.nii.gz', 'labels.nii.gz', 0:4, ...
%           'compute', 'cpu', 'thread', 4);
%
%   % --- Cross-format I/O: read .nii.gz, write binary JNIfTI -------------
%   siamize('input.nii.gz', 'labels.bnii', 0:4);
%
%   % --- In-memory: jnifti struct in, jnifti struct out ------------------
%   nii_in  = loadnifti('input.nii.gz');
%   nii_out = siamize(nii_in, 0:4, 'compute', 'cuda');
%   % nii_out.NIFTIData is uint8 [X Y Z]; nii_out.NIFTIHeader cloned from nii_in.
%
%   % --- Bare 3D array in, default centered affine synthesized -----------
%   nii_out = siamize(my_volume);           % single-fold fold_0 by default
%   nii_out = siamize(my_volume, 0:4);      % full ensemble
%
%   % --- 4D tissue probability map output instead of labels --------------
%   nii_tpm = siamize('input.nii.gz', 0:4, 'tpm', true);
%   % size(nii_tpm.NIFTIData) -> [X Y Z 18], class single (float32).
%
%   % --- TPM with softer (temperature-scaled) softmax --------------------
%   nii_tpm = siamize('input.nii.gz', 0:4, 'tpm', true, 'tpm_t', 1.5);
%
%   % --- Write TPM straight to disk --------------------------------------
%   siamize('input.nii.gz', 'tpm.nii.gz', 0:4, ...
%           'compute', 'cuda', 'tpm', true);
%
%   % --- Smaller-on-disk binary JNIfTI for large 4D TPM outputs ----------
%   siamize('input.nii.gz', 'tpm.bnii', 0:4, ...
%           'compute', 'cuda', 'tpm', true);
%
%   % --- Mix shortcut digits and explicit fold paths in `models` ---------
%   siamize('input.nii.gz', 'labels.nii.gz', ...
%           {'0', '2', '/abs/path/fold_4_fp16.onnx'}, ...
%           'compute', 'cuda');
%
%   % --- TensorRT EP path (heavy first-run engine build, fast after) -----
%   siamize('input.nii.gz', 'labels.nii.gz', 0, ...
%           'compute', 'tensorrt', ...
%           'trt_cache', '~/.cache/siamize/trt');
%
% See also: siamex, loadjd, savejd, loadnifti, jnii2nii, savejnifti
% (https://github.com/NeuroJSON/jsonlab).
%
% siamize project: https://github.com/NeuroJSON/siamize
% SIAM paper:      https://arxiv.org/abs/2605.02737

siamize_ensure_jsonlab_();
[img, affine, src, outputfile, models, opts] = siamize_parse_inputs_(varargin{:});

% Compile-time backend the MEX was built against ('ort' or 'mnn').
% This drives three downstream choices:
%   1. fold-shortcut filename:  fold_<N>_fp16.onnx (ORT) vs
%                               fold_<N>_fp16.mnn (MNN, served at
%                               doc=mnn_f16 on NeuroJSON; fold_<N>_fp32.mnn
%                               from doc=mnn_n3d also works).
%   2. cache subdirectory:      $SIAMIZE_CACHE_DIR/ (ORT default
%                               variant) vs $SIAMIZE_CACHE_DIR/mnn_f16/
%                               (mnn_n3d/ for the _fp32.mnn files).
%   3. NeuroJSON URL doc=:      'dynshape' vs 'mnn_f16' ('mnn_n3d').
% siamize_resolve_model_ honors all three via the bk struct passed in.
bk = siamize_backend_config_();

if isempty(models)
    models = {bk.default_basename};
elseif isnumeric(models)
    nums = models(:);
    models = cell(numel(nums), 1);
    for k = 1:numel(nums)
        n = double(nums(k));
        if n < 0 || n > 9 || n ~= round(n)
            error('siamize:models', ...
                  'numeric model index must be an integer 0..9, got %g', n);
        end
        models{k} = sprintf('fold_%d%s', n, bk.ext);
    end
elseif ischar(models)
    parts = strsplit(strtrim(models), ',');
    models = cell(numel(parts), 1);
    for k = 1:numel(parts)
        models{k} = siamize_expand_fold_(strtrim(parts{k}), bk);
    end
elseif iscell(models)
    for k = 1:numel(models)
        if ~ischar(models{k})
            error('siamize:models', ...
                  'cell entry %d must be a char string', k);
        end
        models{k} = siamize_expand_fold_(strtrim(models{k}), bk);
    end
else
    error('siamize:models', ...
          'models must be [] | numeric | char | cellstr');
end
if ~iscellstr(models)
    error('siamize:models', 'models must resolve to a cellstr');
end

% SIAM v0.4 (opts.siam = 0.4): one file per stage and fold,
% v04_cascade_fold_<N>* (final stage) and v04_lowres_fold_<N>* (first stage,
% passed to the MEX as opts.models_lowres); opts.lowres = 1 runs the 1 mm
% first stage only. Bare fold_<N>* names (the digit shortcuts) are renamed.
siamv = jsonopt('siam', 0.3, opts);
if ischar(siamv)
    siamv = str2double(regexprep(siamv, '^v', ''));
end
if siamv == 4 || abs(siamv - 0.4) < 1e-6
    lowres = logical(jsonopt('lowres', false, opts));
    lowmodels = cell(size(models));
    for k = 1:numel(models)
        [d, b, e] = fileparts(models{k});
        if strncmp(b, 'fold_', 5)
            b = ['v04_cascade_', b];
        end
        lowmodels{k} = fullfile(d, [strrep(b, 'v04_cascade_', 'v04_lowres_'), e]);
        if lowres
            models{k} = lowmodels{k};
        else
            models{k} = fullfile(d, [b, e]);
        end
    end
    opts.siam = 0.4;
    if ~lowres
        opts.models_lowres = cell(size(lowmodels));
        for k = 1:numel(lowmodels)
            opts.models_lowres{k} = siamize_resolve_model_(lowmodels{k}, opts, bk);
        end
    end
end

resolved = cell(size(models));
for k = 1:numel(models)
    resolved{k} = siamize_resolve_model_(models{k}, opts, bk);
end

here = fileparts(mfilename('fullpath'));
if ~isempty(here) && exist(fullfile(here, ['siamex.', mexext]), 'file') == 3
    if ~ismember(here, regexp(path, pathsep, 'split'))
        addpath(here);
    end
end

% siamex returns:
%   - first output: ndarray whose dtype/rank depends on opts.tpm:
%       opts.tpm = false (default) -> 3D uint8 labels
%       opts.tpm = true            -> 4D float32 tissue probability map
%   - second output (only emitted when opts.upsample is true): the 4x4
%       affine for the upsampled canonical-RAS grid. Without
%       opts.upsample the output sits on the input grid, so the input
%       affine is correct and only one output is requested.
%   - third output (opts.parcel = 'dk', not merged): the DK map on the
%       labels' grid.
upsample = isfield(opts, 'upsample') && opts.upsample;
want_dk = isfield(opts, 'parcel') && ~isempty(opts.parcel) ...
          && ~(isfield(opts, 'parcel_merge') && opts.parcel_merge);
dk = [];
if want_dk
    [data, affine_up, dkdata] = siamex(img, affine, resolved, opts);
elseif upsample
    [data, affine_up] = siamex(img, affine, resolved, opts);
else
    data = siamex(img, affine, resolved, opts);
end

% Wrap as a jnifti struct so the caller gets a header alongside the
% data. The header is cloned from the input's NIFTIHeader when
% available (file/jnifti/readnifti input); otherwise jnifticreate
% synthesizes a minimal one. The working affine is written in for
% consistency. In opts.upsample mode the output sits on the larger
% canonical-RAS grid, so we overwrite with the affine the MEX
% returned for that grid (the input affine no longer applies).
if isstruct(src) && isfield(src, 'NIFTIHeader')
    nii = src;
    nii.NIFTIData = data;
    if isfield(nii.NIFTIHeader, 'Affine')
        if upsample
            nii.NIFTIHeader.Affine = affine_up;
        else
            nii.NIFTIHeader.Affine = affine;
        end
    end
else
    nii = jnifticreate(data);
    if upsample
        nii.NIFTIHeader.Affine = affine_up;
    else
        nii.NIFTIHeader.Affine = affine;
    end
end

% Attach a JGIFTI-style LabelTable to NIFTIHeader._DataInfo_.LabelTable
% when the class set is recognized (default SIAM v0.3 = 18 classes,
% or opts.classes='spm' = 6 SPM bins). Applies to BOTH labelmap and
% TPM output: for labels each integer key is a label ID, for TPM
% each key indexes a channel of the (X,Y,Z,C) volume; the spec is
% the same either way. MATLAB field names can't start with
% underscore, so the JSON key "_DataInfo_" is stored as the hex-
% encoded field 'x0x5F_DataInfo_'; jsonlab's savejson decodes it
% back to "_DataInfo_" on serialize. Integer keys likewise can't
% lead with a digit, so each entry key is stored as 'x0x3{0..9}_'
% / etc (jsonlab decodes back to "0", "1", ...). Viewers that
% honour the JGIFTI LabelTable spec render anatomical names +
% per-tissue colors.
tbl = siamize_label_table_(opts);
if isfield(opts, 'parcel_merge') && opts.parcel_merge && ~isempty(fieldnames(tbl))
    % the DK regions, at 100 + their DK index (the MEX's compiled-in table)
    reg = siamex('dklabels');
    for k = 1:numel(reg)
        tbl.(encodevarname(num2str(100 + reg(k).DKIndex))) = reg(k);
    end
end
if ~isempty(fieldnames(tbl))
    if isfield(nii.NIFTIHeader, 'x0x5F_DataInfo_')
        info = nii.NIFTIHeader.x0x5F_DataInfo_;
    else
        info = struct();
    end
    info.LabelTable = tbl;
    nii.NIFTIHeader.x0x5F_DataInfo_ = info;
end

% opts.parcel = 'dk': the DK map, with the labels' header and its own LabelTable
if want_dk
    dk = nii;
    dk.NIFTIData = dkdata;
    dktbl = struct();
    dktbl.(encodevarname('0')) = struct('Label', 'Background', 'Name', 'Background', ...
                                        'RGBA', single([0 0 0 0]));
    reg = siamex('dklabels');
    for k = 1:numel(reg)
        dktbl.(encodevarname(num2str(reg(k).DKIndex))) = reg(k);
    end
    if isfield(dk.NIFTIHeader, 'x0x5F_DataInfo_')
        info = dk.NIFTIHeader.x0x5F_DataInfo_;
    else
        info = struct();
    end
    info.LabelTable = dktbl;
    dk.NIFTIHeader.x0x5F_DataInfo_ = info;
end

if ~isempty(outputfile)
    siamize_write_output_(nii, outputfile);
    if want_dk   % <output>_dk.<ext>, as the CLI
        dkfile = regexprep(outputfile, '(\.nii\.gz|\.nii|\.jnii|\.bnii)$', '_dk$1', 'ignorecase');
        siamize_write_output_(dk, dkfile);
    end
end
end

function siamize_ensure_jsonlab_()
% SIAMIZE_ENSURE_JSONLAB_  Add bundled jsonlab to path if loadjd is missing.
if exist('loadjd', 'file') == 2
    return
end
here = fileparts(mfilename('fullpath'));
jl = fullfile(here, 'jsonlab');
if exist(jl, 'dir') == 7
    addpath(jl);
end
end

function [img, affine, src, outputfile, models, opts] = siamize_parse_inputs_(varargin)
% SIAMIZE_PARSE_INPUTS_  Normalize flexible inputs into (img, affine, src, outputfile, models, opts).
%   src is the jnifti source struct used as a header template when
%   writing to outputfile; struct() if not available (bare-array input).
if nargin < 1
    error('siamize:nargin', ...
          ['usage: siamize(input [, outputfile, models, opts]) or '...
           'siamize(img, affine [, outputfile, models, opts])']);
end

in = varargin{1};
if isa(in, 'string') && isscalar(in)
    in = char(in);
end

outputfile = '';
models = [];
opts = [];
src = struct();

if ischar(in)
    if exist('loadjd', 'file') ~= 2
        error('siamize:nojsonlab', ...
              ['loadjd() not found. Install jsonlab '...
               '(https://github.com/NeuroJSON/jsonlab) or run '...
               '`git submodule update --init` so matlab/jsonlab is populated.']);
    end
    nii = loadjd(in);
    if ~isstruct(nii) || ~isfield(nii, 'NIFTIData')
        error('siamize:badload', ...
              'loadjd(%s) did not return a jnifti struct (got %s)', ...
              in, class(nii));
    end
    img = nii.NIFTIData;
    if isfield(nii, 'NIFTIHeader') && isfield(nii.NIFTIHeader, 'Affine')
        affine = double(nii.NIFTIHeader.Affine);
    else
        affine = siamize_default_affine_(size(img));
    end
    src = nii;
    rest = varargin(2:end);
elseif isstruct(in)
    if isfield(in, 'NIFTIData')
        img = in.NIFTIData;
        if isfield(in, 'NIFTIHeader') && isfield(in.NIFTIHeader, 'Affine')
            affine = double(in.NIFTIHeader.Affine);
        else
            affine = siamize_default_affine_(size(img));
        end
        src = in;
    elseif isfield(in, 'img') && isfield(in, 'hdr')
        img = in.img;
        affine = siamize_affine_from_niihdr_(in);
        try
            src = niiheader2jnii(in);
            src.NIFTIData = img;
        catch
            src = struct();
        end
    else
        error('siamize:struct', ...
              ['struct input must be a jnifti struct (.NIFTIData) '...
               'or a readnifti-style struct (.img + .hdr); '...
               'got fields: %s'], ...
              strjoin(fieldnames(in), ','));
    end
    rest = varargin(2:end);
elseif isnumeric(in)
    img = in;
    if nargin >= 2 && siamize_is_affine_arg_(varargin{2})
        affine = double(varargin{2});
        rest = varargin(3:end);
    else
        affine = siamize_default_affine_(size(img));
        rest = varargin(2:end);
    end
else
    error('siamize:input', ...
          ['first input must be a file path (char), a jnifti '...
           'struct (.NIFTIData / .NIFTIHeader), a readnifti-style '...
           'struct (.img / .hdr), or a numeric 3D array']);
end

% Optional output filename: char matching a known image extension.
if numel(rest) >= 1 && siamize_is_image_filename_(rest{1})
    outputfile = rest{1};
    rest = rest(2:end);
end

if numel(rest) >= 1
    models = rest{1};
end

% Everything after `models` is the options bag. Built with jsonlab's
% `varargin2struct` so callers can mix:
%     a single struct:                       siamize(in, out, 0, struct('compute','cuda'))
%     'param', value pairs:                  siamize(in, out, 0, 'compute','cuda','verbose',1)
%     a struct + name/value overrides:       siamize(in, out, 0, defs, 'verbose', 1)
%     nothing (empty opts):                  siamize(in, out, 0)
opts_args = rest(2:end);
opts = varargin2struct(opts_args{:});
end

function tbl = siamize_label_table_(opts)
% SIAMIZE_LABEL_TABLE_  Build a JGIFTI-style LabelTable struct.
%   Returns an object-form LabelTable (struct keyed by hex-encoded
%   integer label IDs that jsonlab decodes back to "0", "1", ... on
%   serialize). Two presets are supported today:
%     - SIAM v0.3 18-class default (no opts.classes, or
%       opts.classes==18): full anatomical dictionary from
%       label_siamV03_.json with FreeSurfer-inspired colors.
%     - SPM 6-class (opts.classes=='spm'): GM, WM, CSF, Bone, Soft,
%       Air -- for a label map keyed by value, Air the background 0
%       (GM 1, WM 2, CSF 3, Bone 4, Soft 5); for the TPM (opts.tpm)
%       keyed by channel, in spm12/tpm/TPM.nii order.
%   Returns an empty struct() for any other class set; the caller
%   should then omit LabelTable so viewers fall back to defaults.
%   Per JGIFTI rules, the background/Air entry uses alpha=0
%   (transparent) to mark it as unassigned.

if isfield(opts, 'classes') && ischar(opts.classes) ...
        && strcmpi(opts.classes, 'spm')
    names  = {'GM', 'WM', 'CSF', 'Bone', 'Soft', 'Air'};
    colors = {[0.700 0.700 0.700 1.0]; ...
              [0.950 0.950 0.950 1.0]; ...
              [0.000 0.600 0.900 1.0]; ...
              [0.900 0.850 0.550 1.0]; ...
              [0.950 0.750 0.650 1.0]; ...
              [0.000 0.000 0.000 0.0]};
    if isfield(opts, 'tpm') && opts.tpm
        ids = 0:5;                % TPM channels: spm12's order
    else
        ids = [1 2 3 4 5 0];      % label values: Air the background
    end
elseif ~isfield(opts, 'classes') ...
        || (isnumeric(opts.classes) && opts.classes == 18)
    names  = {'background', 'GM', 'WM', 'CSF', 'CSFv', 'cerGM', ...
              'Thal', 'Pal', 'Put', 'Caud', 'Accu', 'Amyg', 'Hippo', ...
              'Dura', 'vascular', 'Skull', 'Head', 'Anomalies'};
    colors = {[0.000 0.000 0.000 0.0]; ...
              [0.700 0.700 0.700 1.0]; [0.950 0.950 0.950 1.0]; ...
              [0.000 0.600 0.900 1.0]; [0.000 0.300 0.700 1.0]; ...
              [0.550 0.550 0.550 1.0]; [0.800 0.400 0.300 1.0]; ...
              [0.950 0.600 0.100 1.0]; [0.700 0.200 0.200 1.0]; ...
              [0.950 0.850 0.200 1.0]; [0.550 0.350 0.200 1.0]; ...
              [0.450 0.850 0.450 1.0]; [0.150 0.550 0.200 1.0]; ...
              [0.700 0.600 0.400 1.0]; [0.800 0.050 0.050 1.0]; ...
              [0.900 0.850 0.550 1.0]; [0.950 0.750 0.650 1.0]; ...
              [1.000 0.000 1.000 1.0]};
    ids = 0:17;
else
    tbl = struct();
    return;
end

tbl = struct();
for k = 1:numel(ids)
    key = encodevarname(num2str(ids(k)));
    entry = struct('Label', names{k}, 'RGBA', single(colors{k}));
    tbl.(key) = entry;
end
end

function siamize_write_output_(nii, outputfile)
% SIAMIZE_WRITE_OUTPUT_  Save a jnifti struct to a .nii(.gz) / .jnii / .bnii file.
%   The struct already carries the (possibly inherited) NIFTIHeader and
%   NIFTIData; this just dispatches to the right writer based on
%   extension. Handles both 3D (uint8 labels) and 4D (float32 TPM) data.
if ~isempty(regexpi(outputfile, '\.nii(\.gz)?$', 'once'))
    jnii2nii(nii, outputfile);
elseif ~isempty(regexpi(outputfile, '\.(jnii|bnii)$', 'once'))
    savejnifti(nii, outputfile);
else
    error('siamize:outext', ...
          ['unsupported output extension: %s (expected '...
           '.nii / .nii.gz / .jnii / .bnii)'], outputfile);
end
end

function tf = siamize_is_image_filename_(s)
% SIAMIZE_IS_IMAGE_FILENAME_  True if s names a NIfTI / JNIfTI file by extension.
tf = ischar(s) && ~isempty(regexpi(s, '\.(nii(\.gz)?|jnii|bnii)$', 'once'));
end

function tf = siamize_is_affine_arg_(x)
% SIAMIZE_IS_AFFINE_ARG_  Numeric 3x4 or 4x4 -> treat as an affine.
tf = isnumeric(x) && (isequal(size(x), [3, 4]) || isequal(size(x), [4, 4]));
end

function A = siamize_affine_from_niihdr_(nii)
% SIAMIZE_AFFINE_FROM_NIIHDR_  Extract a 3x4 RAS affine from a readnifti-style struct.
hdr = nii.hdr;
has_sform = isfield(hdr, 'srow_x') && isfield(hdr, 'srow_y') && isfield(hdr, 'srow_z');
if has_sform
    rows = double([hdr.srow_x(:)'; hdr.srow_y(:)'; hdr.srow_z(:)']);
    if any(rows(:) ~= 0)
        A = rows;
        return
    end
end
A = siamize_default_affine_(size(nii.img));
end

function A = siamize_default_affine_(sz)
% SIAMIZE_DEFAULT_AFFINE_  Identity rotation, translation centers the volume.
if numel(sz) < 3
    error('siamize:shape', 'input volume must be 3D');
end
Nx = double(sz(1));
Ny = double(sz(2));
Nz = double(sz(3));
A = single([1, 0, 0, -(Nx - 1) / 2
            0, 1, 0, -(Ny - 1) / 2
            0, 0, 1, -(Nz - 1) / 2]);
end

function s = siamize_expand_fold_(s, bk)
% SIAMIZE_EXPAND_FOLD_  '0'..'9' -> 'fold_<N>_<ext>' per the active backend.
%   For SIAMIZE_BACKEND=ort the extension is '_fp16.onnx' (default);
%   for SIAMIZE_BACKEND=mnn it is '_fp16.mnn'. Pass through otherwise.
if nargin < 2
    bk = siamize_backend_config_();
end
if numel(s) == 1 && s >= '0' && s <= '9'
    s = sprintf('fold_%s%s', s, bk.ext);
end
end

function bk = siamize_backend_config_()
% SIAMIZE_BACKEND_CONFIG_  Compile-time backend the MEX was built against.
%   Returns a struct with .name ('ort' or 'mnn'), .ext (the fold-file
%   suffix, including the dot), .default_basename, .cache_subdir
%   (relative to $SIAMIZE_CACHE_DIR), and .url_doc (NeuroJSON doc=
%   value). Cached in a persistent so subsequent calls are free.
persistent CACHED
if ~isempty(CACHED)
    bk = CACHED;
    return
end

% Make sure siamex is on the path. The auto-addpath block lower in
% siamize() runs only after the model list is built, so we replicate
% the same lookup here.
here = fileparts(mfilename('fullpath'));
if ~isempty(here) && exist(fullfile(here, ['siamex.', mexext]), 'file') == 3
    if ~ismember(here, regexp(path, pathsep, 'split'))
        addpath(here);
    end
end

name = 'ort';
try
    if exist('siamex', 'file') == 3
        name = siamex('backend');
    end
catch
    % Older MEX without the 'backend' query: default to ORT, which
    % matches the legacy semantics of this file.
    name = 'ort';
end

bk = struct();
bk.name = name;
if strcmp(name, 'mnn')
    bk.ext              = '_fp16.mnn';
    bk.default_basename = 'fold_0_fp16.mnn';
    bk.cache_subdir     = 'mnn_f16';
    bk.url_doc          = 'mnn_f16';
else
    bk.ext              = '_fp16.onnx';
    bk.default_basename = 'fold_0_fp16.onnx';
    bk.cache_subdir     = '';
    bk.url_doc          = 'dynshape';
end
CACHED = bk;
end

function p = siamize_resolve_model_(spec, opts, bk)
% SIAMIZE_RESOLVE_MODEL_ Locate or download a fold file (ORT or MNN).
if nargin < 3
    bk = siamize_backend_config_();
end
if exist(spec, 'file') == 2
    p = spec;
    return
end
% the fp32 .mnn files live in their own doc (mnn_n3d), as in weights.cpp
if strcmp(bk.name, 'mnn') && numel(spec) > 9 && strcmp(spec(end-8:end), '_fp32.mnn')
    bk.cache_subdir = 'mnn_n3d';
    bk.url_doc      = 'mnn_n3d';
end

cachedir = getenv('SIAMIZE_CACHE_DIR');
if isempty(cachedir)
    if ispc
        base = getenv('LOCALAPPDATA');
        if isempty(base)
            base = getenv('USERPROFILE');
        end
        cachedir = fullfile(base, 'siamize', 'models');
    else
        cachedir = fullfile(getenv('HOME'), '.cache', 'siamize', 'models');
    end
end
% Per-backend cache subdir mirrors weights.cpp's variant_str() so the
% CLI binary and the MEX share the same on-disk cache layout.
if ~isempty(bk.cache_subdir)
    cachedir = fullfile(cachedir, bk.cache_subdir);
end

[~, name, ext] = fileparts(spec);
basename = [name, ext];
p = fullfile(cachedir, basename);
if exist(p, 'file') == 2
    return
end

if ~exist(cachedir, 'dir')
    mkdir(cachedir);
end

% NeuroJSON URL prefix; the filename is appended directly (no `/`
% separator) since the prefix ends with `&file=`. The doc= value
% depends on the backend the MEX was built against -- 'dynshape' for
% the fp16 .onnx folds (ORT), 'mnn_f16' ('mnn_n3d' for _fp32) for the native-Conv3D .mnn
% folds (MNN). Mirrors weights.cpp's default_weights_url().
urlbase = getenv('SIAMIZE_WEIGHTS_BASE_URL');
if isempty(urlbase)
    db = 'siam_v03';
    if strncmp(basename, 'v04_', 4)      % SIAM v0.4 files: their own database
        db = 'siam_v04';
    end
    urlbase = ['https://neurojson.org/io/stat.cgi?action=get&db=', db, ...
               '&doc=', bk.url_doc, '&file='];
end

verbose = logical(jsonopt('verbose', false, opts));

url_gz = [urlbase, basename, '.gz'];
tmp_gz = [p, '.gz'];
fetched_gz = false;
try
    if verbose
        fprintf('siamize: fetching %s\n', url_gz);
    end
    urlwrite(url_gz, tmp_gz);
    % Verify gzip magic bytes (0x1F 0x8B) so we don't pass an HTML
    % error page through gunzip.
    fid = fopen(tmp_gz, 'rb');
    magic = fread(fid, 2, 'uint8');
    fclose(fid);
    if numel(magic) ~= 2 || magic(1) ~= 31 || magic(2) ~= 139
        error('siamize:notgzip', ...
              'response from %s is not a gzip file (got %d bytes starting %02x %02x)', ...
              url_gz, numel(magic), magic(1), magic(2));
    end
    gunzip(tmp_gz, cachedir);
    fetched_gz = true;
catch err
    if verbose
        fprintf('siamize: .gz path failed (%s); trying raw %s\n', err.message, bk.ext);
    end
end
if exist(tmp_gz, 'file')
    delete(tmp_gz);
end

if fetched_gz && exist(p, 'file') == 2
    return
end

% Fall back to the raw uncompressed URL.
url_raw = [urlbase, basename];
if verbose
    fprintf('siamize: fetching %s\n', url_raw);
end
urlwrite(url_raw, p);
if exist(p, 'file') ~= 2
    error('siamize:fetch', ...
          'could not locate or download %s\n  tried %s\n        %s', ...
          basename, url_gz, url_raw);
end
end
