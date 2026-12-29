/***************************************************************************//**
**  \mainpage siamize - native C++ port of SIAM full-head MRI/CT segmentation
**
**  \author    Qianqian Fang <q.fang at neu.edu>
**  \copyright Qianqian Fang, 2026
**
**  \section sref Reference:
**  \li \c (\b Valabregue2026) Romain Valabregue, Ikram Khemir, Eric Bardinet,
**         Francois Rousseau, Guillaume Auzias, Reuben Dorent, "SIAM: Head and
**         Brain MRI Segmentation from Few High-Quality Templates via Synthetic
**         Training," arXiv:2605.02737 (2026).
**         <a href="https://arxiv.org/abs/2605.02737">arxiv.org/abs/2605.02737</a>
**  \li \c (\b JGIFTI) The JGIFTI specification, Q. Fang, NeuroJSON project.
**         Defines the LabelTable schema attached at
**         NIFTIHeader._DataInfo_.LabelTable for labelmap output.
**         <a href="https://github.com/NeuroJSON/jgifti">https://github.com/NeuroJSON/jgifti</a>
**  \li \c (\b JNIfTI) The JNIfTI specification, Q. Fang, NeuroJSON project.
**         <a href="https://neurojson.org/jnifti">https://neurojson.org/jnifti</a>
**  \li \c (\b JData) The JData specification, Q. Fang, NeuroJSON project.
**         <a href="https://neurojson.org/jdata">https://neurojson.org/jdata</a>
**  \li \c (\b BJData) The Binary JData specification, Q. Fang, NeuroJSON project.
**         <a href="https://neurojson.org/bjdata">https://neurojson.org/bjdata</a>
**
**  \section slicense License
**          Apache License 2.0, see LICENSE for details
*******************************************************************************/

/***************************************************************************//**
\file    jnifti_io.cpp
\brief   JNIfTI (.jnii / .bnii) container reader / writer implementation

This translation unit implements siamize's JNIfTI I/O path. It mirrors
the NIfTI-1 functionality in nifti_io.cpp but emits / consumes JNIfTI
containers per https://neurojson.org/jnifti -- JData-annotated JSON
(.jnii, text) or BJData (.bnii, binary JSON). Parsing, writing, the JData
annotations and the codecs are jdai's (src/jdai/jdai.hpp, a single header;
https://github.com/NeuroJSON/jdai): the voxel data are stored as a JData
annotated array, compressed by the --jdata settings (jdai_opt.h): label maps
with slabelac by default, TPMs with zlib (optionally byte-shuffled).

The reader accepts every form jdai decodes (any codec it has, byte shuffle,
chunked arrays, uncompressed _ArrayData_, nested numeric lists) and the dtype
variety real-world NIfTI volumes carry (uint8 / int8 / int16 / uint16 / int32 /
uint32 / int64 / uint64 / float32 / float64), and converts to a column-major
(NIfTI X-fastest) float32 volume, which copy_reorient_to_canonical() then
turns into the (Z, Y, X) RAS layout the rest of siamize expects. The writer
hands jdai the volume as a column-major (X-fastest) N-D array; jdai stores it
in the default row-major (last-dim-fastest) order with its logical
_ArraySize_, as jsonlab's jdataencode does.
*******************************************************************************/

#include "jnifti_io.h"
#include "dkatlas_labels.h"
#include "orient.h"
#include "siam.h"

#include "jdai_opt.h"   // jdai (JSON / BJData / JData / codecs) and the --jdata settings

#include <algorithm>
#include <cmath>
#include <type_traits>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace siam {

using neurojson::jdata;

namespace {

/*******************************************************************************/
/*! \fn    template <typename T> jdai::DType dtype_of()
    \brief The jdai element type of a C++ scalar type (the writer's types)
*/
template <typename T> jdai::DType dtype_of();
template <> jdai::DType dtype_of<uint8_t>()  {
    return jdai::DType::UInt8;
}
template <> jdai::DType dtype_of<uint16_t>() {
    return jdai::DType::UInt16;
}
template <> jdai::DType dtype_of<float>()    {
    return jdai::DType::Single;
}

/*******************************************************************************/
/*! \fn    template <typename T> jdata volume_array(std::vector<T>&& v, const std::vector<int64_t>& shape)
    \brief An N-D array value of a column-major (X-fastest) volume buffer

    \param  v      the voxels, length prod(shape), NIfTI order (first axis fastest)
    \param  shape  N-D shape (X, Y, Z[, C])
*/
template <typename T>
jdata volume_array(const std::vector<T>& v, const std::vector<int64_t>& shape) {
    std::vector<std::uint64_t> dims(shape.begin(), shape.end());
    jdai::NDArray a = jdai::NDArray::make(dtype_of<T>(), dims, jdai::Order::ColMajor);
    std::memcpy(a.mutable_bytes(), v.data(), v.size() * sizeof(T));
    return jdata(std::move(a));
}


/*******************************************************************************/
/*! \fn    jdata build_label_table(ClassSet class_set, int num_classes, bool tpm)
    \brief Build a JGIFTI-style LabelTable for the labelmap output

    Constructs the per-class anatomical dictionary that goes into
    `NIFTIHeader._DataInfo_.LabelTable`. Follows the JGIFTI
    specification's object form (keyed by stringified integer label
    IDs) -- see
    https://github.com/NeuroJSON/jgifti/blob/main/JGIFTI_specification.md

    Each entry carries:
      - "Label": a one-word display token (e.g. "Hippocampus");
      - "Name":  the full anatomical name (e.g. "Cerebellar gray matter");
      - "SIAMLabel": the original (capitalization-normalized) SIAM v0.3
        token from label_siamV03_.json (e.g. "Hippo"), for provenance
        (SIAM presets only);
      - "RGBA":  normalized [0,1] color.

    Two presets are emitted today:

      - SIAM v0.4 (9 classes, CUSTOM_N AND num_classes == 9): its tissue
        classes (background, GM, Thal, deep_nuclei, WM, Cereb, CSF, Skull, Head).
      - SIAM v0.3 (18 classes, when class_set == CUSTOM_N AND
        num_classes == 18): the SIAM tissue dictionary from
        label_siamV03_.json (Background, GM, WM, CSF, CSFv, CerGM,
        Thal, Pal, Put, Caud, Accu, Amyg, Hippo, Dura, Vascular,
        Skull, Head, Anomalies).
      - SPM (6 classes, when class_set == SPM): for the label map Air 0
        (the background), GM 1, WM 2, CSF 3, Bone 4, Soft 5 (SPM6_LABEL);
        for the 4-D TPM (tpm) GM, WM, CSF, Bone, Soft, Air in
        spm12/tpm/TPM.nii channel order (no SIAMLabel).

    For other class sets we return an empty jdata::object() and the
    caller omits LabelTable entirely; viewers will then fall back to
    their default colormap. RGBA components are normalized floats in
    [0, 1]; "background"/"Air" entries use alpha=0 (transparent) per
    the JGIFTI rule for unassigned regions.

    \param  class_set     semantic label set selector
    \param  num_classes   total class count (only used to decide
                          whether to emit SIAM v0.3 names)
    \param  tpm           keyed by the 4-D TPM's channels (SPM: their order
                          differs from the label map's values)
    \return  LabelTable JSON object, or empty if the class set is
             unknown
*/
jdata build_label_table(ClassSet class_set, int num_classes, bool tpm = false) {
    // {label-id -> {"Label": name, "RGBA": [r,g,b,a]}}
    jdata tbl = jdata::object();

    // Label = one-word display token; Name = full anatomical name;
    // SIAMLabel = the original (capitalization-normalized) SIAM v0.3
    // token from label_siamV03_.json, for provenance. siam_label is
    // nullptr for non-SIAM sets (e.g. SPM), which then omit SIAMLabel.
    auto add = [&](int id, const char* label, const char* name,
                   const char* siam_label,
    float r, float g, float b, float a) {
        jdata entry = jdata::object();
        entry["Label"] = label;
        entry["Name"]  = name;

        if (siam_label) {
            entry["SIAMLabel"] = siam_label;
        }

        entry["RGBA"]  = jdata::array({r, g, b, a});   // (a list: small arrays stay uncompressed)
        tbl[std::to_string(id)] = entry;
    };

    if (class_set == ClassSet::SPM) {
        // The 4-D TPM: keyed by channel, in SPM12's TPM.nii order (GM, WM, CSF,
        // Bone, Soft, Air); the label map: keyed by value, Air the background 0
        // (SPM6_LABEL). Air keeps alpha=0 per JGIFTI "unassigned -> transparent".
        auto key = [&](int ch) {
            return tpm ? ch : static_cast<int>(SPM6_LABEL[ch]);
        };
        add(key(0), "GM",   "Gray matter",         nullptr, 0.700f, 0.700f, 0.700f, 1.0f);
        add(key(1), "WM",   "White matter",        nullptr, 0.950f, 0.950f, 0.950f, 1.0f);
        add(key(2), "CSF",  "Cerebrospinal fluid", nullptr, 0.000f, 0.600f, 0.900f, 1.0f);
        add(key(3), "Bone", "Bone",                nullptr, 0.900f, 0.850f, 0.550f, 1.0f);
        add(key(4), "Soft", "Soft tissue",         nullptr, 0.950f, 0.750f, 0.650f, 1.0f);
        add(key(5), "Air",  "Air",                 nullptr, 0.000f, 0.000f, 0.000f, 0.0f);
        return tbl;
    }

    if (class_set == ClassSet::CUSTOM_N && num_classes == 18) {
        // SIAM v0.3 anatomical dictionary, from label_siamV03_.json.
        // Background gets alpha=0; deep-gray nuclei get warm hues to
        // visually separate from cortical GM; CSF / CSFv get blue
        // variants; skull/head get bone/flesh tones; anomalies get
        // magenta for high-visibility QC.
        //   id  Label         Name                               SIAMLabel
        add( 0, "Background",  "Background",                       "Background", 0.000f, 0.000f, 0.000f, 0.0f);
        add( 1, "GM",          "Cerebral gray matter",             "GM",         0.700f, 0.700f, 0.700f, 1.0f);
        add( 2, "WM",          "Cerebral white matter",            "WM",         0.950f, 0.950f, 0.950f, 1.0f);
        add( 3, "CSF",         "Cerebrospinal fluid",              "CSF",        0.000f, 0.600f, 0.900f, 1.0f);
        add( 4, "CSFv",        "Ventricular cerebrospinal fluid",  "CSFv",       0.000f, 0.300f, 0.700f, 1.0f);
        add( 5, "CerebellumGM", "Cerebellar gray matter",          "CerGM",      0.550f, 0.550f, 0.550f, 1.0f);
        add( 6, "Thalamus",    "Thalamus",                         "Thal",       0.800f, 0.400f, 0.300f, 1.0f);
        add( 7, "Pallidum",    "Globus pallidus",                  "Pal",        0.950f, 0.600f, 0.100f, 1.0f);
        add( 8, "Putamen",     "Putamen",                          "Put",        0.700f, 0.200f, 0.200f, 1.0f);
        add( 9, "Caudate",     "Caudate nucleus",                  "Caud",       0.950f, 0.850f, 0.200f, 1.0f);
        add(10, "Accumbens",   "Nucleus accumbens",                "Accu",       0.550f, 0.350f, 0.200f, 1.0f);
        add(11, "Amygdala",    "Amygdala",                         "Amyg",       0.450f, 0.850f, 0.450f, 1.0f);
        add(12, "Hippocampus", "Hippocampus",                      "Hippo",      0.150f, 0.550f, 0.200f, 1.0f);
        add(13, "Dura",        "Dura mater",                       "Dura",       0.700f, 0.600f, 0.400f, 1.0f);
        add(14, "Vascular",    "Blood vessels",                    "Vascular",   0.800f, 0.050f, 0.050f, 1.0f);
        add(15, "Skull",       "Skull",                            "Skull",      0.900f, 0.850f, 0.550f, 1.0f);
        add(16, "Head",        "Extracranial soft tissue",         "Head",       0.950f, 0.750f, 0.650f, 1.0f);
        add(17, "Anomalies",   "Anomalies",                        "Anomalies",  1.000f, 0.000f, 1.000f, 1.0f);
        return tbl;
    }

    if (class_set == ClassSet::CUSTOM_N && num_classes == 9) {
        // SIAM v0.4 tissue classes (Dataset782 dataset.json); colors as the
        // v0.3 classes they merge. Cereb is the whole cerebellum, GM includes
        // amygdala and hippocampus, deep_nuclei the basal ganglia.
        //   id  Label         Name                               SIAMLabel
        add( 0, "Background",  "Background",                       "background",  0.000f, 0.000f, 0.000f, 0.0f);
        add( 1, "GM",          "Cerebral gray matter",             "GM",          0.700f, 0.700f, 0.700f, 1.0f);
        add( 2, "Thalamus",    "Thalamus",                         "Thal",        0.800f, 0.400f, 0.300f, 1.0f);
        add( 3, "DeepNuclei",  "Deep gray nuclei (basal ganglia)", "deep_nuclei", 0.950f, 0.600f, 0.100f, 1.0f);
        add( 4, "WM",          "Cerebral white matter",            "WM",          0.950f, 0.950f, 0.950f, 1.0f);
        add( 5, "Cerebellum",  "Cerebellum",                       "Cereb",       0.550f, 0.550f, 0.550f, 1.0f);
        add( 6, "CSF",         "Cerebrospinal fluid",              "CSF",         0.000f, 0.600f, 0.900f, 1.0f);
        add( 7, "Skull",       "Skull",                            "Skull",       0.900f, 0.850f, 0.550f, 1.0f);
        add( 8, "Head",        "Extracranial soft tissue",         "Head",        0.950f, 0.750f, 0.650f, 1.0f);
        return tbl;
    }

    if (class_set == ClassSet::DK) {
        // --parcel dk: the 68 Desikan-Killiany cortical regions (brainchop's
        // DKatlas indices and colours); Label the DK token, Name readable
        // ("ctx-lh-precentral" -> "Left precentral"), FreeSurferID its
        // FreeSurferColorLUT code (the voxels keep the uint8 index)
        add(0, "Background", "Background", nullptr, 0.0f, 0.0f, 0.0f, 0.0f);

        for (int id = 1; id <= 68; ++id) {
            const std::string tok = kDKNames[id];
            const std::string name = std::string(tok.compare(0, 7, "ctx-lh-") == 0 ? "Left " : "Right ") + tok.substr(7);
            add(id, kDKNames[id], name.c_str(), nullptr, kDKRGB[id][0] / 255.0f, kDKRGB[id][1] / 255.0f,
                kDKRGB[id][2] / 255.0f, 1.0f);
            tbl[std::to_string(id)]["FreeSurferID"] = kDKFreeSurfer[id];   // (its FreeSurferColorLUT code)
        }

        return tbl;
    }

    // Unknown class set / count -> caller omits LabelTable.
    return jdata::object();
}

/*******************************************************************************/
/*! \fn    jdata build_header(const NiftiImage& src, const std::vector<int64_t>& dim, bool binary)
    \brief Build the JNIfTI `NIFTIHeader` sub-object for the output file

    Carries the input image's affine and voxel size into the output
    header so downstream readers see the same spatial metadata the
    original NIfTI carried. Affine is a 3x4 matrix: a nested list in
    .jnii, a 2-D typed array in .bnii (the forms jsonlab writes; the
    reader also accepts the JData annotated form).

    \param  src  source NiftiImage (provides affine_orig)
    \param  dim  output volume shape (3D for labelmaps, 4D for TPM)
    \param  binary  for a .bnii file
    \return      a NIFTIHeader object
*/
jdata build_header(const NiftiImage& src, const std::vector<int64_t>& dim, bool binary) {
    jdata h = jdata::object();
    h["NIIHeaderSize"] = 348;
    h["Dim"]           = jdata::list(dim);

    // a 3x4 matrix: nested lists in JSON, one 2-D typed array in BJData (as jsonlab
    // writes them; jsonlab 2.9.8 reads a BJData list of typed rows back transposed)
    if (binary) {
        jdai::NDArray aff = jdai::NDArray::make(jdai::DType::Double, {3, 4});

        for (int k = 0; k < 12; ++k) {
            aff.mutable_data<double>()[k] = src.affine_orig[k];
        }

        h["Affine"] = jdata(std::move(aff));
    } else {
        jdata aff = jdata::array();

        for (int r = 0; r < 3; ++r) {
            jdata row = jdata::array();

            for (int c = 0; c < 4; ++c) {
                row.push_back(static_cast<double>(src.affine_orig[r * 4 + c]));
            }

            aff.push_back(row);
        }

        h["Affine"] = aff;
    }

    auto col_norm = [&](int c) {
        const auto& A = src.affine_orig;
        return std::sqrt(A[0 * 4 + c] * A[0 * 4 + c]
                         + A[1 * 4 + c] * A[1 * 4 + c]
                         + A[2 * 4 + c] * A[2 * 4 + c]);
    };
    h["VoxelSize"] = jdata::array({
        static_cast<float>(col_norm(0)),
        static_cast<float>(col_norm(1)),
        static_cast<float>(col_norm(2))
    });
    h["DataType"] = (dim.size() == 4) ? std::string("single") : std::string("uint8");
    h["BitDepth"] = (dim.size() == 4) ? 32 : 8;
    return h;
}

/*******************************************************************************/
/*! \fn    void write_jnifti_root(const std::string& path, const jdata& j, bool binary,
                                  const std::string& zip, int shuffle)
    \brief Write the root object: compact JSON text (.jnii, base64 payloads) or BJData (.bnii)

    \param  zip      the codec of the voxel data unless --jdata zip= names one
    \param  shuffle  the byte shuffle unless --jdata shuffle= sets one (0: none, -1: by element size)
*/
void write_jnifti_root(const std::string& path, const jdata& j, bool binary,
                       const std::string& zip, int shuffle) {
    jdai::SaveOptions o = jdopt::save_options(zip, shuffle);
    o.format = binary ? jdai::Format::BJData : jdai::Format::JSON;

    try {
        jdai::save(path, j, o);
    } catch (const std::exception& e) {
        throw std::runtime_error("failed to write " + path + ": " + e.what());
    }
}

/*******************************************************************************/
/*! \fn    std::array<float, 16> extract_affine(const jdata& nii_header)
    \brief Extract a 4x4 row-major affine from `NIFTIHeader.Affine`

    JNIfTI files written by different tools encode the affine as a nested
    list `[[r0c0..r0c3], [r1...], [r2...]]` (jsonlab's text path, siamize)
    or as a JData annotated matrix (jsonlab's BJData path); jdai decodes the
    latter (and, as the file is read with numeric_arrays, the former too) to
    an N-D array. Missing rows (a 3x4 affine) are interpreted as having an
    implicit `[0, 0, 0, 1]` bottom row.

    \param  nii_header  the parsed `NIFTIHeader` object
    \return             the affine as a 16-element row-major std::array
*/
std::array<float, 16> extract_affine(const jdata& nii_header) {
    std::array<float, 16> a{};
    a[0] = a[5] = a[10] = a[15] = 1.0f;

    const jdata* A = nii_header.is_object() ? nii_header.find("Affine") : nullptr;

    if (!A) {
        throw std::runtime_error("NIFTIHeader.Affine missing in JNIfTI input");
    }

    if (A->is_ndarray()) {
        const jdai::NDArray m = A->nd().to_order(jdai::Order::RowMajor);

        if (m.dims.size() != 2 || (m.dims[0] != 3 && m.dims[0] != 4) || m.dims[1] != 4 || m.complex) {
            throw std::runtime_error("NIFTIHeader.Affine must be a 3x4 or 4x4 matrix");
        }

        for (std::uint64_t k = 0; k < m.numel(); ++k) {
            a[k] = static_cast<float>(m.get(k));
        }

        return a;
    }

    if (!A->is_array() || (A->size() != 3 && A->size() != 4)) {
        throw std::runtime_error(
            "NIFTIHeader.Affine must be a 3x4 or 4x4 nested list or a JData annotated matrix");
    }

    for (size_t r = 0; r < A->size(); ++r) {
        const jdata& row = (*A)[r];

        if (row.is_ndarray() && row.nd().numel() == 4) {
            for (size_t c = 0; c < 4; ++c) {
                a[r * 4 + c] = static_cast<float>(row.nd().get(c));
            }

            continue;
        }

        if (!row.is_array() || row.size() != 4) {
            throw std::runtime_error("NIFTIHeader.Affine row must be length-4 array");
        }

        for (size_t c = 0; c < 4; ++c) {
            a[r * 4 + c] = row[c].get<float>();
        }
    }

    return a;
}

/*******************************************************************************/
/*! \fn    template <typename SrcT> void to_float(const jdai::NDArray& a, std::vector<float>& out)
    \brief The elements of an array, in its memory order, as float32
*/
template <typename SrcT>
void to_float(const jdai::NDArray& a, std::vector<float>& out) {
    const SrcT* src = a.data<SrcT>();
    const int64_t n = static_cast<int64_t>(a.numel());
    out.resize(static_cast<size_t>(n));

    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; ++i) {
        out[i] = static_cast<float>(src[i]);
    }
}

/*******************************************************************************/
/*! \fn    std::vector<float> nifti_data_col_major(const jdata& nd, std::vector<int64_t>& shape)
    \brief `NIFTIData`, decoded by jdai, as a column-major (X-fastest) float32 buffer

    \param  nd     the decoded `NIFTIData` (an N-D array)
    \param  shape  output: the N-D shape (_ArraySize_)
*/
std::vector<float> nifti_data_col_major(const jdata& nd, std::vector<int64_t>& shape) {
    if (!nd.is_ndarray()) {
        throw std::runtime_error(
            "NIFTIData must be a JData annotated array (or a numeric nested list); got a "
            + std::string(nd.type_name()));
    }

    const jdai::NDArray a = nd.nd().to_order(jdai::Order::ColMajor);

    if (a.complex) {
        throw std::runtime_error("complex NIFTIData is not supported");
    }

    shape.assign(a.dims.begin(), a.dims.end());
    std::vector<float> out;

    switch (a.dtype) {
        case jdai::DType::UInt8:
        case jdai::DType::Bool:
        case jdai::DType::Byte:
        case jdai::DType::Char:
            to_float<uint8_t>(a, out);
            break;

        case jdai::DType::Int8:
            to_float<int8_t>(a, out);
            break;

        case jdai::DType::Int16:
            to_float<int16_t>(a, out);
            break;

        case jdai::DType::UInt16:
            to_float<uint16_t>(a, out);
            break;

        case jdai::DType::Int32:
            to_float<int32_t>(a, out);
            break;

        case jdai::DType::UInt32:
            to_float<uint32_t>(a, out);
            break;

        case jdai::DType::Int64:
            to_float<int64_t>(a, out);
            break;

        case jdai::DType::UInt64:
            to_float<uint64_t>(a, out);
            break;

        case jdai::DType::Single:
            to_float<float>(a, out);
            break;

        case jdai::DType::Double:
            to_float<double>(a, out);
            break;

        default:
            throw std::runtime_error(std::string("unsupported _ArrayType_ in JNIfTI input: ")
                                     + jdai::dtype_name(a.dtype));
    }

    return out;
}

}  // anonymous namespace

/* the tissue table plus the DK regions at DK_MERGE_OFFSET + index (--parcel-merge) */
static jdata merged_label_table(ClassSet class_set, int num_classes) {
    jdata t = build_label_table(class_set, num_classes);
    const jdata dk = build_label_table(ClassSet::DK, 69);

    for (int id = 1; id <= 68; ++id) {
        jdata e = dk[std::to_string(id)];
        e["DKIndex"] = id;
        t[std::to_string(DK_MERGE_OFFSET + id)] = e;
    }

    return t;
}

std::string label_table_json(ClassSet class_set, int num_classes, bool dk_merged, bool tpm) {
    const jdata t = dk_merged ? merged_label_table(class_set, num_classes) : build_label_table(class_set, num_classes, tpm);
    return t.empty() ? std::string() : jdata::object({{"LabelTable", t}}).dump();
}


/*******************************************************************************/
/*! \fn    void save_jnifti_labels(const std::string& path,
                                   const NiftiImage& src,
                                   const uint8_t* labels_zyx,
                                   const std::string& format)
    \brief Save a 3D uint8 labelmap as a JNIfTI container

    Reorients the canonical (Z, Y, X) labelmap back to the input
    file's native voxel axis order via copy_reorient_from_canonical,
    builds the NIFTIHeader/NIFTIData root, and writes it as either
    text JSON (.jnii) or BJData binary (.bnii); the labels are
    compressed with slabelac unless --jdata zip= names another codec.

    \param  path        destination file path
    \param  src         input NiftiImage providing affine + axis order
    \param  labels_zyx  canonical (Z, Y, X) labelmap, length cZ*cY*cX bytes
    \param  format      "jnii" (text JSON) or "bnii" (BJData binary)
*/
void save_jnifti_labels(const std::string& path,
                        const NiftiImage& src,
                        const uint8_t* labels_zyx,
                        const std::string& format,
                        ClassSet class_set,
                        int num_classes,
                        bool dk_merged) {
    bool binary = (format == "bnii");

    if (format != "jnii" && format != "bnii") {
        throw std::runtime_error(
            "save_jnifti_labels: format must be 'jnii' or 'bnii' (got '"
            + format + "')");
    }

    const int64_t X = src.shape_orig[0];
    const int64_t Y = src.shape_orig[1];
    const int64_t Z = src.shape_orig[2];
    std::array<int, 3> dst{}, sgn{};

    for (int i = 0; i < 3; ++i) {
        dst[i] = src.perm_canon_to_orig[i];
        sgn[i] = src.flip_canon[dst[i]];
    }

    std::vector<uint8_t> data_xyz(static_cast<size_t>(X) * Y * Z, 0);
    copy_reorient_from_canonical<uint8_t, uint8_t>(
        labels_zyx,
        src.volume.shape[0], src.volume.shape[1], src.volume.shape[2],
        X, Y, Z, dst, sgn,
        data_xyz.data());

    jdata root = jdata::object();
    root["NIFTIHeader"] = build_header(src, {X, Y, Z}, binary);

    // Attach JGIFTI-style LabelTable at NIFTIHeader._DataInfo_.LabelTable
    // when the class set is recognized (SIAM v0.3 18-class or SPM 6-class).
    // Viewers that honour the JGIFTI LabelTable spec will then render
    // anatomical names + per-tissue colors instead of a default colormap.
    jdata label_table = dk_merged ? merged_label_table(class_set, num_classes) : build_label_table(class_set, num_classes);

    if (!label_table.empty()) {
        jdata data_info = jdata::object();
        data_info["LabelTable"] = label_table;
        root["NIFTIHeader"]["_DataInfo_"] = data_info;
    }

    root["NIFTIData"] = volume_array<uint8_t>(data_xyz, {X, Y, Z});
    write_jnifti_root(path, root, binary, "slabelac", 0);
}



/*******************************************************************************/
/*! \fn    void save_jnifti_tpm(const std::string& path,
                                const NiftiImage& src,
                                const float* tpm_canon_czyx,
                                int64_t num_classes,
                                const std::string& format)
    \brief Save a 4D float32 tissue probability map as a JNIfTI container

    Same machinery as save_jnifti_labels but for the per-class softmax
    output. The source layout is channel-slowest (C, cZ, cY, cX) in
    canonical orientation; each channel is independently reoriented
    via copy_reorient_from_canonical and interleaved into a
    (X, Y, Z, C) volume before serialization. Compressed with zlib
    unless --jdata zip= names another codec.

    \param  path             destination file path
    \param  src              input NiftiImage whose header is reused
    \param  tpm_canon_czyx   channel-slowest TPM in canonical orientation
    \param  num_classes      number of channels (NIfTI dim[4])
    \param  format           "jnii" (text JSON) or "bnii" (BJData binary)
*/
void save_jnifti_tpm(const std::string& path,
                     const NiftiImage& src,
                     const float* tpm_canon_czyx,
                     int64_t num_classes,
                     const std::string& format,
                     ClassSet class_set,
                     bool shuffle,
                     int bits) {
    bool binary = (format == "bnii");

    if (bits != 32 && bits != 16 && bits != 8) {
        throw std::runtime_error("save_jnifti_tpm: bits must be 32, 16 or 8");
    }

    if (format != "jnii" && format != "bnii") {
        throw std::runtime_error(
            "save_jnifti_tpm: format must be 'jnii' or 'bnii' (got '"
            + format + "')");
    }

    const int64_t X = src.shape_orig[0];
    const int64_t Y = src.shape_orig[1];
    const int64_t Z = src.shape_orig[2];
    const int64_t cZ = src.volume.shape[0];
    const int64_t cY = src.volume.shape[1];
    const int64_t cX = src.volume.shape[2];
    const int64_t per_channel = X * Y * Z;
    const int64_t canon_per_channel = cZ * cY * cX;

    std::array<int, 3> dst{}, sgn{};

    for (int i = 0; i < 3; ++i) {
        dst[i] = src.perm_canon_to_orig[i];
        sgn[i] = src.flip_canon[dst[i]];
    }

    std::vector<float> data_xyzc(static_cast<size_t>(per_channel * num_classes), 0.0f);

    for (int64_t c = 0; c < num_classes; ++c) {
        copy_reorient_from_canonical<float, float>(
            tpm_canon_czyx + c * canon_per_channel,
            cZ, cY, cX,
            X, Y, Z, dst, sgn,
            data_xyzc.data() + c * per_channel);
    }

    jdata root = jdata::object();
    root["NIFTIHeader"] = build_header(src, {X, Y, Z, num_classes}, binary);

    // Attach JGIFTI-style LabelTable for the 4D TPM as well: each
    // channel of the (X, Y, Z, C) volume corresponds to one entry in
    // the table. The integer key matches the channel index. Same two
    // presets as the labelmap path -- SIAM v0.3 18-channel default
    // and SPM 6-channel for class_set==SPM.
    jdata label_table = build_label_table(class_set,
                                          static_cast<int>(num_classes), true);

    if (!label_table.empty()) {
        jdata data_info = jdata::object();
        data_info["LabelTable"] = label_table;
        root["NIFTIHeader"]["_DataInfo_"] = data_info;
    }

    const std::vector<int64_t> shape{X, Y, Z, num_classes};
    // --shuffle: JData _ArrayShuffle_ by the element size (per-byte plane regrouping,
    // ~1.5-2.5x smaller float32 TPMs: sign/exponent bytes form long runs). Off by
    // default for readers that do not yet understand _ArrayShuffle_ (jsonlab 2.9.8).
    const int sh = shuffle ? -1 : 0;

    if (bits == 32) {
        root["NIFTIData"] = volume_array<float>(data_xyzc, shape);
    } else {
        // Quantized TPM: q = round(p * (2^bits - 1)), p = q * ScaleSlope +
        // ScaleOffset (the JNIfTI names of NIfTI's scl_slope / scl_inter).
        // Most of a float32 TPM's bytes are the noise mantissas of p < 1e-6;
        // 16 bits (max error 7.7e-6, the argmax unchanged) are ~20x smaller
        // after compression.
        const float qmax = static_cast<float>((1u << bits) - 1u);
        root["NIFTIHeader"]["DataType"]    = bits == 16 ? "uint16" : "uint8";
        root["NIFTIHeader"]["BitDepth"]    = bits;
        root["NIFTIHeader"]["ScaleSlope"]  = 1.0f / qmax;
        root["NIFTIHeader"]["ScaleOffset"] = 0.0f;
        const auto quant = [&](auto * q) {
            #pragma omp parallel for schedule(static)

            for (int64_t i = 0; i < static_cast<int64_t>(data_xyzc.size()); ++i) {
                const float p = std::min(1.0f, std::max(0.0f, data_xyzc[i]));
                q[i] = static_cast<std::remove_pointer_t<decltype(q)>>(std::lround(p * qmax));
            }
        };

        if (bits == 16) {
            std::vector<uint16_t> q(data_xyzc.size());
            quant(q.data());
            root["NIFTIData"] = volume_array<uint16_t>(q, shape);
        } else {
            std::vector<uint8_t> q(data_xyzc.size());
            quant(q.data());
            root["NIFTIData"] = volume_array<uint8_t>(q, shape);
        }
    }

    write_jnifti_root(path, root, binary, "zlib", (bits == 8) ? 0 : sh);
}


/*******************************************************************************/
/*! \fn    NiftiImage load_jnifti_ras(const std::string& path)
    \brief Load a JNIfTI file (.jnii or .bnii) into a canonical NiftiImage

    Pipeline: read and decode the file (jdai: JSON or BJData by the
    extension, else by the bytes; the JData annotations decoded) ->
    extract affine from `NIFTIHeader.Affine` -> `NIFTIData` as a
    column-major float32 buffer -> compute axis permutation to RAS via
    axes_to_canonical -> copy into canonical (Z, Y, X) order via
    copy_reorient_to_canonical -> compute canonical affine + zooms.

    The returned NiftiImage is bit-compatible with what load_nifti_ras()
    produces, so the downstream pipeline does not need to know which
    container fed it.

    \param  path  source file path (.jnii or .bnii, case-insensitive)
    \return       canonical NiftiImage in (Z, Y, X) RAS orientation
*/
NiftiImage load_jnifti_ras(const std::string& path) {
    jdai::LoadOptions lo;
    lo.json.numeric_arrays = true;   // (nested numeric lists: N-D arrays, as annotated ones decode)
    jdopt::apply_threads();
    jdata root;

    try {
        root = jdai::load(path, lo);
    } catch (const std::exception& e) {
        throw std::runtime_error("failed to read JNIfTI file " + path + ": " + e.what());
    }

    const jdata* hdr = root.is_object() ? root.find("NIFTIHeader") : nullptr;
    const jdata* data = root.is_object() ? root.find("NIFTIData") : nullptr;

    if (!hdr || !data) {
        throw std::runtime_error(
            "JNIfTI file must have NIFTIHeader and NIFTIData top-level fields");
    }

    auto affine = extract_affine(*hdr);

    std::vector<int64_t> shape;
    std::vector<float> col_f = nifti_data_col_major(*data, shape);

    if (shape.size() != 3) {
        throw std::runtime_error(
            "siamize JNIfTI input must be a 3D scalar volume (got rank "
            + std::to_string(shape.size()) + ")");
    }

    const int64_t X = shape[0];
    const int64_t Y = shape[1];
    const int64_t Z = shape[2];

    NiftiImage out;
    out.affine_orig = affine;
    out.shape_orig  = {X, Y, Z};

    std::array<int, 3> dst{}, sgn{};
    axes_to_canonical(affine, dst, sgn);
    copy_reorient_to_canonical<float>(col_f.data(), X, Y, Z, dst, sgn, out.volume);
    out.affine_canon = canonicalize_affine(affine, dst, sgn, {X, Y, Z});

    // perm_canon_to_orig[i] = the canonical axis input axis i went to (siam.h),
    // i.e. dst[i] itself -- as load_nifti_ras stores it, and as the writers read
    // it back (dst[i] = perm_canon_to_orig[i]). (Stored inverted, it is only
    // right when the permutation is its own inverse: an axial scan, or two axes
    // swapped; a 3-cycle -- a sagittal PSL scan -- was written back on the
    // wrong axes: the labels doubled / shifted against the input.)
    for (int i = 0; i < 3; ++i) {
        out.perm_canon_to_orig[i] = dst[i];
    }

    for (int i = 0; i < 3; ++i) {
        out.flip_canon[dst[i]] = sgn[i];
    }

    // Voxel size (X, Y, Z) in canonical: column norms of the canonical affine.
    auto col_norm = [&](int c) {
        const auto& A = out.affine_canon;
        return std::sqrt(A[0 * 4 + c] * A[0 * 4 + c]
                         + A[1 * 4 + c] * A[1 * 4 + c]
                         + A[2 * 4 + c] * A[2 * 4 + c]);
    };
    out.zooms_canon = {
        static_cast<float>(col_norm(0)),
        static_cast<float>(col_norm(1)),
        static_cast<float>(col_norm(2))
    };

    return out;
}

}  // namespace siam
