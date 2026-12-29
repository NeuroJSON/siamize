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
**  \li \c (\b JNIfTI) The JNIfTI specification, Q. Fang, NeuroJSON project.
**         <a href="https://neurojson.org/jnifti">https://neurojson.org/jnifti</a>
**  \li \c (\b JData) The JData specification, Q. Fang, NeuroJSON project.
**         <a href="https://neurojson.org/jdata">https://neurojson.org/jdata</a>
**  \li \c (\b BJData) The Binary JData specification, Q. Fang, NeuroJSON project.
**         <a href="https://neurojson.org/bjdata">https://neurojson.org/bjdata</a>
**  \li \c (\b JGIFTI) The JGIFTI specification, Q. Fang, NeuroJSON project.
**         Defines the LabelTable JSON schema used by save_jnifti_labels
**         to attach anatomical name + RGBA color metadata at
**         NIFTIHeader._DataInfo_.LabelTable.
**         <a href="https://github.com/NeuroJSON/jgifti">https://github.com/NeuroJSON/jgifti</a>
**
**  \section slicense License
**          Apache License 2.0, see LICENSE for details
*******************************************************************************/

/***************************************************************************//**
\file    jnifti_io.h

@brief   JNIfTI (.jnii / .bnii) container I/O public interface

This header declares the entry points used by siamize to read and write
JNIfTI containers in place of (or alongside) classic NIfTI-1 files.
A JNIfTI file wraps NIfTI-1/2 metadata plus voxel data in either a
JData annotated JSON object (.jnii, text JSON) or a BJData binary
JSON object (.bnii); the voxel payload is compressed (slabelac for
label maps, zlib for TPMs, or as --jdata says) inside an
`_ArrayZipData_` field. Read and written with jdai (src/jdai/jdai.hpp). See https://neurojson.org/jnifti for the spec.
*******************************************************************************/

#ifndef SIAMIZE_JNIFTI_IO_H
#define SIAMIZE_JNIFTI_IO_H

#include "siam.h"
#include <cstdint>
#include <string>

namespace siam {

/**
 * @brief Save a 3D uint8 labelmap as a JNIfTI container
 *
 * Reorients the canonical (Z, Y, X) labelmap back to the input file's
 * native voxel-axis order before serialization, compresses it
 * (slabelac unless --jdata zip= names another codec), and writes either a text-JSON (.jnii, base64-encoded
 * payload) or BJData binary (.bnii, raw-byte payload) container.
 *
 * When the class set is known (CUSTOM_N with num_classes == 18 = SIAM
 * v0.3, or SPM) a JGIFTI-style LabelTable is attached at
 * `NIFTIHeader._DataInfo_.LabelTable` with anatomical names + RGBA
 * colors per label. Unknown class sets omit the LabelTable.
 *
 * @param  path        destination file path
 * @param  src         the input NiftiImage that supplied the affine and axis order
 * @param  labels_zyx  canonical-axis (Z, Y, X) labelmap, length cZ*cY*cX bytes
 * @param  format      "jnii" for text JSON or "bnii" for binary BJData
 * @param  class_set   semantic label set (CUSTOM_N default = SIAM v0.3, or SPM)
 * @param  num_classes total class count; only used to decide whether to
 *                     attach the SIAM v0.3 LabelTable (i.e. == 18) when
 *                     class_set is CUSTOM_N. Ignored for SPM (always 6).
 * @param  dk_merged   the map carries the DK regions too (--parcel-merge): the
 *                     table adds them at DK_MERGE_OFFSET + DK index
 */
void save_jnifti_labels(const std::string& path,
                        const NiftiImage& src,
                        const uint8_t* labels_zyx,
                        const std::string& format,
                        ClassSet class_set = ClassSet::CUSTOM_N,
                        int num_classes = 18,
                        bool dk_merged = false);

/**
 * @brief Save a 4D float32 tissue probability map (TPM) as JNIfTI
 *
 * Like save_jnifti_labels but for the per-class softmax output. The
 * source layout is channel-slowest (C, cZ, cY, cX) in canonical
 * orientation; each channel is independently reoriented to the input
 * file's voxel axis order before being interleaved into the (X, Y, Z, C)
 * NIfTI volume.
 *
 * When the class set is recognized (CUSTOM_N with num_classes == 18 =
 * SIAM v0.3, or SPM) the same JGIFTI-style LabelTable that
 * save_jnifti_labels attaches is also written for the 4D TPM, this
 * time keyed by *channel index* (each integer key names the
 * corresponding C dimension of the (X, Y, Z, C) volume).
 *
 * @param  path             destination file path
 * @param  src              the input NiftiImage whose header is reused
 * @param  tpm_canon_czyx   channel-slowest TPM in canonical orientation
 * @param  num_classes      number of channels (NIfTI dim[4])
 * @param  format           "jnii" or "bnii"
 * @param  class_set        semantic label set; controls which preset
 *                          (if any) goes into NIFTIHeader._DataInfo_.LabelTable
 * @param  shuffle          apply JData _ArrayShuffle_=4 (byte-shuffle) to
 *                          the float32 payload before zlib. Default false
 *                          for interop with readers that don't yet
 *                          understand _ArrayShuffle_; set true to opt in
 *                          to the 1.5-2.5x size win at no decode cost
 *                          for spec-compliant readers.
 * @param  bits             32 = float32 ("single"); 16 / 8 = uint16 / uint8
 *                          quantized probabilities round(p * (2^bits - 1)),
 *                          with NIFTIHeader.ScaleSlope = 1 / (2^bits - 1) and
 *                          ScaleOffset = 0 so readers recover p
 */
void save_jnifti_tpm(const std::string& path,
                     const NiftiImage& src,
                     const float* tpm_canon_czyx,
                     int64_t num_classes,
                     const std::string& format,
                     ClassSet class_set = ClassSet::CUSTOM_N,
                     bool shuffle = false,
                     int bits = 16);

/**
 * @brief Load a JNIfTI file (.jnii or .bnii) into a canonical NiftiImage
 *
 * Parses either a JSON-text (.jnii) or BJData (.bnii) container,
 * decodes the `_ArrayZipData_` / `_ArrayData_` payload (any codec
 * jdai has, optionally byte-shuffled or chunked) into a contiguous voxel buffer, then reorients
 * the volume into siamize's canonical (Z, Y, X) RAS orientation. The
 * returned NiftiImage is bit-compatible with what siam::load_nifti_ras()
 * produces so downstream code does not care which container fed it.
 *
 * @param  path  source file path; `.jnii` / `.bnii` inferred from extension
 * @return       canonical NiftiImage (volume + affine + permutation metadata)
 */
NiftiImage load_jnifti_ras(const std::string& path);

/**
 * @brief The label set's LabelTable as JSON text, `{"LabelTable": {...}}`
 *
 * The same table save_jnifti_labels attaches at NIFTIHeader._DataInfo_ (names
 * and RGBA per label); save_nifti_labels stores it in a NIfTI-1 extension.
 *
 * @param  dk_merged  add the DK regions at DK_MERGE_OFFSET + DK index (--parcel-merge)
 * @param  tpm        keyed by the 4-D TPM's channels (SPM: their order differs
 *                    from the label map's values)
 * @return the JSON, or empty for a label set without a table
 */
std::string label_table_json(ClassSet class_set, int num_classes, bool dk_merged = false, bool tpm = false);

}  // namespace siam

#endif  // SIAMIZE_JNIFTI_IO_H
