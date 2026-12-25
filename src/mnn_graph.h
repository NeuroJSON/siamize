/***************************************************************************//**
\file    mnn_graph.h
@brief   Load-time graph optimization of the SIAM .mnn models
*******************************************************************************/

#ifndef SIAMIZE_MNN_GRAPH_H
#define SIAMIZE_MNN_GRAPH_H

#include <cstddef>
#include <memory>
#include <string>

namespace siam {

/**
 * \struct MnnModelBuffer
 * \brief  A .mnn file in memory, with room behind it for appended tables
 */
struct MnnModelBuffer {
    struct Free {
        void operator()(char* p) const;
    };
    std::unique_ptr<char, Free> data;   /**< MNN's allocator: an Interpreter can take it over */
    size_t size = 0;          /**< bytes in use (the file, then what was appended) */
    size_t capacity = 0;
};

/**
 * @brief  read a .mnn file (several threads), leaving \a reserve bytes free behind it
 * @return false if the file cannot be read
 */
bool read_mnn_model(const std::string& path, size_t reserve, MnnModelBuffer& buf);

/**
 * @brief  rewrite the graph of a 3D U-Net .mnn in place, for the GPU
 *
 * Needs NeuroJSON/MNN v3.5-gpu-opt6 (MNN_SIAM_GRAPH_OPS). The result computes
 * the same function; see mnn_graph.cpp for the rewrites. A model without the
 * patterns, or anything unexpected, is left untouched.
 *
 * @return the number of ops removed (0: nothing changed)
 */
int optimize_mnn_graph(MnnModelBuffer& buf);

}  // namespace siam

#endif  // SIAMIZE_MNN_GRAPH_H
