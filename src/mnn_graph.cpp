/***************************************************************************//**
\file    mnn_graph.cpp
@brief   Load-time graph optimization of the SIAM .mnn models

The published SIAM v0.3 .mnn files were converted before the MNN fork had a
native InstanceNorm: each normalization is seven ops (Reshape, ConvertTensor,
LayerNorm, Shape, Reshape, ConvertTensor, Scale), of which the layout copies
cost more GPU time than the arithmetic. The files need not be converted again:
the graph is rewritten here, in memory, when a GPU engine loads them.

  1. instance norm   Reshape -> ConvertTensor -> LayerNorm -> Reshape(Shape) ->
                     ConvertTensor -> Scale [-> ReLU]  =>  InstanceNorm, with
                     the (leaky) ReLU folded in
  2. residual        InstanceNorm -> Add(residual) -> ReLU  =>  InstanceNorm
                     with the residual as its second input
  3. decoder layout  the NC4HW4 -> NCHW -> NC4HW4 round trip around each
                     ConvTranspose3D + Concat  =>  both on NC4HW4
  4. concat          Concat -> Convolution3D  =>  Convolution3D with two
                     inputs, which its kernel reads in place
  5. output          the logits stay NC4HW4 (the engine accumulates from
                     either layout)

2 to 5 also apply to the v0.4 models (converted with the native InstanceNorm).

A FlatBuffer is patched rather than unpacked and packed again, which would copy
the ~280 MB of weights twice: the op list is a vector of forward offsets, so
new Op tables are appended behind the file's data and the vector's slots are
pointed at them; the removed ops' slots are closed up. Input and output indices
of ops that stay are overwritten in place, or replaced by an appended vector
where there are more of them.
*******************************************************************************/

#ifdef SIAMIZE_MNN_GRAPH_OPT

#include "mnn_graph.h"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <atomic>
#include <set>
#include <thread>
#include <vector>

#include "MNN_generated.h"
#include "core/MNNMemoryUtils.h"

#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace siam {

namespace {

struct Node {
    const MNN::Op* op = nullptr;      // the op in the file (nullptr: a new InstanceNorm)
    std::vector<int> in;
    int out = -1;
    bool alive = true;
    bool dirty = false;               // inputs or output differ from the file's
    bool nc4 = false;                 // a Concat known to be on NC4HW4
    // InstanceNorm (from the file or new)
    bool norm = false;
    int channels = 0;
    float eps = 1e-5f, slope = 0.0f;
    bool relu = false;
    const flatbuffers::Vector<float>* gamma = nullptr;
    const flatbuffers::Vector<float>* beta = nullptr;
    const flatbuffers::String* name = nullptr;
};

class Graph {
  public:
    explicit Graph(const MNN::Net* net) {
        const int nt = net->tensorName() ? static_cast<int>(net->tensorName()->size()) : 0;
        prod_.assign(nt, -1);
        is_output_.assign(nt, false);

        for (auto op : *net->oplists()) {
            Node n;
            n.op = op;

            if (op->inputIndexes()) {
                n.in.assign(op->inputIndexes()->begin(), op->inputIndexes()->end());
            }

            if (!op->outputIndexes() || op->outputIndexes()->size() != 1) {
                ok = false;
                return;
            }

            n.out = op->outputIndexes()->Get(0);
            n.name = op->name();

            for (int t : n.in) {
                ok = ok && t >= 0 && t < nt;
            }

            if (!ok || n.out < 0 || n.out >= nt || prod_[n.out] >= 0) {
                ok = false;
                return;
            }

            if (op->type() == MNN::OpType_InstanceNorm && n.in.size() == 1 && op->main_as_BatchNorm()) {
                auto b = op->main_as_BatchNorm();
                n.norm = true;
                n.channels = b->channels();
                n.eps = b->epsilon();
                n.gamma = b->slopeData();
                n.beta = b->biasData();
                n.relu = b->Adata() && b->Adata()->size() == 1;
                n.slope = n.relu ? b->Adata()->Get(0) : 0.0f;
            }

            prod_[n.out] = static_cast<int>(nodes.size());
            nodes.push_back(n);
        }

        if (net->outputName()) {
            for (auto o : *net->outputName()) {
                for (int t = 0; t < nt; ++t) {
                    if (net->tensorName()->Get(t)->str() == o->str()) {
                        is_output_[t] = true;
                    }
                }
            }
        }
    }

    // the alive node writing tensor t, if it is of the given type
    int producer(int t, MNN::OpType type) const {
        const int p = prod_[t];
        return (p >= 0 && nodes[p].alive && nodes[p].op && nodes[p].op->type() == type) ? p : -1;
    }
    int producer(int t) const {
        return prod_[t];
    }
    // the channels of tensor t, through the ops that keep them (0: unknown)
    int channels(int t) const {
        for (int p = prod_[t]; p >= 0 && nodes[p].alive; p = prod_[nodes[p].in[0]]) {
            if (nodes[p].norm) {
                return nodes[p].channels;
            }

            if (!nodes[p].op || nodes[p].in.empty() || (nodes[p].op->type() != MNN::OpType_Pooling3D &&
                    nodes[p].op->type() != MNN::OpType_ReLU)) {
                break;
            }
        }

        return 0;
    }
    std::vector<int> consumers(int t) const {
        std::vector<int> c;

        for (size_t i = 0; i < nodes.size(); ++i) {
            if (nodes[i].alive) {
                for (int x : nodes[i].in) {
                    if (x == t) {
                        c.push_back(static_cast<int>(i));
                        break;
                    }
                }
            }
        }

        return c;
    }
    // the single consumer of t, if it is of the given type and t is not a model output
    int only_consumer(int t, MNN::OpType type) const {
        const auto c = consumers(t);
        return (!is_output_[t] && c.size() == 1 && nodes[c[0]].op && nodes[c[0]].op->type() == type) ? c[0] : -1;
    }
    bool is_output(int t) const {
        return is_output_[t];
    }
    // node i writes the output of node j, which goes away
    void take_output(int i, int j) {
        prod_[nodes[i].out] = -1;
        nodes[i].out = nodes[j].out;
        nodes[i].dirty = true;
        nodes[j].alive = false;
        prod_[nodes[i].out] = i;
    }
    // node i takes over the output of node j (which goes away), at j's place in the order
    void replace_output(int i, int j) {
        nodes[i].out = nodes[j].out;
        nodes[i].name = nodes[j].name;
        std::swap(nodes[i], nodes[j]);
        nodes[i].alive = false;
        prod_[nodes[j].out] = j;
    }

    std::vector<Node> nodes;
    bool ok = true;

  private:
    std::vector<int> prod_;
    std::vector<bool> is_output_;
};

bool converts(const Node& n, MNN::MNN_DATA_FORMAT from, MNN::MNN_DATA_FORMAT to) {
    auto c = n.op ? n.op->main_as_TensorConvertInfo() : nullptr;
    return n.op && n.op->type() == MNN::OpType_ConvertTensor && c && c->source() == from && c->dest() == to;
}

// 1. ... -> LayerNorm -> ... -> Scale [-> ReLU]  =>  InstanceNorm
void fuse_instance_norm(Graph& g) {
    for (size_t i = 0; i < g.nodes.size(); ++i) {
        if (!g.nodes[i].alive || !g.nodes[i].op || g.nodes[i].op->type() != MNN::OpType_LayerNorm) {
            continue;
        }

        const Node& ln = g.nodes[i];
        auto p = ln.op->main_as_LayerNorm();

        // normalized over the last axis (the flattened volume), no own affine
        if (!p || !p->axis() || p->axis()->size() != 1 || p->axis()->Get(0) != -1 || p->useRMSNorm() ||
                (p->gamma() && p->gamma()->size() > 0) || ln.in.size() != 1) {
            continue;
        }

        const int cv1 = g.producer(ln.in[0], MNN::OpType_ConvertTensor);
        const int rs1 = cv1 >= 0 ? g.producer(g.nodes[cv1].in[0], MNN::OpType_Reshape) : -1;
        const int rs2 = g.only_consumer(ln.out, MNN::OpType_Reshape);
        const int cv2 = rs2 >= 0 ? g.only_consumer(g.nodes[rs2].out, MNN::OpType_ConvertTensor) : -1;
        const int sc  = cv2 >= 0 ? g.only_consumer(g.nodes[cv2].out, MNN::OpType_Scale) : -1;

        if (cv1 < 0 || rs1 < 0 || sc < 0 || g.nodes[rs1].in.size() != 1 || g.nodes[rs2].in.size() != 2) {
            continue;
        }

        const int x = g.nodes[rs1].in[0];
        const int sh = g.producer(g.nodes[rs2].in[1], MNN::OpType_Shape);
        auto dims = g.nodes[rs1].op->main_as_Reshape() ? g.nodes[rs1].op->main_as_Reshape()->dims() : nullptr;
        auto s = g.nodes[sc].op->main_as_Scale();

        // [N, C, spatial] and back to the shape of x; one scale / bias per channel
        if (sh < 0 || g.nodes[sh].in.size() != 1 || g.nodes[sh].in[0] != x || !dims || dims->size() != 3 ||
                dims->Get(0) != 0 || dims->Get(1) != 0 || dims->Get(2) != -1 || !s || !s->scaleData() ||
                static_cast<int>(s->scaleData()->size()) != s->channels() ||
                (s->biasData() && s->biasData()->size() > 0 &&
                 static_cast<int>(s->biasData()->size()) != s->channels()) ||
                !converts(g.nodes[cv1], MNN::MNN_DATA_FORMAT_NC4HW4, MNN::MNN_DATA_FORMAT_NCHW) ||
                !converts(g.nodes[cv2], MNN::MNN_DATA_FORMAT_NCHW, MNN::MNN_DATA_FORMAT_NC4HW4) ||
                g.only_consumer(g.nodes[rs1].out, MNN::OpType_ConvertTensor) != cv1 ||
                g.only_consumer(g.nodes[cv1].out, MNN::OpType_LayerNorm) != static_cast<int>(i)) {
            continue;
        }

        Node n;
        n.norm = true;
        n.in = {x};
        n.channels = s->channels();
        n.eps = p->epsilon();
        n.gamma = s->scaleData();
        n.beta = s->biasData();
        const bool shape_dead = g.only_consumer(g.nodes[sh].out, MNN::OpType_Reshape) == rs2;

        for (int k : {rs1, cv1, static_cast<int>(i), rs2, cv2}) {
            g.nodes[k].alive = false;
        }

        if (shape_dead) {
            g.nodes[sh].alive = false;
        }

        g.nodes[i] = n;                      // the new op, then moved to the Scale's place
        g.replace_output(static_cast<int>(i), sc);
        const int relu = g.only_consumer(g.nodes[sc].out, MNN::OpType_ReLU);

        if (relu >= 0) {
            auto r = g.nodes[relu].op->main_as_Relu();
            g.nodes[sc].relu = true;
            g.nodes[sc].slope = r ? r->slope() : 0.0f;
            g.replace_output(sc, relu);
        }
    }
}

// 2. InstanceNorm -> Add(residual) -> ReLU  =>  InstanceNorm(x, residual)
void fuse_residual(Graph& g) {
    for (size_t i = 0; i < g.nodes.size(); ++i) {
        if (!g.nodes[i].alive || !g.nodes[i].op || g.nodes[i].op->type() != MNN::OpType_BinaryOp) {
            continue;
        }

        auto b = g.nodes[i].op->main_as_BinaryOp();
        const auto in = g.nodes[i].in;

        if (!b || b->opType() != MNN::BinaryOpOperation_ADD || b->activationType() != 0 || in.size() != 2 ||
                in[0] == in[1]) {
            continue;
        }

        const int relu = g.only_consumer(g.nodes[i].out, MNN::OpType_ReLU);

        if (relu < 0) {
            continue;
        }

        // the operand that is a plain InstanceNorm read only here (the new op
        // takes the ReLU's place in the order, where both operands exist);
        // the same channels on both sides, so nothing is broadcast
        int side = -1;

        for (int k = 1; k >= 0 && side < 0; --k) {
            const int p = g.producer(in[k]);

            if (p >= 0 && g.nodes[p].alive && g.nodes[p].norm && !g.nodes[p].relu && g.nodes[p].in.size() == 1 &&
                    g.only_consumer(in[k], MNN::OpType_BinaryOp) == static_cast<int>(i) &&
                    g.channels(in[1 - k]) == g.nodes[p].channels) {
                side = k;
            }
        }

        if (side < 0) {
            continue;
        }

        const int nm = g.producer(in[side]);
        auto r = g.nodes[relu].op->main_as_Relu();
        g.nodes[nm].op = nullptr;            // written as a new op
        g.nodes[nm].in.push_back(in[1 - side]);
        g.nodes[nm].relu = true;
        g.nodes[nm].slope = r ? r->slope() : 0.0f;
        g.nodes[i].alive = false;
        g.replace_output(nm, relu);
    }
}

// 3. ConvTranspose3D and the Concat behind it on NC4HW4
void decoder_layout(Graph& g) {
    const auto to_nchw = [&](int t) {
        const int c = g.producer(t, MNN::OpType_ConvertTensor);
        return (c >= 0 && converts(g.nodes[c], MNN::MNN_DATA_FORMAT_NC4HW4, MNN::MNN_DATA_FORMAT_NCHW)) ? c : -1;
    };

    for (size_t i = 0; i < g.nodes.size(); ++i) {
        if (!g.nodes[i].alive || !g.nodes[i].op || g.nodes[i].op->type() != MNN::OpType_ConvTranspose3D ||
                g.nodes[i].in.size() != 1) {
            continue;
        }

        const int src = to_nchw(g.nodes[i].in[0]);
        const int cat = g.only_consumer(g.nodes[i].out, MNN::OpType_Concat);

        if (src < 0 || cat < 0 || !g.nodes[cat].op->main_as_Axis() || g.nodes[cat].op->main_as_Axis()->axis() != 1 ||
                g.is_output(g.nodes[cat].out)) {
            continue;
        }

        bool fits = true;
        std::vector<int> cat_in;

        for (int t : g.nodes[cat].in) {
            const int c = to_nchw(t);
            fits = fits && (c >= 0 || t == g.nodes[i].out);
            cat_in.push_back(c >= 0 ? g.nodes[c].in[0] : t);
        }

        const auto users = g.consumers(g.nodes[cat].out);

        for (int u : users) {
            fits = fits && converts(g.nodes[u], MNN::MNN_DATA_FORMAT_NCHW, MNN::MNN_DATA_FORMAT_NC4HW4) &&
                   !g.is_output(g.nodes[u].out);
        }

        if (!fits || users.empty()) {
            continue;
        }

        g.nodes[i].in[0] = g.nodes[src].in[0];
        g.nodes[i].dirty = true;
        g.nodes[cat].in = cat_in;
        g.nodes[cat].dirty = true;
        g.nodes[cat].nc4 = true;

        for (int u : users) {
            for (int c : g.consumers(g.nodes[u].out)) {
                for (int& t : g.nodes[c].in) {
                    if (t == g.nodes[u].out) {
                        t = g.nodes[cat].out;
                    }
                }

                g.nodes[c].dirty = true;
            }

            g.nodes[u].alive = false;
        }
    }

    // conversions nobody reads any more
    for (auto& n : g.nodes) {
        if (n.alive && n.op && n.op->type() == MNN::OpType_ConvertTensor && !g.is_output(n.out) &&
                g.consumers(n.out).empty()) {
            n.alive = false;
        }
    }
}

// 4. Concat -> Convolution3D  =>  Convolution3D(a, b)
void fuse_concat(Graph& g) {
    for (size_t i = 0; i < g.nodes.size(); ++i) {
        if (!g.nodes[i].alive || !g.nodes[i].nc4 || g.nodes[i].in.size() != 2) {
            continue;
        }

        // the first half's channels: those of the ConvTranspose3D (whole blocks of 4)
        const int up = g.producer(g.nodes[i].in[0], MNN::OpType_ConvTranspose3D);
        const int conv = g.only_consumer(g.nodes[i].out, MNN::OpType_Convolution3D);
        auto p = up >= 0 ? g.nodes[up].op->main_as_Convolution3D() : nullptr;

        if (conv < 0 || g.nodes[conv].in.size() != 1 || !p || !p->common() || p->common()->outputCount() <= 0 ||
                p->common()->outputCount() % 4 != 0) {
            continue;
        }

        g.nodes[conv].in = g.nodes[i].in;
        g.nodes[conv].dirty = true;
        g.nodes[i].alive = false;
    }
}

// 5. the conversion of the model's output to NCHW
void output_layout(Graph& g) {
    for (size_t i = 0; i < g.nodes.size(); ++i) {
        if (!g.nodes[i].alive || !converts(g.nodes[i], MNN::MNN_DATA_FORMAT_NC4HW4, MNN::MNN_DATA_FORMAT_NCHW) ||
                !g.is_output(g.nodes[i].out)) {
            continue;
        }

        const int x = g.nodes[i].in[0];
        const int conv = g.producer(x, MNN::OpType_Convolution3D);

        if (conv >= 0 && g.only_consumer(x, MNN::OpType_ConvertTensor) == static_cast<int>(i)) {
            g.take_output(conv, static_cast<int>(i));
        }
    }
}

// FlatBuffers' own accessor for a table field, to point it at an appended vector
struct OpTable {
    static bool set_inputs(const MNN::Op* op, const flatbuffers::Vector<int32_t>* v) {
        auto t = reinterpret_cast<flatbuffers::Table*>(const_cast<MNN::Op*>(op));
        return t->SetPointer(4 /* inputIndexes: the first field */, reinterpret_cast<const uint8_t*>(v));
    }
};

}  // namespace

int optimize_mnn_graph(MnnModelBuffer& buf) {
    {
        flatbuffers::Verifier v(reinterpret_cast<const uint8_t*>(buf.data.get()), buf.size, 64, 10000000);

        if (!MNN::VerifyNetBuffer(v)) {
            return 0;
        }
    }

    const MNN::Net* net = MNN::GetNet(buf.data.get());

    if (!net->oplists() || net->oplists()->size() == 0) {
        return 0;
    }

    Graph g(net);

    if (!g.ok) {
        return 0;
    }

    fuse_instance_norm(g);
    fuse_residual(g);
    decoder_layout(g);
    fuse_concat(g);
    output_layout(g);

    // the new ops, as a FlatBuffer of their own (offsets are relative, so its
    // tables stay valid wherever it is copied to)
    flatbuffers::FlatBufferBuilder fb(1 << 20);
    std::vector<flatbuffers::Offset<MNN::Op>> ops;
    std::vector<int> new_index(g.nodes.size(), -1);
    int alive = 0;
    bool changed = false;

    for (size_t i = 0; i < g.nodes.size(); ++i) {
        const Node& n = g.nodes[i];

        if (!n.alive) {
            changed = true;
            continue;
        }

        ++alive;
        changed = changed || n.dirty || !n.op;

        if (n.op) {
            // more inputs than the file's op has room for: a new index vector,
            // carried by a placeholder op
            if (n.op->inputIndexes() && n.in.size() > n.op->inputIndexes()->size()) {
                new_index[i] = static_cast<int>(ops.size());
                ops.push_back(MNN::CreateOp(fb, fb.CreateVector(n.in)));
            }

            continue;
        }

        const std::vector<float> zero(n.channels, 0.0f);
        auto gamma = fb.CreateVector(n.gamma->data(), n.gamma->size());
        auto beta = (n.beta && n.beta->size() > 0) ? fb.CreateVector(n.beta->data(), n.beta->size())
                    : fb.CreateVector(zero);
        flatbuffers::Offset<flatbuffers::Vector<float>> slope = 0;

        if (n.relu) {
            slope = fb.CreateVector(&n.slope, 1);
        }

        auto bn = MNN::CreateBatchNorm(fb, n.channels, gamma, 0, 0, beta, slope, 0, n.eps);
        auto in = fb.CreateVector(n.in);
        auto out = fb.CreateVector(&n.out, 1);
        auto name = fb.CreateString(n.name ? n.name->str() : std::string());
        new_index[i] = static_cast<int>(ops.size());
        ops.push_back(MNN::CreateOp(fb, in, MNN::OpParameter_BatchNorm, bn.Union(), name, out,
                                    MNN::OpType_InstanceNorm));
    }

    if (!changed) {
        return 0;
    }

    auto list = fb.CreateVector(ops);
    MNN::NetBuilder nb(fb);
    nb.add_oplists(list);
    fb.Finish(nb.Finish());
    const size_t at = (buf.size + 63) / 64 * 64;

    // FlatBuffers offsets are 32-bit, and the format is limited to 2 GB
    if (at + fb.GetSize() > buf.capacity || at + fb.GetSize() >= (size_t(1) << 31)) {
        return 0;
    }

    std::memset(buf.data.get() + buf.size, 0, at - buf.size);
    std::memcpy(buf.data.get() + at, fb.GetBufferPointer(), fb.GetSize());
    const MNN::Net* added = MNN::GetNet(buf.data.get() + at);

    // where each remaining op's table is; then close up the op list
    std::vector<const char*> tables;

    for (size_t i = 0; i < g.nodes.size(); ++i) {
        const Node& n = g.nodes[i];

        if (!n.alive) {
            continue;
        }

        if (n.op) {
            if (new_index[i] >= 0) {
                OpTable::set_inputs(n.op, added->oplists()->Get(new_index[i])->inputIndexes());
            } else if (n.dirty) {
                int32_t* in = const_cast<int32_t*>(n.op->inputIndexes()->data());

                for (size_t k = 0; k < n.in.size(); ++k) {
                    flatbuffers::WriteScalar(in + k, static_cast<int32_t>(n.in[k]));
                }
            }

            if (n.dirty) {
                flatbuffers::WriteScalar(const_cast<int32_t*>(n.op->outputIndexes()->data()),
                                         static_cast<int32_t>(n.out));
            }

            tables.push_back(reinterpret_cast<const char*>(n.op));
        } else {
            tables.push_back(reinterpret_cast<const char*>(added->oplists()->Get(new_index[i])));
        }
    }

    const int removed = static_cast<int>(net->oplists()->size()) - alive;
    uint8_t* slots = const_cast<uint8_t*>(net->oplists()->Data());

    for (size_t k = 0; k < tables.size(); ++k) {
        uint8_t* slot = slots + 4 * k;
        flatbuffers::WriteScalar(slot, static_cast<flatbuffers::uoffset_t>(
                                     tables[k] - reinterpret_cast<const char*>(slot)));
    }

    flatbuffers::WriteScalar(slots - 4, static_cast<flatbuffers::uoffset_t>(tables.size()));
    buf.size = at + fb.GetSize();
    return removed;
}

void MnnModelBuffer::Free::operator()(char* p) const {
    MNNMemoryFreeAlign(p);
}

static bool alloc_model(MnnModelBuffer& buf, size_t n, size_t reserve) {
    buf.capacity = n + reserve;
    buf.size = n;
    buf.data.reset(static_cast<char*>(MNNMemoryAllocAlign(buf.capacity, MNN_MEMORY_ALIGN_DEFAULT)));

    if (!buf.data) {
        return false;
    }

#if !defined(_WIN32) && defined(MADV_HUGEPAGE)
    // ~280 MB in 4 KB pages: the page faults take longer than the copy
    const uintptr_t huge = uintptr_t(2) << 20;
    const uintptr_t lo = (reinterpret_cast<uintptr_t>(buf.data.get()) + huge - 1) & ~(huge - 1);
    const uintptr_t hi = (reinterpret_cast<uintptr_t>(buf.data.get()) + buf.capacity) & ~(huge - 1);

    if (hi > lo) {
        (void)::madvise(reinterpret_cast<void*>(lo), hi - lo, MADV_HUGEPAGE);
    }

#endif
    return true;
}

bool read_mnn_model(const std::string& path, size_t reserve, MnnModelBuffer& buf) {
#ifndef _WIN32
    const int fd = ::open(path.c_str(), O_RDONLY);

    if (fd < 0) {
        return false;
    }

    struct stat st;
    bool ok = ::fstat(fd, &st) == 0 && st.st_size > 0 &&
              alloc_model(buf, static_cast<size_t>(st.st_size), reserve);

    if (ok) {
        const size_t chunk = size_t(8) << 20;
        std::atomic<size_t> next{0};
        std::atomic<bool> failed{false};
        const auto work = [&]() {
            for (size_t at; !failed && (at = next.fetch_add(chunk)) < buf.size;) {
                const size_t end = std::min(buf.size, at + chunk);

                while (at < end) {
                    const ssize_t got = ::pread(fd, buf.data.get() + at, end - at, static_cast<off_t>(at));

                    if (got < 0 && errno == EINTR) {
                        continue;
                    }

                    if (got <= 0) {
                        failed = true;
                        return;
                    }

                    at += static_cast<size_t>(got);
                }
            }
        };
        const size_t nt = std::min<size_t>(std::min(8u, std::max(1u, std::thread::hardware_concurrency())),
                                           (buf.size + chunk - 1) / chunk);
        std::vector<std::thread> pool;

        for (size_t t = 1; t < nt; ++t) {
            pool.emplace_back(work);
        }

        work();

        for (auto& th : pool) {
            th.join();
        }

        ok = !failed;
    }

    ::close(fd);
    return ok;
#else
    std::unique_ptr<std::FILE, int (*)(std::FILE*)> f(std::fopen(path.c_str(), "rb"), &std::fclose);

    if (!f) {
        return false;
    }

    _fseeki64(f.get(), 0, SEEK_END);
    const long long n = _ftelli64(f.get());
    _fseeki64(f.get(), 0, SEEK_SET);

    return n > 0 && alloc_model(buf, static_cast<size_t>(n), reserve) &&
           std::fread(buf.data.get(), 1, buf.size, f.get()) == buf.size;
#endif
}

}  // namespace siam

#endif  // SIAMIZE_MNN_GRAPH_OPT
