// Modular experimental BCF-FEM testbed for rigorous controlled ablations.
// Preserves original BCF-FEM/ source untouched.
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <Eigen/SVD>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <omp.h>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

struct OffMesh {
    std::vector<Eigen::Vector3f> pts;
    std::vector<std::vector<int>> cells;
};

static OffMesh read_off(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open OFF: " + path);
    std::string tag;
    in >> tag;
    if (tag != "OFF") throw std::runtime_error("Bad OFF header: " + path);
    int nv = 0, nf = 0, ne = 0;
    in >> nv >> nf >> ne;
    OffMesh m;
    m.pts.resize(nv);
    for (int i = 0; i < nv; ++i) {
        in >> m.pts[i].x() >> m.pts[i].y() >> m.pts[i].z();
    }
    m.cells.resize(nf);
    for (int i = 0; i < nf; ++i) {
        int k = 0;
        in >> k;
        m.cells[i].resize(k);
        for (int j = 0; j < k; ++j) in >> m.cells[i][j];
    }
    return m;
}

static void write_off(const std::string& path, const std::vector<Eigen::Vector3f>& pts, const std::vector<std::vector<int>>& cells) {
    FILE* f = nullptr;
    fopen_s(&f, path.c_str(), "w");
    if (!f) throw std::runtime_error("Cannot write OFF: " + path);
    fprintf_s(f, "OFF\n%d %d 0\n", (int)pts.size(), (int)cells.size());
    for (const auto& p : pts) {
        fprintf_s(f, "%f %f %f\n", p.x(), p.y(), p.z());
    }
    for (const auto& c : cells) {
        fprintf_s(f, "%d", (int)c.size());
        for (int id : c) fprintf_s(f, " %d", id);
        fprintf_s(f, "\n");
    }
    fclose(f);
}

static inline float clamp01(float x) {
    return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x);
}

// Exact closest point on triangle (v0, v1, v2) matching Embree / BCF-FEM formula
static inline void closest_pt_tri(
    const Eigen::Vector3f& p,
    const Eigen::Vector3f& v0,
    const Eigen::Vector3f& v1,
    const Eigen::Vector3f& v2,
    Eigen::Vector3f& out_pt,
    float& out_b0, float& out_b1, float& out_b2,
    float& out_d2)
{
    Eigen::Vector3f d0 = v0 - p;
    Eigen::Vector3f e0 = v1 - v0;
    Eigen::Vector3f e1 = v2 - v0;
    float a = e0.dot(e0);
    float b = e0.dot(e1);
    float c = e1.dot(e1);
    float d = e0.dot(d0);
    float e = e1.dot(d0);
    float det = a * c - b * b;
    float s = b * e - c * d;
    float t = b * d - a * e;

    if (s + t < det) {
        if (s < 0.0f) {
            if (t < 0.0f) {
                if (d < 0.0f) {
                    s = clamp01(-d / a);
                    t = 0.0f;
                } else {
                    s = 0.0f;
                    t = clamp01(-e / c);
                }
            } else {
                s = 0.0f;
                t = clamp01(-e / c);
            }
        } else if (t < 0.0f) {
            s = clamp01(-d / a);
            t = 0.0f;
        } else {
            s /= det;
            t /= det;
        }
    } else {
        if (s < 0.0f) {
            float tmp0 = b + d;
            float tmp1 = c + e;
            if (tmp1 > tmp0) {
                float numer = tmp1 - tmp0;
                float denom = a - 2.0f * b + c;
                s = clamp01(numer / denom);
                t = 1.0f - s;
            } else {
                t = clamp01(-e / c);
                s = 0.0f;
            }
        } else if (t < 0.0f) {
            if (a + d > b + e) {
                float numer = c + e - b - d;
                float denom = a - 2.0f * b + c;
                s = clamp01(numer / denom);
                t = 1.0f - s;
            } else {
                s = clamp01(-e / c);
                t = 0.0f;
            }
        } else {
            float numer = c + e - b - d;
            float denom = a - 2.0f * b + c;
            s = clamp01(numer / denom);
            t = 1.0f - s;
        }
    }

    out_pt = v0 + e0 * s + e1 * t;
    out_d2 = (out_pt - p).squaredNorm();
    out_b0 = 1.0f - s - t;
    out_b1 = s;
    out_b2 = t;
}

// Fast exact AABB-BVH for triangle mesh closest-point queries
struct TriBVH {
    struct Node {
        Eigen::Vector3f bmin, bmax;
        int left = -1, right = -1;
        int start = 0, count = 0;
    };
    std::vector<Node> nodes;
    std::vector<int> tri_idx;
    std::vector<Eigen::Vector3f> v0, v1, v2;
    std::vector<Eigen::Vector3f> cmin, cmax, cen;

    void build(const std::vector<Eigen::Vector3f>& pos, const std::vector<std::array<int, 3>>& tris) {
        int n = (int)tris.size();
        tri_idx.resize(n);
        std::iota(tri_idx.begin(), tri_idx.end(), 0);
        v0.resize(n); v1.resize(n); v2.resize(n);
        cmin.resize(n); cmax.resize(n); cen.resize(n);
        for (int i = 0; i < n; ++i) {
            v0[i] = pos[tris[i][0]];
            v1[i] = pos[tris[i][1]];
            v2[i] = pos[tris[i][2]];
            cmin[i] = v0[i].cwiseMin(v1[i]).cwiseMin(v2[i]);
            cmax[i] = v0[i].cwiseMax(v1[i]).cwiseMax(v2[i]);
            cen[i] = (v0[i] + v1[i] + v2[i]) * (1.0f / 3.0f);
        }
        nodes.clear();
        nodes.reserve(2 * n);
        build_rec(0, n);
    }

    int build_rec(int start, int count) {
        int nid = (int)nodes.size();
        nodes.emplace_back();
        Eigen::Vector3f bmin(FLT_MAX, FLT_MAX, FLT_MAX);
        Eigen::Vector3f bmax(-FLT_MAX, -FLT_MAX, -FLT_MAX);
        for (int i = start; i < start + count; ++i) {
            int t = tri_idx[i];
            bmin = bmin.cwiseMin(cmin[t]);
            bmax = bmax.cwiseMax(cmax[t]);
        }
        nodes[nid].bmin = bmin;
        nodes[nid].bmax = bmax;
        if (count <= 8) {
            nodes[nid].start = start;
            nodes[nid].count = count;
            return nid;
        }
        Eigen::Vector3f ext = bmax - bmin;
        int axis = 0;
        if (ext.y() > ext.x()) axis = 1;
        if (ext.z() > ext[axis]) axis = 2;
        int mid = start + count / 2;
        std::nth_element(tri_idx.begin() + start, tri_idx.begin() + mid, tri_idx.begin() + start + count,
                         [&](int a, int b) { return cen[a][axis] < cen[b][axis]; });
        int L = build_rec(start, mid - start);
        int R = build_rec(mid, start + count - mid);
        nodes[nid].left = L;
        nodes[nid].right = R;
        return nid;
    }

    static inline float box_d2(const Eigen::Vector3f& p, const Eigen::Vector3f& bmin, const Eigen::Vector3f& bmax) {
        Eigen::Vector3f q = p.cwiseMax(bmin).cwiseMin(bmax);
        return (p - q).squaredNorm();
    }

    void query(const Eigen::Vector3f& p, Eigen::Vector3f& best_pt, float& b0, float& b1, float& b2, float& best_d2, int& best_tri) const {
        best_d2 = FLT_MAX;
        best_tri = -1;
        int stack[64];
        int sp = 0;
        stack[sp++] = 0;
        while (sp > 0) {
            int nid = stack[--sp];
            const Node& nd = nodes[nid];
            if (box_d2(p, nd.bmin, nd.bmax) >= best_d2) continue;
            if (nd.left == -1) {
                for (int i = nd.start; i < nd.start + nd.count; ++i) {
                    int t = tri_idx[i];
                    Eigen::Vector3f pt;
                    float tb0, tb1, tb2, d2;
                    closest_pt_tri(p, v0[t], v1[t], v2[t], pt, tb0, tb1, tb2, d2);
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        best_tri = t;
                        best_pt = pt;
                        b0 = tb0; b1 = tb1; b2 = tb2;
                    }
                }
            } else {
                float dL = box_d2(p, nodes[nd.left].bmin, nodes[nd.left].bmax);
                float dR = box_d2(p, nodes[nd.right].bmin, nodes[nd.right].bmax);
                if (dL < dR) {
                    if (dR < best_d2) stack[sp++] = nd.right;
                    if (dL < best_d2) stack[sp++] = nd.left;
                } else {
                    if (dL < best_d2) stack[sp++] = nd.left;
                    if (dR < best_d2) stack[sp++] = nd.right;
                }
            }
        }
    }
};

struct TetElem {
    int n[4];
    Eigen::Matrix3d Ds_inv;
    Eigen::Matrix<double, 12, 12> Ke0;
    double vol;
};

static std::vector<TetElem> precompute_tets(
    const std::vector<Eigen::Vector3d>& x0,
    const std::vector<std::vector<int>>& cells,
    double E, double nu)
{
    double lam = nu * E / ((1.0 + nu) * (1.0 - 2.0 * nu));
    double mu = E / (2.0 * (1.0 + nu));
    Eigen::Matrix<double, 6, 6> C_SE = Eigen::Matrix<double, 6, 6>::Zero();
    C_SE(0, 0) = C_SE(1, 1) = C_SE(2, 2) = lam + 2.0 * mu;
    C_SE(0, 1) = C_SE(0, 2) = C_SE(1, 0) = C_SE(1, 2) = C_SE(2, 0) = C_SE(2, 1) = lam;
    C_SE(3, 3) = C_SE(4, 4) = C_SE(5, 5) = mu;

    int nE = (int)cells.size();
    std::vector<TetElem> elems(nE);
    #pragma omp parallel for schedule(static)
    for (int e = 0; e < nE; ++e) {
        TetElem& te = elems[e];
        for (int k = 0; k < 4; ++k) te.n[k] = cells[e][k];
        double X1 = x0[te.n[0]].x(), Y1 = x0[te.n[0]].y(), Z1 = x0[te.n[0]].z();
        double X2 = x0[te.n[1]].x(), Y2 = x0[te.n[1]].y(), Z2 = x0[te.n[1]].z();
        double X3 = x0[te.n[2]].x(), Y3 = x0[te.n[2]].y(), Z3 = x0[te.n[2]].z();
        double X4 = x0[te.n[3]].x(), Y4 = x0[te.n[3]].y(), Z4 = x0[te.n[3]].z();

        Eigen::Matrix3d Ds;
        Ds.col(0) = x0[te.n[1]] - x0[te.n[0]];
        Ds.col(1) = x0[te.n[2]] - x0[te.n[0]];
        Ds.col(2) = x0[te.n[3]] - x0[te.n[0]];
        double detJ = Ds.determinant();
        te.vol = detJ / 6.0;
        te.Ds_inv = Ds.inverse();

        // Exact dN_dX matching FEM3DD.cpp (note: dN_dX(1..3,:) = Ds_inv, dN_dX(0,:) = -sum(Ds_inv))
        Eigen::Matrix<double, 4, 3> B;
        B.row(1) = te.Ds_inv.row(0);
        B.row(2) = te.Ds_inv.row(1);
        B.row(3) = te.Ds_inv.row(2);
        B.row(0) = -(B.row(1) + B.row(2) + B.row(3));

        Eigen::Matrix<double, 6, 12> BN = Eigen::Matrix<double, 6, 12>::Zero();
        for (int i = 0; i < 4; ++i) {
            BN(0, 3 * i + 0) = B(i, 0);
            BN(1, 3 * i + 1) = B(i, 1);
            BN(2, 3 * i + 2) = B(i, 2);
            BN(3, 3 * i + 0) = B(i, 1); BN(3, 3 * i + 1) = B(i, 0);
            BN(4, 3 * i + 1) = B(i, 2); BN(4, 3 * i + 2) = B(i, 1);
            BN(5, 3 * i + 0) = B(i, 2); BN(5, 3 * i + 2) = B(i, 0);
        }
        te.Ke0 = BN.transpose() * C_SE * BN * te.vol;
    }
    return elems;
}

// Fast in-place CSR mapping for O(nE) co-rotational stiffness re-assembly (zero triplet sorting!)
struct CSRMap {
    // For each element e, 144 offsets into K.valuePtr() (row-major 12x12)
    std::vector<int> elem_val_idx;
    std::vector<int> spring_val_idx;
};

static CSRMap build_csr_map(
    const Eigen::SparseMatrix<double>& K,
    const std::vector<TetElem>& elems,
    const std::vector<int>& force_verts)
{
    CSRMap cmap;
    int nE = (int)elems.size();
    cmap.elem_val_idx.resize((size_t)nE * 144);
    const int* outer = K.outerIndexPtr();
    const int* inner = K.innerIndexPtr();

    auto find_idx = [&](int row, int col) -> int {
        int lo = outer[col], hi = outer[col + 1];
        const int* it = std::lower_bound(inner + lo, inner + hi, row);
        return (int)(it - inner);
    };

    #pragma omp parallel for schedule(static)
    for (int e = 0; e < nE; ++e) {
        const TetElem& te = elems[e];
        int base = e * 144;
        for (int i = 0; i < 4; ++i) {
            int ni = te.n[i];
            for (int j = 0; j < 4; ++j) {
                int nj = te.n[j];
                for (int a = 0; a < 3; ++a) {
                    for (int b = 0; b < 3; ++b) {
                        cmap.elem_val_idx[base + (3 * i + a) * 12 + (3 * j + b)] = find_idx(3 * ni + a, 3 * nj + b);
                    }
                }
            }
        }
    }
    cmap.spring_val_idx.resize(force_verts.size() * 3);
    for (size_t i = 0; i < force_verts.size(); ++i) {
        int id = force_verts[i];
        for (int a = 0; a < 3; ++a) {
            cmap.spring_val_idx[3 * i + a] = find_idx(3 * id + a, 3 * id + a);
        }
    }
    return cmap;
}

static void update_corotational_inplace(
    int nV,
    const std::vector<TetElem>& elems,
    const std::vector<Eigen::Vector3d>& x0,
    const Eigen::VectorXd& u,
    const CSRMap& cmap,
    double tau,
    Eigen::SparseMatrix<double>& K,
    Eigen::VectorXd& f_rot_out)
{
    int nE = (int)elems.size();
    std::vector<Eigen::Matrix<double, 12, 12>> Ke_rot(nE);
    std::vector<Eigen::Matrix<double, 12, 1>> fe_rot(nE);

    #pragma omp parallel for schedule(static)
    for (int e = 0; e < nE; ++e) {
        const TetElem& te = elems[e];
        Eigen::Matrix3d Dm;
        Eigen::Vector3d p0 = x0[te.n[0]] + u.segment<3>(3 * te.n[0]);
        for (int k = 0; k < 3; ++k) {
            Eigen::Vector3d pk = x0[te.n[k + 1]] + u.segment<3>(3 * te.n[k + 1]);
            Dm.col(k) = pk - p0;
        }
        Eigen::Matrix3d F = Dm * te.Ds_inv;
        Eigen::JacobiSVD<Eigen::Matrix3d> svd(F, Eigen::ComputeFullU | Eigen::ComputeFullV);
        Eigen::Matrix3d U = svd.matrixU();
        Eigen::Matrix3d V = svd.matrixV();
        Eigen::Matrix3d R = U * V.transpose();
        if (R.determinant() < 0.0) {
            U.col(2) *= -1.0;
            R = U * V.transpose();
        }
        Eigen::Matrix<double, 12, 12> Re = Eigen::Matrix<double, 12, 12>::Zero();
        Eigen::Matrix<double, 12, 1> dx0;
        for (int i = 0; i < 4; ++i) {
            Re.block<3, 3>(3 * i, 3 * i) = R;
            dx0.segment<3>(3 * i) = (R - Eigen::Matrix3d::Identity()) * x0[te.n[i]];
        }
        Ke_rot[e] = Re * te.Ke0 * Re.transpose();
        fe_rot[e] = Ke_rot[e] * dx0;
    }

    double* vals = K.valuePtr();
    std::fill(vals, vals + K.nonZeros(), 0.0);
    f_rot_out.setZero(3 * nV);

    for (int e = 0; e < nE; ++e) {
        const TetElem& te = elems[e];
        const auto& Ke = Ke_rot[e];
        const auto& fe = fe_rot[e];
        int base = e * 144;
        for (int i = 0; i < 4; ++i) {
            f_rot_out.segment<3>(3 * te.n[i]) += fe.segment<3>(3 * i);
        }
        for (int r = 0; r < 12; ++r) {
            for (int c = 0; c < 12; ++c) {
                vals[cmap.elem_val_idx[base + r * 12 + c]] += Ke(r, c);
            }
        }
    }
    for (int idx : cmap.spring_val_idx) {
        vals[idx] += tau;
    }
}

static void assemble_corotational(
    int nV,
    const std::vector<TetElem>& elems,
    const std::vector<Eigen::Vector3d>& x0,
    const Eigen::VectorXd& u,
    const std::vector<int>& force_verts,
    double tau,
    bool use_corot,
    Eigen::SparseMatrix<double>& K_out,
    Eigen::VectorXd& f_rot_out)
{
    int nE = (int)elems.size();
    std::vector<Eigen::Triplet<double>> trips;
    trips.reserve((size_t)nE * 144 + force_verts.size() * 3);
    f_rot_out = Eigen::VectorXd::Zero(3 * nV);

    // Compute per-element R_e and rotated Ke
    std::vector<Eigen::Matrix<double, 12, 12>> Ke_rot(nE);
    std::vector<Eigen::Matrix<double, 12, 1>> fe_rot(nE);

    #pragma omp parallel for schedule(static)
    for (int e = 0; e < nE; ++e) {
        const TetElem& te = elems[e];
        if (!use_corot) {
            Ke_rot[e] = te.Ke0;
            fe_rot[e].setZero();
            continue;
        }
        Eigen::Matrix3d Dm;
        Eigen::Vector3d p0 = x0[te.n[0]] + u.segment<3>(3 * te.n[0]);
        for (int k = 0; k < 3; ++k) {
            Eigen::Vector3d pk = x0[te.n[k + 1]] + u.segment<3>(3 * te.n[k + 1]);
            Dm.col(k) = pk - p0;
        }
        Eigen::Matrix3d F = Dm * te.Ds_inv;
        Eigen::JacobiSVD<Eigen::Matrix3d> svd(F, Eigen::ComputeFullU | Eigen::ComputeFullV);
        Eigen::Matrix3d R = svd.matrixU() * svd.matrixV().transpose();
        if (R.determinant() < 0.0) {
            Eigen::Matrix3d U = svd.matrixU();
            U.col(2) *= -1.0;
            R = U * svd.matrixV().transpose();
        }
        // Build block-diagonal 12x12 R_e
        Eigen::Matrix<double, 12, 12> Re = Eigen::Matrix<double, 12, 12>::Zero();
        Eigen::Matrix<double, 12, 1> dx0;
        for (int i = 0; i < 4; ++i) {
            Re.block<3, 3>(3 * i, 3 * i) = R;
            dx0.segment<3>(3 * i) = (R - Eigen::Matrix3d::Identity()) * x0[te.n[i]];
        }
        // Co-rotational equilibrium: (Re Ke0 Re^T) u = f_ext + (Re Ke0 Re^T) (Re - I) x0
        // Note: Re^T (Re - I) x0 = (I - Re^T) x0, so Re Ke0 (I - Re^T) x0 = Re Ke0 Re^T (Re - I) x0!
        Ke_rot[e] = Re * te.Ke0 * Re.transpose();
        fe_rot[e] = Ke_rot[e] * dx0;
    }

    for (int e = 0; e < nE; ++e) {
        const TetElem& te = elems[e];
        const auto& Ke = Ke_rot[e];
        const auto& fe = fe_rot[e];
        for (int i = 0; i < 4; ++i) {
            int ni = te.n[i];
            f_rot_out.segment<3>(3 * ni) += fe.segment<3>(3 * i);
            for (int j = 0; j < 4; ++j) {
                int nj = te.n[j];
                for (int a = 0; a < 3; ++a) {
                    for (int b = 0; b < 3; ++b) {
                        trips.emplace_back(3 * ni + a, 3 * nj + b, Ke(3 * i + a, 3 * j + b));
                    }
                }
            }
        }
    }

    // Soft springs on surface force vertices (matching original BCF-FEM SetInitialConditions)
    for (int id : force_verts) {
        for (int a = 0; a < 3; ++a) {
            trips.emplace_back(3 * id + a, 3 * id + a, tau);
        }
    }

    K_out.resize(3 * nV, 3 * nV);
    K_out.setFromTriplets(trips.begin(), trips.end());
    K_out.makeCompressed();
}

static void compute_global_rigid_frame(
    const std::vector<Eigen::Vector3d>& x0,
    const Eigen::VectorXd& u,
    Eigen::Matrix3d& R_out,
    Eigen::Vector3d& t_out)
{
    int n = (int)x0.size();
    Eigen::Vector3d cs = Eigen::Vector3d::Zero(), ct = Eigen::Vector3d::Zero();
    for (int i = 0; i < n; ++i) {
        cs += x0[i];
        ct += x0[i] + u.segment<3>(3 * i);
    }
    cs /= n;
    ct /= n;
    Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
    for (int i = 0; i < n; ++i) {
        Eigen::Vector3d q = x0[i] + u.segment<3>(3 * i) - ct;
        H += (x0[i] - cs) * q.transpose();
    }
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(H, Eigen::ComputeFullU | Eigen::ComputeFullV);
    R_out = svd.matrixV() * svd.matrixU().transpose();
    if (R_out.determinant() < 0.0) {
        Eigen::Matrix3d V = svd.matrixV();
        V.col(2) *= -1.0;
        R_out = V * svd.matrixU().transpose();
    }
    t_out = ct - R_out * cs;
}

int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "Usage: bcf_exp <vol.off> <surf.off> <intra.off> <out_prefix> [options]\n"
                  << "Options:\n"
                  << "  --mode baseline|corot|frame|corot_frame  (default: baseline)\n"
                  << "  --iters N          (default: 200)\n"
                  << "  --update_every K   (default: 25)\n"
                  << "  --tau T            (default: 0.01)\n"
                  << "  --nu NU            (default: 0.49)\n"
                  << "  --energy_reg L     (default: 0.0)\n"
                  << "  --restart 0|1      (default: 0)\n"
                  << "  --sync_vol 0|1     (default: 1)\n"
                  << "  --huber D          (default: 0.0, off)\n";
        return 1;
    }

    std::string vol_path = argv[1];
    std::string surf_path = argv[2];
    std::string intra_path = argv[3];
    std::string out_prefix = argv[4];

    std::string mode = "baseline";
    std::string schedule = "uniform";
    int nIters = 200;
    int update_every = 40;
    double tau = 0.01;
    double nu = 0.49;
    double E = 1.0;
    double energy_reg = 0.0;
    double map_alpha = 0.0;
    bool use_restart = false;
    bool sync_vol = true;
    double huber_delta = 0.0;
    double reset_f_scale = 1.0;

    for (int i = 5; i + 1 < argc; i += 2) {
        std::string k = argv[i], v = argv[i + 1];
        if (k == "--mode") mode = v;
        else if (k == "--schedule") schedule = v;
        else if (k == "--iters") nIters = std::stoi(v);
        else if (k == "--update_every") update_every = std::stoi(v);
        else if (k == "--tau") tau = std::stod(v);
        else if (k == "--nu") nu = std::stod(v);
        else if (k == "--energy_reg" || k == "--el_reg") energy_reg = std::stod(v);
        else if (k == "--map_alpha") map_alpha = std::stod(v);
        else if (k == "--restart") use_restart = (std::stoi(v) != 0);
        else if (k == "--sync_vol") sync_vol = (std::stoi(v) != 0);
        else if (k == "--huber") huber_delta = std::stod(v);
        else if (k == "--reset_f") reset_f_scale = std::stod(v);
    }

    bool use_corot = (mode == "corot" || mode == "corot_frame");
    bool use_frame = (mode == "frame" || mode == "corot_frame");

    try {
        auto t0 = std::chrono::steady_clock::now();
        auto vol = read_off(vol_path);
        auto surf = read_off(surf_path);
        auto intra = read_off(intra_path);

        int nV = (int)vol.pts.size();
        // Exact same 0.01mm floor truncation as original BCF-FEM for apples-to-apples comparison
        std::vector<Eigen::Vector3d> x0(nV);
        for (int i = 0; i < nV; ++i) {
            float fx = std::floor(vol.pts[i].x() * 100.0f) / 100.0f;
            float fy = std::floor(vol.pts[i].y() * 100.0f) / 100.0f;
            float fz = std::floor(vol.pts[i].z() * 100.0f) / 100.0f;
            x0[i] = Eigen::Vector3d(fx, fy, fz);
        }

        // Map surface vertices to volume node indices
        int nS = (int)surf.pts.size();
        std::vector<int> surf_to_vol(nS, -1);
        for (int i = 0; i < nS; ++i) {
            float fx = std::floor(surf.pts[i].x() * 100.0f) / 100.0f;
            float fy = std::floor(surf.pts[i].y() * 100.0f) / 100.0f;
            float fz = std::floor(surf.pts[i].z() * 100.0f) / 100.0f;
            for (int j = 0; j < nV; ++j) {
                if ((float)x0[j].x() == fx && (float)x0[j].y() == fy && (float)x0[j].z() == fz) {
                    surf_to_vol[i] = j;
                    break;
                }
            }
            if (surf_to_vol[i] < 0) throw std::runtime_error("Unmapped surface vertex");
        }

        // Deduplicate surface triangles (volume_surf.off often has each face twice!)
        std::vector<std::array<int, 3>> match_tris;
        std::set<std::array<int, 3>> seen_tris;
        for (const auto& c : surf.cells) {
            std::array<int, 3> tri = {surf_to_vol[c[0]], surf_to_vol[c[1]], surf_to_vol[c[2]]};
            std::array<int, 3> key = tri;
            std::sort(key.begin(), key.end());
            if (seen_tris.insert(key).second) {
                match_tris.push_back(tri);
            }
        }

        auto elems = precompute_tets(x0, vol.cells, E, nu);

        Eigen::VectorXd u = Eigen::VectorXd::Zero(3 * nV);
        Eigen::VectorXd f = Eigen::VectorXd::Zero(3 * nV);
        Eigen::VectorXd fOld = Eigen::VectorXd::Zero(3 * nV);
        Eigen::VectorXd p = Eigen::VectorXd::Zero(3 * nV);
        Eigen::VectorXd f_rhs_offset = Eigen::VectorXd::Zero(3 * nV);
        Eigen::VectorXd f_rot = Eigen::VectorXd::Zero(3 * nV);
        Eigen::VectorXd f_spring_ref = Eigen::VectorXd::Zero(3 * nV);

        Eigen::SparseMatrix<double> K;
        assemble_corotational(nV, elems, x0, u, surf_to_vol, tau, false, K, f_rot);
        CSRMap cmap;
        if (use_corot) cmap = build_csr_map(K, elems, surf_to_vol);

        Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver;
        solver.analyzePattern(K);
        solver.factorize(K);
        if (solver.info() != Eigen::Success) throw std::runtime_error("Initial LDLT failed");
        Eigen::VectorXd u_offset = Eigen::VectorXd::Zero(3 * nV);

        std::set<int> geom_iters = {5, 12, 25, 45, 75, 115, 160};
        std::set<int> two_iters = {40, 100};
        std::set<int> three_iters = {20, 60, 110};

        int m = (int)intra.pts.size();
        std::vector<Eigen::Vector3f> cur_pos(nV);
        std::vector<double> dist_vec(3 * m);
        std::vector<float> bary_vec(3 * m);
        std::vector<int> node_vec(3 * m);
        std::vector<double> weight_vec(m, 1.0);

        TriBVH bvh;
        int nesterov_k = 0;
        double last_data_term = 0.0;

        for (int iter = 0; iter < nIters; ++iter) {
            bool do_update = false;
            if ((use_corot || use_frame) && iter > 0) {
                if (schedule == "geom") do_update = (geom_iters.count(iter) > 0);
                else if (schedule == "two") do_update = (two_iters.count(iter) > 0);
                else if (schedule == "three") do_update = (three_iters.count(iter) > 0);
                else do_update = (iter % update_every == 0);
            }
            if (do_update) {
                // Current displacement u from current f
                u = solver.solve(f + f_rot + f_spring_ref);
                if (use_corot) {
                    update_corotational_inplace(nV, elems, x0, u, cmap, tau, K, f_rot);
                    solver.factorize(K);
                    if (solver.info() != Eigen::Success) throw std::runtime_error("Corot LDLT failed");
                }
                if (use_frame) {
                    Eigen::VectorXd f_spring_old = f_spring_ref;
                    Eigen::Matrix3d Rg;
                    Eigen::Vector3d tg;
                    compute_global_rigid_frame(x0, u, Rg, tg);
                    f_spring_ref.setZero();
                    for (int id : surf_to_vol) {
                        Eigen::Vector3d u_rigid = (Rg - Eigen::Matrix3d::Identity()) * x0[id] + tg;
                        f_spring_ref.segment<3>(3 * id) = tau * u_rigid;
                    }
                    f += (f_spring_old - f_spring_ref);
                }
                u_offset = solver.solve(f_rot + f_spring_ref);
                f *= reset_f_scale;
                fOld = f;
                nesterov_k = 0;
            }

            double gamma = (double)nesterov_k / (double)(nesterov_k + 3);
            p = f + gamma * (f - fOld);
            fOld = f;

            // Solve u(p)
            u = solver.solve(p + f_rot + f_spring_ref);
            for (int i = 0; i < nV; ++i) {
                cur_pos[i] = Eigen::Vector3f(
                    (float)(x0[i].x() + u[3 * i + 0]),
                    (float)(x0[i].y() + u[3 * i + 1]),
                    (float)(x0[i].z() + u[3 * i + 2]));
            }

            // Build BVH & compute correspondences in parallel
            bvh.build(cur_pos, match_tris);
            double sum_d2 = 0.0;
            #pragma omp parallel for reduction(+:sum_d2) schedule(static)
            for (int i = 0; i < m; ++i) {
                Eigen::Vector3f cpt;
                float b0, b1, b2, d2;
                int fid;
                bvh.query(intra.pts[i], cpt, b0, b1, b2, d2, fid);
                sum_d2 += (double)d2;
                double dx = (double)cpt.x() - (double)intra.pts[i].x();
                double dy = (double)cpt.y() - (double)intra.pts[i].y();
                double dz = (double)cpt.z() - (double)intra.pts[i].z();
                double w = 1.0;
                if (huber_delta > 0.0) {
                    double dist = std::sqrt((double)d2);
                    if (dist > huber_delta) w = huber_delta / dist;
                }
                weight_vec[i] = w;
                dist_vec[3 * i + 0] = dx;
                dist_vec[3 * i + 1] = dy;
                dist_vec[3 * i + 2] = dz;
                bary_vec[3 * i + 0] = b0;
                bary_vec[3 * i + 1] = b1;
                bary_vec[3 * i + 2] = b2;
                node_vec[3 * i + 0] = match_tris[fid][0];
                node_vec[3 * i + 1] = match_tris[fid][1];
                node_vec[3 * i + 2] = match_tris[fid][2];
            }
            last_data_term = sum_d2 / (double)m;

            // Assemble m_grad = dJ/du
            Eigen::VectorXd grad_u = Eigen::VectorXd::Zero(3 * nV);
            for (int i = 0; i < m; ++i) {
                double w = weight_vec[i];
                double dx = w * dist_vec[3 * i + 0];
                double dy = w * dist_vec[3 * i + 1];
                double dz = w * dist_vec[3 * i + 2];
                for (int a = 0; a < 3; ++a) {
                    int vid = node_vec[3 * i + a];
                    double ba = (double)bary_vec[3 * i + a];
                    grad_u[3 * vid + 0] += dx * ba;
                    grad_u[3 * vid + 1] += dy * ba;
                    grad_u[3 * vid + 2] += dz * ba;
                }
            }

            // Adjoint solve: dJ/df = K^{-1} grad_u / m
            Eigen::VectorXd dJdf = solver.solve(grad_u) / (double)m;

            // Rotation-invariant co-rotational elastic energy regularization:
            // J_el = 0.5 * eff_reg * u_el^T K(R) u_el, where u_el = u - u_offset = K(R)^{-1} P_S p
            // Noise-adaptive MAP weight: eff_reg = map_alpha * median(d_i^2) / m (after initial burn-in iter >= 20)
            double eff_reg = energy_reg;
            if (map_alpha > 0.0 && iter >= 20) {
                std::vector<double> d2_all(m);
                for (int i = 0; i < m; ++i) {
                    double dx = dist_vec[3 * i + 0], dy = dist_vec[3 * i + 1], dz = dist_vec[3 * i + 2];
                    d2_all[i] = dx * dx + dy * dy + dz * dz;
                }
                std::nth_element(d2_all.begin(), d2_all.begin() + m / 2, d2_all.end());
                double med_d2 = d2_all[m / 2];
                eff_reg += map_alpha * med_d2 / (double)m;
            }
            Eigen::VectorXd u_el;
            if (eff_reg > 0.0) {
                u_el = u - u_offset;
                dJdf += eff_reg * u_el;
            }

            // Restrict dJdf to surface force vertices S
            Eigen::VectorXd dJdf_S = Eigen::VectorXd::Zero(3 * nV);
            for (int id : surf_to_vol) {
                dJdf_S.segment<3>(3 * id) = dJdf.segment<3>(3 * id);
            }

            // Exact quadratic line search updateAlpha (with zero-denominator guard)
            Eigen::VectorXd du_step = solver.solve(dJdf_S);
            double top = 0.0, bot = 0.0;
            for (int i = 0; i < m; ++i) {
                double w = weight_vec[i];
                double f1 = 0.0, f2 = 0.0, f3 = 0.0;
                for (int a = 0; a < 3; ++a) {
                    int vid = node_vec[3 * i + a];
                    double ba = (double)bary_vec[3 * i + a];
                    f1 += du_step[3 * vid + 0] * ba;
                    f2 += du_step[3 * vid + 1] * ba;
                    f3 += du_step[3 * vid + 2] * ba;
                }
                top += w * (f1 * dist_vec[3 * i + 0] + f2 * dist_vec[3 * i + 1] + f3 * dist_vec[3 * i + 2]);
                bot += w * (f1 * f1 + f2 * f2 + f3 * f3);
            }
            if (eff_reg > 0.0) {
                top += (double)m * eff_reg * u_el.dot(dJdf_S);
                bot += (double)m * eff_reg * du_step.dot(dJdf_S);
            }
            double alp = (bot > 1e-18) ? (top / bot) : 0.0;

            for (int id : surf_to_vol) {
                f.segment<3>(3 * id) = p.segment<3>(3 * id) - alp * dJdf_S.segment<3>(3 * id);
            }

            // Optional O'Donoghue-Candes adaptive Nesterov restart
            if (use_restart && (p - f).dot(f - fOld) > 0.0) {
                nesterov_k = 0;
            } else {
                nesterov_k++;
            }
        }

        // Final displacement
        if (sync_vol) {
            u = solver.solve(f + f_rot + f_spring_ref);
            for (int i = 0; i < nV; ++i) {
                cur_pos[i] = Eigen::Vector3f(
                    (float)(x0[i].x() + u[3 * i + 0]),
                    (float)(x0[i].y() + u[3 * i + 1]),
                    (float)(x0[i].z() + u[3 * i + 2]));
            }
        }

        write_off(out_prefix + "deformed_liver_volumetric.off", cur_pos, vol.cells);
        auto t1 = std::chrono::steady_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        std::cout << "DONE mode=" << mode << " iters=" << nIters
                  << " data_term=" << std::fixed << std::setprecision(6) << last_data_term
                  << " time_s=" << std::setprecision(3) << sec << "\n";
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
