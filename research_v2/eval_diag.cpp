#include <Eigen/Dense>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

struct OffMesh {
    std::vector<Eigen::Vector3d> pts;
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

static std::vector<Eigen::Vector3d> read_points(const std::string& path) {
    if (path.size() >= 4 && path.substr(path.size() - 4) == ".off") {
        return read_off(path).pts;
    }
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open points: " + path);
    std::vector<Eigen::Vector3d> pts;
    double x, y, z;
    while (in >> x >> y >> z) {
        pts.emplace_back(x, y, z);
    }
    return pts;
}

static double quantile(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double idx = q * (v.size() - 1);
    size_t lo = (size_t)std::floor(idx);
    size_t hi = (size_t)std::ceil(idx);
    double t = idx - lo;
    return v[lo] * (1.0 - t) + v[hi] * t;
}

// PyVista PolyData.interpolate(radius=10, n_points=4, sharpness=2) uses vtkGaussianKernel:
// w(r) = exp(-(sharpness * r / radius)^2) for k nearest points (with n_points=4, radius=10).
// Note: in VTK vtkPointInterpolator with vtkGaussianKernel(radius=10, sharpness=2) and NClosest=4:
// wait: PyVista default sets kernel='gaussian', radius=10, n_points=4 -> when n_points is passed,
// VTK uses FindClosestNPoints(4) and Gaussian weight exp(-(sharpness*r/radius)^2) OR Shepard 1/r^2.
// We can check exact match against build/Our_phantoms-eval/0.txt!
static std::vector<Eigen::Vector3d> interpolate_markers(
    const std::vector<Eigen::Vector3d>& src,
    const std::vector<Eigen::Vector3d>& def,
    const std::vector<Eigen::Vector3d>& markers,
    double radius = 10.0,
    int n_points = 4,
    double sharpness = 2.0)
{
    std::vector<Eigen::Vector3d> warped(markers.size());
    const int N = (int)src.size();
    const double inv_r2 = (sharpness / radius) * (sharpness / radius);

    #pragma omp parallel for schedule(static)
    for (int m = 0; m < (int)markers.size(); ++m) {
        const auto& p = markers[m];
        // Find n_points closest points in src
        std::vector<std::pair<double, int>> best;
        best.reserve(n_points + 1);
        for (int i = 0; i < N; ++i) {
            double d2 = (src[i] - p).squaredNorm();
            if ((int)best.size() < n_points) {
                best.emplace_back(d2, i);
                if ((int)best.size() == n_points) {
                    std::sort(best.begin(), best.end());
                }
            } else if (d2 < best.back().first) {
                best.back() = {d2, i};
                for (int k = n_points - 1; k > 0 && best[k].first < best[k - 1].first; --k) {
                    std::swap(best[k], best[k - 1]);
                }
            }
        }
        Eigen::Vector3d flow = Eigen::Vector3d::Zero();
        double wsum = 0.0;
        for (const auto& kv : best) {
            double w = std::exp(-inv_r2 * kv.first);
            flow += w * (def[kv.second] - src[kv.second]);
            wsum += w;
        }
        if (wsum > 0.0) flow /= wsum;
        warped[m] = p + flow;
    }
    return warped;
}

static void kabsch_analysis(
    const std::vector<Eigen::Vector3d>& src,
    const std::vector<Eigen::Vector3d>& tgt,
    double& rigid_rot_deg,
    double& rigid_trans_mm,
    double& rigid_resid_mean_mm,
    double& init_tre_mean_mm)
{
    int n = (int)src.size();
    Eigen::Vector3d cs = Eigen::Vector3d::Zero(), ct = Eigen::Vector3d::Zero();
    double sum_init = 0.0;
    for (int i = 0; i < n; ++i) {
        cs += src[i];
        ct += tgt[i];
        sum_init += (tgt[i] - src[i]).norm();
    }
    init_tre_mean_mm = sum_init / n;
    cs /= n;
    ct /= n;
    Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
    for (int i = 0; i < n; ++i) {
        H += (src[i] - cs) * (tgt[i] - ct).transpose();
    }
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(H, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d R = svd.matrixV() * svd.matrixU().transpose();
    if (R.determinant() < 0) {
        Eigen::Matrix3d V = svd.matrixV();
        V.col(2) *= -1.0;
        R = V * svd.matrixU().transpose();
    }
    double tr = std::max(-1.0, std::min(3.0, R.trace()));
    rigid_rot_deg = std::acos(std::max(-1.0, std::min(1.0, 0.5 * (tr - 1.0)))) * 180.0 / 3.14159265358979323846;
    Eigen::Vector3d t = ct - R * cs;
    rigid_trans_mm = (ct - cs).norm();
    double sum_res = 0.0;
    for (int i = 0; i < n; ++i) {
        sum_res += (R * src[i] + t - tgt[i]).norm();
    }
    rigid_resid_mean_mm = sum_res / n;
}

int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "Usage: eval_diag <src_vol.off> <def_vol.off> <src_marker> <tgt_marker> [tgt_pts.off] [ref_warped_marker.txt]\n";
        return 1;
    }
    try {
        auto src_mesh = read_off(argv[1]);
        auto def_mesh = read_off(argv[2]);
        auto src_m = read_points(argv[3]);
        auto tgt_m = read_points(argv[4]);
        if (src_mesh.pts.size() != def_mesh.pts.size()) {
            throw std::runtime_error("Vertex count mismatch");
        }
        if (src_m.size() != tgt_m.size()) {
            throw std::runtime_error("Marker count mismatch");
        }

        auto warped = interpolate_markers(src_mesh.pts, def_mesh.pts, src_m);

        // Optional verification against PyVista output
        if (argc >= 7 && std::string(argv[6]) != "-") {
            auto ref = read_points(argv[6]);
            double max_diff = 0.0;
            for (size_t i = 0; i < std::min(ref.size(), warped.size()); ++i) {
                max_diff = std::max(max_diff, (ref[i] - warped[i]).norm());
            }
            std::cout << "PYVISTA_VERIFY max_abs_diff_mm=" << std::setprecision(8) << max_diff << "\n";
        }

        std::vector<double> tres(src_m.size());
        double sum_sq = 0.0;
        for (size_t i = 0; i < src_m.size(); ++i) {
            tres[i] = (warped[i] - tgt_m[i]).norm();
            sum_sq += tres[i] * tres[i];
        }
        double tre_mean = std::accumulate(tres.begin(), tres.end(), 0.0) / tres.size();
        double tre_med = quantile(tres, 0.5);
        double tre_p95 = quantile(tres, 0.95);
        double tre_max = *std::max_element(tres.begin(), tres.end());
        double tre_rms = std::sqrt(sum_sq / tres.size());

        // Kabsch analysis of ground truth deformation
        double gt_rot_deg = 0, gt_trans_mm = 0, gt_nonrigid_mm = 0, init_tre_mm = 0;
        kabsch_analysis(src_m, tgt_m, gt_rot_deg, gt_trans_mm, gt_nonrigid_mm, init_tre_mm);

        // Element Jacobian & Polar-Decomposition Rotation Analysis (using actual floored FEM ref)
        const int nV = (int)src_mesh.pts.size();
        std::vector<Eigen::Vector3d> floored(nV);
        for (int i = 0; i < nV; ++i) {
            floored[i].x() = std::floor((float)src_mesh.pts[i].x() * 100.0f) / 100.0f;
            floored[i].y() = std::floor((float)src_mesh.pts[i].y() * 100.0f) / 100.0f;
            floored[i].z() = std::floor((float)src_mesh.pts[i].z() * 100.0f) / 100.0f;
        }

        const int nT = (int)src_mesh.cells.size();
        std::vector<double> detF_raw(nT), detF_fem(nT), rot_deg(nT);
        int inv_raw = 0, inv_fem = 0;
        #pragma omp parallel for reduction(+:inv_raw,inv_fem)
        for (int e = 0; e < nT; ++e) {
            const auto& c = src_mesh.cells[e];
            Eigen::Matrix3d Ds_raw, Ds_fem, Dm;
            for (int k = 0; k < 3; ++k) {
                Ds_raw.col(k) = src_mesh.pts[c[k + 1]] - src_mesh.pts[c[0]];
                Ds_fem.col(k) = floored[c[k + 1]] - floored[c[0]];
                Dm.col(k) = def_mesh.pts[c[k + 1]] - def_mesh.pts[c[0]];
            }
            double det_raw = Ds_raw.determinant();
            double det_fem = Ds_fem.determinant();
            double det_m = Dm.determinant();
            detF_raw[e] = det_m / det_raw;
            detF_fem[e] = det_m / det_fem;
            if (detF_raw[e] <= 0.0) inv_raw++;
            if (detF_fem[e] <= 0.0) inv_fem++;

            Eigen::Matrix3d F = Dm * Ds_fem.inverse();
            Eigen::JacobiSVD<Eigen::Matrix3d> svd(F, Eigen::ComputeFullU | Eigen::ComputeFullV);
            Eigen::Matrix3d R = svd.matrixU() * svd.matrixV().transpose();
            if (R.determinant() < 0) {
                Eigen::Matrix3d U = svd.matrixU();
                U.col(2) *= -1.0;
                R = U * svd.matrixV().transpose();
            }
            double tr = std::max(-1.0, std::min(3.0, R.trace()));
            rot_deg[e] = std::acos(std::max(-1.0, std::min(1.0, 0.5 * (tr - 1.0)))) * 180.0 / 3.14159265358979323846;
        }

        // Optional target point cloud RMSE (nearest vertex in def_mesh)
        double surf_rmse = -1.0;
        if (argc >= 6 && std::string(argv[5]) != "-") {
            auto tgt_pts = read_points(argv[5]);
            double ssum = 0.0;
            #pragma omp parallel for reduction(+:ssum)
            for (int i = 0; i < (int)tgt_pts.size(); ++i) {
                double best = std::numeric_limits<double>::max();
                for (int j = 0; j < nV; ++j) {
                    double d2 = (def_mesh.pts[j] - tgt_pts[i]).squaredNorm();
                    if (d2 < best) best = d2;
                }
                ssum += best;
            }
            surf_rmse = std::sqrt(ssum / tgt_pts.size());
        }

        std::cout << std::fixed << std::setprecision(4)
                  << "init_tre=" << init_tre_mm
                  << " gt_rot_deg=" << gt_rot_deg
                  << " gt_nonrigid=" << gt_nonrigid_mm
                  << " | TRE_mean=" << tre_mean
                  << " med=" << tre_med
                  << " p95=" << tre_p95
                  << " max=" << tre_max
                  << " rms=" << tre_rms
                  << " | surf_rmse=" << surf_rmse
                  << " | detF_fem=[" << *std::min_element(detF_fem.begin(), detF_fem.end())
                  << "," << quantile(detF_fem, 0.5)
                  << "," << *std::max_element(detF_fem.begin(), detF_fem.end()) << "]"
                  << " inv_fem=" << inv_fem
                  << " inv_raw=" << inv_raw
                  << " | elem_rot_deg(mean/p95/max)="
                  << std::accumulate(rot_deg.begin(), rot_deg.end(), 0.0) / rot_deg.size()
                  << "/" << quantile(rot_deg, 0.95)
                  << "/" << *std::max_element(rot_deg.begin(), rot_deg.end())
                  << "\n";
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
