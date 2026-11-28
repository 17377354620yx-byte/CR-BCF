import argparse
from pathlib import Path

import numpy as np
import pyvista as pv

def cal_error(gt, pred, print_error=False):
    diff = np.linalg.norm(gt - pred, axis=1)
    diff_mean = np.mean(diff)
    diff_std = np.std(diff)
    diff_max = np.max(diff)

    diff = pred - gt
    RE = np.sqrt(np.sum(diff * diff) / len(diff))
    if print_error:
        print("mean error: %0.2f, max: %0.2f, std: %0.2f, RE: %0.2f" % (diff_mean, diff_max, diff_std, RE))
    return diff_mean, diff_max, diff_std, RE

def read_off_file(filename):
    vertices = []
    element = []

    with open(filename, 'r') as file:
        lines = file.readlines()

        if not lines[0].strip() == 'OFF':
            raise ValueError("Invalid OFF file format.")

        num_vertices, num_faces, _ = map(int, lines[1].split())

        for line in lines[2:2 + num_vertices]:
            vertex = list(map(float, line.split()))
            vertices.append(vertex)

        for line in lines[2 + num_vertices:]:
            face = list(map(int, line.split()[1:]))
            element.append(face)

    return np.asarray(vertices), element


def eva_off_txt(src_file, src_def_file, src_marker_file, tgt_marker_file):

    src, _ = read_off_file(src_file)
    src_def, _ = read_off_file(src_def_file)

    src_marker = np.loadtxt(src_marker_file)
    tgt_marker = np.loadtxt(tgt_marker_file)

    flow = src_def - src
    src_flow_poly = pv.PolyData(src)
    src_flow_poly['x'] = flow[:, 0]
    src_flow_poly['y'] = flow[:, 1]
    src_flow_poly['z'] = flow[:, 2]

    src_marker_poly = pv.PolyData(src_marker)
    src_marker_poly = src_marker_poly.interpolate(src_flow_poly, radius=10, n_points=4)

    inter_flow = np.zeros([len(src_marker_poly.points), 3])
    inter_flow[:, 0] = src_marker_poly['x']
    inter_flow[:, 1] = src_marker_poly['y']
    inter_flow[:, 2] = src_marker_poly['z']

    src_marker_warp = src_marker + inter_flow

    diff_mean, diff_max, diff_std, RE = cal_error(tgt_marker, src_marker_warp, print_error=False)

    # diff_mean_before, _, _, _ = cal_error(tgt_marker, src_marker, print_error=True)
    # print("\n")
    return diff_mean, diff_max, diff_std, RE, src_marker_warp


def main():
    parser = argparse.ArgumentParser(description="Evaluate Our_phantoms registration results.")
    default_root = Path(__file__).resolve().parents[2] / "BCF-FEM" / "Dataset" / "Our_phantoms"
    parser.add_argument("--root", type=Path, default=default_root, help="Dataset directory containing list.txt")
    parser.add_argument("--results-dir", type=Path, help="Registration directory (default: <root>/Result)")
    parser.add_argument("--output-dir", type=Path, help="Predicted markers directory (default: <root>/Result_markers)")
    parser.add_argument("--case-index", type=int, help="Evaluate only this zero-based row of list.txt")
    args = parser.parse_args()

    result_dir = args.results_dir or args.root / "Result"
    output_dir = args.output_dir or args.root / "Result_markers"
    file_list = np.loadtxt(args.root / "list.txt", dtype=str, ndmin=2)
    case_indices = range(len(file_list))
    if args.case_index is not None:
        if args.case_index not in case_indices:
            parser.error("--case-index must be a valid zero-based row of list.txt")
        case_indices = (args.case_index,)
    output_dir.mkdir(parents=True, exist_ok=True)

    for index in case_indices:
        source, target, src_marker, tgt_marker = file_list[index]
        src_file = args.root / Path(source).with_name("volume.off")
        src_def_file = result_dir / f"{index}_deformed_liver_volumetric.off"
        diff_mean, diff_max, diff_std, rms, src_marker_warp = eva_off_txt(
            src_file, src_def_file, args.root / src_marker, args.root / tgt_marker
        )
        np.savetxt(output_dir / f"{index}.txt", src_marker_warp)
        print(f"{index} {target}  mean={diff_mean:.2f}  std={diff_std:.2f}  max={diff_max:.2f}  RMS={rms:.2f}")


if __name__ == "__main__":
    main()
