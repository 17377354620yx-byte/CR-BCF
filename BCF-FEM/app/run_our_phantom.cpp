#include "run_registration.h"

#include <chrono>
#include <sstream>
#include <sys/stat.h>
#include <utility>

static std::string directoryPrefix(std::string path) {
    if (!path.empty() && path.back() != '/' && path.back() != '\\')
        path += '/';
    return path;
}

int main(int argc, char* argv[]) {
    if (argc < 3 || argc > 4) {
        std::cerr << "Usage: run_our_phantom <dataset-dir> <existing-output-dir> [case-index]\n"
                  << "case-index is a zero-based row in list.txt. Omit it to run all cases.\n";
        return 1;
    }

    const std::string dataset = directoryPrefix(argv[1]);
    const std::string output = directoryPrefix(argv[2]);
    std::size_t selected = 0;
    if (argc == 4) {
        const std::string arg(argv[3]);
        std::istringstream number(arg);
        if (arg.find_first_not_of("0123456789") != std::string::npos || !(number >> selected)) {
            std::cerr << "Invalid case index: " << arg << '\n';
            return 1;
        }
    }

    std::ifstream list(dataset + "list.txt");
    if (!list) {
        std::cerr << "Cannot open " << dataset << "list.txt\n";
        return 1;
    }

    struct _stat outputInfo;
    if (output.empty() || _stat((output + ".").c_str(), &outputInfo) != 0 ||
        !(outputInfo.st_mode & _S_IFDIR)) {
        std::cerr << "Create the output directory first: " << output << '\n';
        return 1;
    }

    std::vector<std::pair<std::string, std::string>> cases;
    for (std::string line; std::getline(list, line);) {
        std::istringstream row(line);
        std::string source, target, sourceMarker, targetMarker, extra;
        if (!(row >> source))
            continue;
        if (!(row >> target >> sourceMarker >> targetMarker) || row >> extra) {
            std::cerr << "Expected four paths in list.txt for case " << cases.size() << '\n';
            return 1;
        }
        cases.emplace_back(source, target);
    }

    if (cases.empty() || (argc == 4 && selected >= cases.size())) {
        std::cerr << "No matching case in " << dataset << "list.txt\n";
        return 1;
    }

    const std::size_t first = argc == 4 ? selected : 0;
    const std::size_t end = argc == 4 ? selected + 1 : cases.size();
    for (std::size_t index = first; index < end; ++index) {
        const auto& source = cases[index].first;
        const auto& target = cases[index].second;
        const std::string sourceDir = dataset + source.substr(0, source.find_last_of("/\\") + 1);
        const std::string volume = sourceDir + "volume.off";
        const std::string surface = sourceDir + "volume_surf.off";
        const std::string cloud = dataset + target;

        for (const auto& input : {volume, surface, cloud}) {
            if (!std::ifstream(input)) {
                std::cerr << "Cannot open " << input << '\n';
                return 1;
            }
        }

        const auto prefix = output + std::to_string(index) + "_";
        std::cout << "Case " << index << ": " << target << std::endl;
        const auto start = std::chrono::steady_clock::now();
        test_phantom(prefix, volume, surface, surface, cloud);
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
        std::cout << "Case " << index << " total registration time: "
                  << elapsed.count() << " seconds" << std::endl;
    }
}
