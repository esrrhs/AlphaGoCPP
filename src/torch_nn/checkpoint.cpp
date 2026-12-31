#include "torch_nn/checkpoint.h"

#include <filesystem>
#include <fstream>
#include <sstream>

namespace torch_nn {

void saveCheckpoint(const GoNet& net, const std::string& dir, int64_t update, int sims,
                    uint64_t seed) {
    std::filesystem::create_directories(dir);
    net->save(dir + "/model.pt");
    std::ofstream ofs(dir + "/meta.txt");
    ofs << "update " << update << "\n"
        << "channels " << net->config.channels << "\n"
        << "blocks " << net->config.blocks << "\n"
        << "value_hidden " << net->config.valueHidden << "\n"
        << "sims " << sims << "\n"
        << "seed " << seed << "\n";
}

bool readMeta(const std::string& dir, CheckpointMeta& meta) {
    std::ifstream ifs(dir + "/meta.txt");
    if (!ifs) return false;
    std::string key;
    while (ifs >> key) {
        if (key == "update") ifs >> meta.update;
        else if (key == "channels") ifs >> meta.config.channels;
        else if (key == "blocks") ifs >> meta.config.blocks;
        else if (key == "value_hidden") ifs >> meta.config.valueHidden;
        else if (key == "sims") ifs >> meta.sims;
        else if (key == "seed") ifs >> meta.seed;
    }
    return true;
}

bool loadCheckpoint(GoNet& net, const std::string& dir) {
    const std::string path = dir + "/model.pt";
    if (!std::filesystem::exists(path)) return false;
    net->load(path);
    return true;
}

}  // namespace torch_nn
