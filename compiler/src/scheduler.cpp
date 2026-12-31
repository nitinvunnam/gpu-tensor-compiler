#include "scheduler.hpp"
#include "cost_model.hpp"
#include <vector>
#include <limits>
#include <stdexcept>
#include <cmath>

ScheduleConfig selectBestSchedule(const Graph& graph, const FusionGroup& group, const HardwareConfig& hardware){
    std::vector<int> blockSizes = {128, 256, 512, 1024, 2048};
    std::vector<int> numWarps = {1, 2, 4, 8};

    ScheduleConfig config {};
    config.estimatedTime = std::numeric_limits<double>::infinity();

    for(int blockSize : blockSizes){
        for(int warps: numWarps){
            double time = estimateKernelTime(graph, group, hardware, blockSize, warps);
            if(time < config.estimatedTime){
                config.estimatedTime = time;
                config.blockSize = blockSize;
                config.numWarps = warps;
            }
        }
    }
    if (!std::isfinite(config.estimatedTime)) {
        throw std::runtime_error("No valid scheduling configuration found");
    }
    return config;
}