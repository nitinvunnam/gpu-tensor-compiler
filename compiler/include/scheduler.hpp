#pragma once

#include "ir.hpp"
#include "fusion.hpp"
#include "hardware.hpp"

struct ScheduleConfig {
    int blockSize;
    int numWarps;
    double estimatedTime;
};

ScheduleConfig selectBestSchedule(const Graph& graph, const FusionGroup& group, const HardwareConfig& hardware);