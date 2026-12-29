#pragma once

#include <vector>
#include <string>

struct HardwareConfig{
    std::string name;
    double memoryBandwidth; //bytes per second
    double computeThroughput; //FP32 FLOPs/seconds
    int numSMs;
    int warpSize; //threads per warp
    int maxWarpsPerSM;
    int registersPerSM;
    int maxThreadsPerBlock;
    int maxBlocksPerSM;
    double launchOverhead; //kernel launch overhead in seconds
};

HardwareConfig getRTX3060();
HardwareConfig getA100();