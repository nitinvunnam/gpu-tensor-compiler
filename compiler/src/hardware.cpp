#include "hardware.hpp"

HardwareConfig getRTX3060(){
    HardwareConfig config{};

    config.name = "RTX 3060";
    config.memoryBandwidth = 360e9;
    config.computeThroughput = 12.7e12;
    config.numSMs = 28;
    config.warpSize = 32;
    config.maxWarpsPerSM = 48;
    config.registersPerSM = 65536;
    config.maxThreadsPerBlock = 1024;
    config.maxBlocksPerSM = 16;
    config.launchOverhead = 5e-6;

    return config;
}

HardwareConfig getA100(){
    HardwareConfig config{};

    config.name = "A100";
    config.memoryBandwidth = 1555e9;
    config.computeThroughput = 19.5e12;
    config.numSMs = 108;
    config.warpSize = 32;
    config.maxWarpsPerSM = 64;
    config.registersPerSM = 65536;
    config.maxThreadsPerBlock = 1024;
    config.maxBlocksPerSM = 32;
    config.launchOverhead = 5e-6;

    return config;
}