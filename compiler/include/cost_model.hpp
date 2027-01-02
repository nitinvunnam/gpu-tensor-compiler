#pragma once

#include <cstdint>
#include "ir.hpp"
#include "fusion.hpp"
#include "hardware.hpp"

std::int64_t estimateMemoryTraffic(const Graph& graph, const FusionGroup& group);
std::int64_t estimateOperations(const Graph& graph, const FusionGroup& group);
double estimateArithmeticIntensity(const Graph& graph, const FusionGroup& group);
double estimateMemoryTime(const Graph& graph, const FusionGroup& group, const HardwareConfig& hardware);
double estimateComputeTime(const Graph& graph, const FusionGroup& group, const HardwareConfig& hardware);
double estimateKernelTime(const Graph& graph, const FusionGroup& group, const HardwareConfig& hardware, int blockSize, int numWarps);
//need to account for block size, warp count, and occupancy
double estimateGraphTime(const Graph& graph, const std::vector<FusionGroup>& groups, const HardwareConfig& hardware, int blockSize, int numWarps);


//register pressure estimation
//when fusing values can remain in registers instead of going to global mem but registers are limited
//if fused kernel requires too manyr registers per thread, fewer warps can reside on an SM leading to decrease in occupancy

int estimatePeakLiveValues(const Graph& graph, const FusionGroup& group);
//purpose of above function is to determine maximum number of values that need to be kept alive simulateneously during execution of fused kernel
//value is live if it has already been loaded or computed or needed and is still needed by future operation
//once no longer needed, register could be reused

int estimateRegistersPerThread(const Graph& graph, const FusionGroup& group, const HardwareConfig& hardware, int blockSize, int numWarps);
//this is to see how many registers each thread needs for a particular fusion group and scheduling configuration
//threads per block (# of warps * warp size)
//elements per thread (block size/threads (round up))
//estimated registers per thread (peak live values * elements/thread + register overhead) 
//using fixed overhead of 16 registers to account for pointers, offsets, indexing, and other stuff


double estimateOccupancy(const Graph& graph, const FusionGroup& group, const HardwareConfig& hardware, int blockSize, int numWarps);

double estimateOccupancyEfficiency(const Graph& graph, const FusionGroup& group, const HardwareConfig& hardware, int blockSize, int numWarps);
//efficency function to see efficiency of low occupancy of fusing and if fusing is even profitable b/c of such low occupancy
//help us make a decision whether to fuse or not

double estimateGridUtilization(const Graph& graph, const FusionGroup& group, const HardwareConfig& hardware, int blockSize);
//how many SMs can max be utilized