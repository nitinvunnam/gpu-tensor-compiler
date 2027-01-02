#include "cost_model.hpp"
#include "analysis.hpp"
#include <cstdint>
#include <stdexcept>
#include <algorithm>
#include <unordered_set>
#include <limits>


std::int64_t estimateMemoryTraffic(const Graph& graph, const FusionGroup& group){
    //how much data GPU kernel needs to move between global memory and GPU processing units for this fusion group
    //dont count intermediate things because those can be in registers or on other on chip storage instead of going to global memory

    std::int64_t memoryTraffic = 0;
    
    for(int input : group.inputs){
        const Node& node = graph.getNode(input);
        memoryTraffic+=computeTensorBytes(node);
    }

    for(int output : group.outputs){
        const Node& node = graph.getNode(output);
        memoryTraffic+=computeTensorBytes(node);
    }

    return memoryTraffic;

}

std::int64_t estimateOperations(const Graph& graph, const FusionGroup& group){
    //estimate how many elementwise ops a fusion group performs

    std::int64_t operations = 0;

    for(int operation : group.operations){
        const Node& node = graph.getNode(operation);
        operations+=computeNumElements(node);
    }
    return operations;
}

double estimateArithmeticIntensity(const Graph& graph, const FusionGroup& group){
    //how much computation a kernel performs relative to how much data it moves
    std::int64_t memoryTraffic = estimateMemoryTraffic(graph, group);
    if(memoryTraffic == 0){
        throw std::runtime_error("Memory traffic cannot be zero");    
    }
    double arithmeticIntensity = static_cast<double>(estimateOperations(graph, group))/memoryTraffic;
    return arithmeticIntensity;
}

double estimateMemoryTime(const Graph& graph, const FusionGroup& group, const HardwareConfig& hardware){
    std::int64_t memoryTraffic = estimateMemoryTraffic(graph, group);

    if(hardware.memoryBandwidth <= 0){
        throw std::runtime_error("Memory bandwidth must be positive");    
    }

    double memoryTime = memoryTraffic/hardware.memoryBandwidth;
    return memoryTime;
}

double estimateComputeTime(const Graph& graph, const FusionGroup& group, const HardwareConfig& hardware){
    std::int64_t operations = estimateOperations(graph, group);

    if(hardware.computeThroughput <= 0){
        throw std::runtime_error("Compute throughput must be positive");    
    }

    return operations/hardware.computeThroughput;
}

double estimateKernelTime(const Graph& graph, const FusionGroup& group, const HardwareConfig& hardware, int blockSize, int numWarps){
    //Tkernel = Tlaunch + (max(Tmemory, Tcompute)/(efficiency * grid utilization)) 
    //divide by efficiency * grid utilization b/c lower eff and grid util means GPU processes less work per second so it takes longer to complete work

    double memoryTime = estimateMemoryTime(graph, group, hardware);
    double computeTime = estimateComputeTime(graph, group, hardware);
    double efficiency = estimateOccupancyEfficiency(graph, group, hardware, blockSize, numWarps);
    double gridUtilization = estimateGridUtilization(graph, group, hardware, blockSize);

    if(efficiency <= 0 || gridUtilization <= 0){
        return std::numeric_limits<double>::infinity(); //any configuarion with infinite estiamted exec time will lose to finite one
    }

    return hardware.launchOverhead + (std::max(memoryTime, computeTime)/(efficiency * gridUtilization));
}

double estimateGraphTime(const Graph& graph, const std::vector<FusionGroup>& groups, const HardwareConfig& hardware, int blockSize, int numWarps){
    double graphTime = 0;

    for(const FusionGroup& group : groups){
        graphTime+=estimateKernelTime(graph, group, hardware, blockSize, numWarps);
    }
    return graphTime;
}

int estimatePeakLiveValues(const Graph& graph, const FusionGroup& group){
    std::unordered_set<int> liveValues;
    std::vector<int> remainingUses(graph.getNodes().size(), 0);

    for(int operation : group.operations){
        const Node& node = graph.getNode(operation);
        for(int input : node.inputs){
            remainingUses[input]++;
        }
    }
    for(int output : group.outputs){
        remainingUses[output]++;
    }

    int peak = 0;
    for(int input : group.inputs){
        liveValues.insert(input);
    }
    peak = std::max(peak, static_cast<int>(liveValues.size()));

    for(int operation : group.operations){
        const Node& node = graph.getNode(operation);
        for(int input : node.inputs){
            if(liveValues.count(input)){
                remainingUses[input]--;
                if(remainingUses[input] == 0){
                    liveValues.erase(input);
                }
            }
        }
        liveValues.insert(operation);
        peak = std::max(peak, static_cast<int>(liveValues.size()));
    }
    return peak;
}

int estimateRegistersPerThread(const Graph& graph, const FusionGroup& group, const HardwareConfig& hardware, int blockSize, int numWarps){
    int threadsPerBlock = numWarps * hardware.warpSize;
    int elementsPerThread = ((blockSize + threadsPerBlock - 1)/threadsPerBlock);

    int registersPerThread = estimatePeakLiveValues(graph, group) * elementsPerThread + 16; //16 = register overhead

    return registersPerThread;
}

double estimateOccupancy(const Graph& graph, const FusionGroup& group, const HardwareConfig& hardware, int blockSize, int numWarps){

    //numWarps = warps/block
    int threadsPerBlock = numWarps * hardware.warpSize;
    int registersPerThread = estimateRegistersPerThread(graph, group, hardware, blockSize, numWarps);
    registersPerThread = ((registersPerThread + 7) / 8) * 8; //round to multiple of 8 
    int registerLimitedBlocks = hardware.registersPerSM/(registersPerThread * threadsPerBlock);

    int warpsPerBlock = numWarps;
    int warpLimitedBlocks = hardware.maxWarpsPerSM/warpsPerBlock;
    

    int blockLimit = hardware.maxBlocksPerSM;

    int residentBlocks = std::min({registerLimitedBlocks, warpLimitedBlocks, blockLimit});
    double occupancy = static_cast<double>((residentBlocks * warpsPerBlock))/hardware.maxWarpsPerSM;

    return occupancy;
}

double estimateOccupancyEfficiency(const Graph& graph, const FusionGroup& group, const HardwareConfig& hardware, int blockSize, int numWarps){
    double occupancy = estimateOccupancy(graph, group, hardware, blockSize, numWarps);

    double efficiency = std::min(1.0, occupancy * 2);
    return efficiency;
    //initially assuming that 50% occupancy provides enough active warps to saturate GPU throughput. will refine throguh benchmarking
}

double estimateGridUtilization(const Graph& graph, const FusionGroup& group, const HardwareConfig& hardware, int blockSize){
    const Node& node = graph.getNode(group.inputs[0]);
    std::int64_t elements = computeNumElements(node);

    int launchedBlocks = (elements + blockSize - 1)/blockSize;

    double activeSMs = static_cast<double>(launchedBlocks)/hardware.numSMs;

    return std::min(activeSMs, 1.0);
}