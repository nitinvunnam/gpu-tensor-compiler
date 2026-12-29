#pragma once

#include <vector>
#include "ir.hpp"
#include "hardware.hpp"

struct FusionGroup{
    int id;
    std::vector<int> operations;
    std::vector<int> inputs;
    std::vector<int> outputs;
};

bool isElementwise(OpType op); //function determines if an operation performs independent computations on individual tensor elements

bool canFuse(const Graph& graph, int producerId, int consumerId, const std::vector<int>& useCounts); //determine if producer can be fused into consumer

std::vector<FusionGroup> greedyFusion(const Graph& graph);

std::vector<FusionGroup> unfusedPlan(const Graph& graph);