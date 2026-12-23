#pragma once

#include "ir.hpp"
#include <vector>

std::vector<int> computeUseCounts(const Graph& graph);

std::vector<std::vector<int>> computeConsumers(const Graph& graph);

std::vector<int> detectOutputs(const Graph& graph);

std::vector<int> topologicalOrder(const Graph& graph);

std::int64_t computeNumElements(const Node& node);
std::int64_t computeTensorBytes(const Node& node);


//kahns algorithm - calculate in degree of every node, put all nodes with in degree of 0 in queue, pop node from queue and add to topological ordering, decrement in degree of
//that node's consumers, if consumer in degree becomes 0 add to queue, repeat until queue empty. if queue empty before every node processsed the graph has a cycle
//kahns not needed though b/c my addOperation algorithm already sorts in topologial ordering