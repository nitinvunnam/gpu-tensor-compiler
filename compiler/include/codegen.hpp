#pragma once

#include "fusion.hpp"
#include <string>

std::string generateKernel(const Graph& graph, const FusionGroup& group);

std::string generateModule(const Graph& graph, const std::vector<FusionGroup>& groups);

std::string generateExecutionFunction(const Graph& graph, const std::vector<FusionGroup>& groups);