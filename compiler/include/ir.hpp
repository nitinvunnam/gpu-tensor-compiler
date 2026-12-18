#pragma once

#include <vector>
#include <string>
#include <cstdint>

enum class OpType {
    Input,
    Add,
    Multiply,
    ReLU
};

struct Node {
    int id;
    OpType op;
    std::vector<int> inputs;
    std::vector<std::int64_t> shape;
    std::string name;
};