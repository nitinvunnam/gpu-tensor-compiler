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

class Graph{
    private:
        std::vector<Node> nodes;

    public:
        int addInput(const std::string &name, const std::vector<std::int64_t> &shape);
        int addOperation(OpType op, const std::vector<int> &inputs, const std::string &name);
        const Node& getNode(int id) const;
        const std::vector<Node>& getNodes() const;
        void print() const;

};  