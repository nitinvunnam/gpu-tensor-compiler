#include "ir.hpp"
#include <stdexcept>
#include <iostream>

int Graph::addInput(const std::string& name, const std::vector<std::int64_t>& shape) {
    Node node{};

    node.id = nodes.size();
    node.op = OpType::Input;
    node.shape = shape;
    node.name = name;

    nodes.push_back(node);
    return node.id;
}

int Graph::addOperation(OpType op, const std::vector<int>& inputs, const std::string& name){
    switch(op){
        case OpType::Input:
            throw std::invalid_argument("Input cannot be performed by this function");
        case OpType::Add:
            if (inputs.size() != 2){
                throw std::invalid_argument("Add requires two inputs");
            }
            break;
        case OpType::Multiply:
            if (inputs.size() != 2){
                throw std::invalid_argument("Multiply requires two inputs");
            }
            break;

        case OpType::ReLU:
            if (inputs.size() != 1){
                throw std::invalid_argument("ReLU requires one input");
            }
            break;
        default:
            throw std::invalid_argument("Must pass valid op");
    }

    for(int i = 0; i < inputs.size(); i++){
        if (inputs[i] < 0 || inputs[i] >= nodes.size()){
            throw std::invalid_argument("Invalid input node ID");

        }
    }

    if(op == OpType::Multiply || op == OpType::Add){
        if(nodes[inputs[0]].shape != nodes[inputs[1]].shape){
            throw std::invalid_argument("Shapes do not match");
        }
    }

    Node node{};

    node.id = nodes.size();
    node.op = op;
    node.inputs = inputs;
    node.shape = nodes[node.inputs[0]].shape; //node.inputs[0] gets first inputs ID and nodes[ID] gets node object and and .shape gets shape
    node.name = name;

    nodes.push_back(node);
    return node.id;
}


const Node& Graph::getNode(int id) const {
    return nodes.at(id); //.at handles out of bounds checking if accessing an ID not in vector nodes and will return an out of range error
}

const std::vector<Node>& Graph::getNodes() const{
    return nodes;
}

void Graph::print() const {
    for (const Node& node : nodes) {
        std::cout << "ID: " << node.id << " ";
        std::cout << "Name: " << node.name << " ";
        std::cout << "Operation: ";

        switch (node.op) {
            case OpType::Input:
                std::cout << "Input";
                break;
            case OpType::Add:
                std::cout << "Add";
                break;
            case OpType::Multiply:
                std::cout << "Multiply";
                break;
            case OpType::ReLU:
                std::cout << "ReLU";
                break;
            default:
                std::cout << "Unknown";
        }

        std::cout << " Inputs: [";
        for (int id : node.inputs) {
            std::cout << id << " ";
        }
        std::cout << "]";

        std::cout << " Shape: [";
        for (std::int64_t s : node.shape) {
            std::cout << s << " ";
        }
        std::cout << "]\n";
    }
}