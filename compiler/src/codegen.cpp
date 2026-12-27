#include "codegen.hpp"
#include <sstream>
#include <iostream>


std::string generateKernel(const Graph& graph, const FusionGroup& group){
    std::ostringstream code;
    code << "@triton.jit\n";
    code << "def kernelGroup_" << group.id << "(";
    for(int input : group.inputs){
        code << "ptr_" << input << ", ";
    }
    for(int output : group.outputs){
        code << "ptr_" << output << ", ";
    }
    code << "N, BLOCK_SIZE: tl.constexpr):\n";
    code << "    pid = tl.program_id(0)\n";
    code << "    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)\n";
    code << "    mask = offsets < N\n";

    for(int input : group.inputs){
        code << "    v" << input << " = tl.load(ptr_" << input << " + offsets, mask=mask, other=0)\n";
    }

    for(int operation : group.operations){
        const Node& node = graph.getNode(operation);
        code << "    v" << operation << " = ";
        if(node.op == OpType::Add){
            code << "v" << node.inputs[0] << " + " << "v" << node.inputs[1];
        }
        if(node.op == OpType::Multiply){
            code << "v" << node.inputs[0] << " * " << "v" << node.inputs[1];
        }
        if(node.op == OpType::ReLU){
            code << "tl.maximum(v" << node.inputs[0] << ", 0.0) ";
        }
        code << "\n";
    }

    for(int output : group.outputs){
        code << "    tl.store(ptr_" << output << " + offsets, v" << output << ", mask=mask)\n";
    }

    std::string result = code.str();

    return result;
}

std::string generateModule(const Graph& graph, const std::vector<FusionGroup>& groups){
    std::ostringstream code;
    code << "import triton\n";
    code << "import triton.language as tl\n";
    code << "\n";

    for(const FusionGroup& group : groups){
        code << generateKernel(graph, group);
        code << "\n";
    }
    std::string result = code.str();
    return result;

}