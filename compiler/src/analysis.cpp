#include "analysis.hpp"

std::vector<int> computeUseCounts(const Graph& graph) {
    int numNodes = graph.getNodes().size();

    std::vector<int> useCounts(numNodes, 0);

    for(const Node& node : graph.getNodes()){
        for(int input : node.inputs){
            useCounts[input]++;
        }
    }
    return useCounts;
}

std::vector<std::vector<int>> computeConsumers(const Graph& graph){
    int numNodes = graph.getNodes().size();

    std::vector<std::vector<int>> consumers(numNodes);
    for(const Node& node : graph.getNodes()){
        for(int input : node.inputs){
            consumers[input].push_back(node.id);
        }
    }
    return consumers;

}

std::vector<int> detectOutputs(const Graph& graph){
    std::vector<int> outputs;
    std::vector<int> useCounts = computeUseCounts(graph);

    for(const Node& node : graph.getNodes()){
        if(node.op != OpType::Input && useCounts[node.id] == 0){
            outputs.push_back(node.id);
        }
    }

    return outputs;
}

std::vector<int> topologicalOrder(const Graph& graph){
    std::vector<int> ordering;
    for(const Node& node : graph.getNodes()){
        ordering.push_back(node.id);
    }

    return ordering;
}

std::int64_t computeNumElements(const Node& node){
    std::int64_t elements = 1;    
    for(std::int64_t s : node.shape){
        elements*=s;
    }
    return elements;
}

std::int64_t computeTensorBytes(const Node& node){
    std::int64_t elements = computeNumElements(node);

    std::int64_t bytes = elements * 4;
    return bytes;
}