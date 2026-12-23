#include "ir.hpp"
#include "analysis.hpp"
#include <iostream>

int main() {
    Graph graph;

    int a = graph.addInput("a", {1024});
    int b = graph.addInput("b", {1024});
    int c = graph.addInput("c", {1024});

    int t1 = graph.addOperation(OpType::Multiply, {a,b}, "t1");
    int t2 = graph.addOperation(OpType::Add, {t1,c}, "t2");
    graph.addOperation(OpType::ReLU, {t2}, "y");
    graph.addOperation(OpType::ReLU, {t1}, "z");

    graph.print();

    std::vector<int> counts = computeUseCounts(graph);

    std::cout << "Use Counts: ";

    for(int i : counts){
        std::cout << i << " ";
    }
    std::cout << "\n";

    std::vector<std::vector<int>> consumers = computeConsumers(graph);
    int count = 0;
    for(std::vector<int>& i : consumers){
        std::cout << "Node: " << count << " ";
        std::cout << "Consumers: ";
        for(int j : i){
            std::cout << j << " ";
        }
        std::cout << "\n";
        count++;
    }

    std::vector<int> outputs = detectOutputs(graph);

    std::cout << "Outputs: ";
    for(int i : outputs){
        std::cout << i << " ";
    }

    std::cout << "\n";


    std::vector<int> ordering = topologicalOrder(graph);
    std::cout << "Ordering ";
    for(int i : ordering){
        std::cout << i << " ";
    }
    std::cout << "\n";


    Graph testGraph;

    testGraph.addInput("vector", {1024});
    testGraph.addInput("matrix", {32, 64});
    testGraph.addInput("tensor", {2, 3, 4});
    testGraph.addInput("large_matrix", {32768, 32768});

    for (const Node& node : testGraph.getNodes()) {
        std::cout << node.name
                << " Elements: " << computeNumElements(node)
                << " Bytes: " << computeTensorBytes(node)
                << "\n";
    }

    return 0;
}