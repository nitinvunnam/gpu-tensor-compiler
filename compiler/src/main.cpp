#include "ir.hpp"
#include "analysis.hpp"
#include <iostream>
#include "fusion.hpp"
#include "codegen.hpp"
#include <fstream>

void printGroups(const std::vector<FusionGroup>& groups){
    for (const FusionGroup& group : groups) {
        std::cout << "Group " << group.id << ": [ ";
        for (int op : group.operations) {
            std::cout << op << " ";
        }
        std::cout << "]\n";
    }

    std::cout << "Total groups: " << groups.size() << "\n";
}

void printInputs(const std::vector<FusionGroup>& groups){
    for (const FusionGroup& group : groups) {
        std::cout << "Group Inputs " << group.id << ": [ ";
        for (int op : group.inputs) {
            std::cout << op << " ";
        }
        std::cout << "]\n";
    }
}

void printOutputs(const std::vector<FusionGroup>& groups){
    for (const FusionGroup& group : groups) {
        std::cout << "Group Outputs " << group.id << ": [ ";
        for (int op : group.outputs) {
            std::cout << op << " ";
        }
        std::cout << "]\n";
    }
}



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

    std::cout << "\nFusion Eligibility Tests:\n";
    std::cout << std::boolalpha; //boolalpha tells std::cout to print boolean values as true or false instead of 1 or 0

    std::cout << "3 -> 4: " << canFuse(graph, 3, 4, counts) << "\n";
    std::cout << "4 -> 5: " << canFuse(graph, 4, 5, counts) << "\n";
    std::cout << "3 -> 6: " << canFuse(graph, 3, 6, counts) << "\n";
    std::cout << "0 -> 3: " << canFuse(graph, 0, 3, counts) << "\n";
    std::cout << "4 -> 6: " << canFuse(graph, 4, 6, counts) << "\n";
    std::cout << "5 -> 4: " << canFuse(graph, 5, 4, counts) << "\n";

    std::vector<FusionGroup> groups = greedyFusion(graph);
    printGroups(groups);

    // Test 1: Linear chain
    std::cout << "\nTest 1: Linear Chain\n";
    {
        Graph g;
        int a = g.addInput("a", {1024});
        int b = g.addInput("b", {1024});
        int c = g.addInput("c", {1024});

        int t1 = g.addOperation(OpType::Multiply, {a, b}, "t1");
        int t2 = g.addOperation(OpType::Add, {t1, c}, "t2");
        g.addOperation(OpType::ReLU, {t2}, "y");

        std::vector<FusionGroup> groups = greedyFusion(g);

        printGroups(groups);
        printInputs(groups);
        printOutputs(groups);
        std::string result = generateModule(g, groups);
        std::ofstream file("generated_kernels.py");
        if(!file.is_open()){
            std::cerr << "Failed to open file\n";
            return 1;
        }
        file << result;
        file.close();
        std::cout << result;
    }

    // Test 2: Branching graph
    std::cout << "\nTest 2: Branching Graph\n";
    {
        Graph g;
        int a = g.addInput("a", {1024});
        int b = g.addInput("b", {1024});
        int c = g.addInput("c", {1024});

        int t1 = g.addOperation(OpType::Multiply, {a, b}, "t1");
        int t2 = g.addOperation(OpType::Add, {t1, c}, "t2");
        g.addOperation(OpType::ReLU, {t2}, "y");
        g.addOperation(OpType::ReLU, {t1}, "z");

        std::vector<FusionGroup> groups = greedyFusion(g);

        printGroups(groups);
        printInputs(groups);
        printOutputs(groups);
        std::string result = generateModule(g, groups);
        std::ofstream file("generated_kernels2.py");
        if(!file.is_open()){
            std::cerr << "Failed to open file\n";
            return 1;
        }
        file << result;
        file.close();
        std::cout << result;
    }

    // Test 3: Independent operations
    std::cout << "\nTest 3: Independent Operations\n";
    {
        Graph g;
        int a = g.addInput("a", {1024});
        int b = g.addInput("b", {1024});

        g.addOperation(OpType::Multiply, {a, b}, "t1");
        g.addOperation(OpType::Add, {a, b}, "t2");
        std::vector<FusionGroup> groups = greedyFusion(g);

        printGroups(groups);
        printInputs(groups);
        printOutputs(groups);
    }

    // Test 4: Multiple producers feeding one consumer
    std::cout << "\nTest 4: Multiple Producers\n";
    {
        Graph g;
        int a = g.addInput("a", {1024});
        int b = g.addInput("b", {1024});
        int c = g.addInput("c", {1024});
        int d = g.addInput("d", {1024});

        int t1 = g.addOperation(OpType::Multiply, {a, b}, "t1");
        int t2 = g.addOperation(OpType::Multiply, {c, d}, "t2");
        int t3 = g.addOperation(OpType::Add, {t1, t2}, "t3");
        g.addOperation(OpType::ReLU, {t3}, "y");

        std::vector<FusionGroup> groups = greedyFusion(g);

        printGroups(groups);
        printInputs(groups);
        printOutputs(groups);
    }

    // Test 5: Input-only graph
    std::cout << "\nTest 5: Input Only\n";
    {
        Graph g;
        g.addInput("a", {1024});
        g.addInput("b", {1024});

        std::vector<FusionGroup> groups = greedyFusion(g);

        printGroups(groups);
        printInputs(groups);
        printOutputs(groups);
    }

    // Test 6: Empty graph
    std::cout << "\nTest 6: Empty Graph\n";
    {
        Graph g;
        std::vector<FusionGroup> groups = greedyFusion(g);

        printGroups(groups);
        printInputs(groups);
        printOutputs(groups);
    }

    // Test 7: Repeated operand
    std::cout << "\nTest 7: Repeated Operand\n";
    {
        Graph g;
        int a = g.addInput("a", {1024});
        int b = g.addInput("b", {1024});

        int t1 = g.addOperation(OpType::Multiply, {a, b}, "t1");
        g.addOperation(OpType::Add, {t1, t1}, "y");

        std::vector<FusionGroup> groups = greedyFusion(g);

        printGroups(groups);
        printInputs(groups);
        printOutputs(groups);
    }
    

    return 0;
}  