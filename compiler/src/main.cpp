
#include "ir.hpp"
#include "analysis.hpp"
#include "fusion.hpp"
#include "codegen.hpp"
#include "hardware.hpp"
#include "cost_model.hpp"

#include <iostream>
#include <fstream>
#include <stdexcept>

// ==================== Graph Creation ====================

Graph createLinearGraph(){
    Graph g;

    int a = g.addInput("a", {1024});
    int b = g.addInput("b", {1024});
    int c = g.addInput("c", {1024});

    int t1 = g.addOperation(OpType::Multiply, {a, b}, "t1");
    int t2 = g.addOperation(OpType::Add, {t1, c}, "t2");
    g.addOperation(OpType::ReLU, {t2}, "y");

    return g;
}

Graph createBranchingGraph(){
    Graph g;

    int a = g.addInput("a", {1024});
    int b = g.addInput("b", {1024});
    int c = g.addInput("c", {1024});

    int t1 = g.addOperation(OpType::Multiply, {a, b}, "t1");
    int t2 = g.addOperation(OpType::Add, {t1, c}, "t2");
    g.addOperation(OpType::ReLU, {t2}, "y");
    g.addOperation(OpType::ReLU, {t1}, "z");

    return g;
}

Graph createIndependentGraph(){
    Graph g;

    int a = g.addInput("a", {1024});
    int b = g.addInput("b", {1024});

    g.addOperation(OpType::Multiply, {a, b}, "t1");
    g.addOperation(OpType::Add, {a, b}, "t2");

    return g;
}

Graph createMultipleProducerGraph(){
    Graph g;

    int a = g.addInput("a", {1024});
    int b = g.addInput("b", {1024});
    int c = g.addInput("c", {1024});
    int d = g.addInput("d", {1024});

    int t1 = g.addOperation(OpType::Multiply, {a, b}, "t1");
    int t2 = g.addOperation(OpType::Multiply, {c, d}, "t2");
    int t3 = g.addOperation(OpType::Add, {t1, t2}, "t3");
    g.addOperation(OpType::ReLU, {t3}, "y");

    return g;
}

Graph createInputOnlyGraph(){
    Graph g;

    g.addInput("a", {1024});
    g.addInput("b", {1024});

    return g;
}

Graph createRepeatedOperandGraph(){
    Graph g;

    int a = g.addInput("a", {1024});
    int b = g.addInput("b", {1024});

    int t1 = g.addOperation(OpType::Multiply, {a, b}, "t1");
    g.addOperation(OpType::Add, {t1, t1}, "y");

    return g;
}

// ==================== Printing Helpers ====================

void printVector(const std::vector<int>& values){
    std::cout << "[ ";

    for(int value : values){
        std::cout << value << " ";
    }

    std::cout << "]\n";
}

void printGroups(const std::vector<FusionGroup>& groups){
    for(const FusionGroup& group : groups){
        std::cout << "Group " << group.id << ":\n";

        std::cout << "    Operations: ";
        printVector(group.operations);

        std::cout << "    Inputs: ";
        printVector(group.inputs);

        std::cout << "    Outputs: ";
        printVector(group.outputs);
    }

    std::cout << "Total groups: " << groups.size() << "\n";
}

void printCostModel(const Graph& graph, const std::vector<FusionGroup>& groups, const HardwareConfig& hardware){
    std::cout << "\nHardware: " << hardware.name << "\n";

    for(const FusionGroup& group : groups){
        std::cout << "\nGroup " << group.id << ":\n";

        std::cout << "    Memory traffic: "
                  << estimateMemoryTraffic(graph, group)
                  << " bytes\n";

        std::cout << "    Operations: "
                  << estimateOperations(graph, group)
                  << "\n";

        std::cout << "    Arithmetic intensity: "
                  << estimateArithmeticIntensity(graph, group)
                  << " operations/byte\n";

        std::cout << "    Memory time: "
                  << estimateMemoryTime(graph, group, hardware) * 1000
                  << " ms\n";

        std::cout << "    Compute time: "
                  << estimateComputeTime(graph, group, hardware) * 1000
                  << " ms\n";

        std::cout << "    Kernel time: "
                  << estimateKernelTime(graph, group, hardware, 2048, 1) * 1000
                  << " ms\n";

        std::cout << "    Peak live values: " << estimatePeakLiveValues(graph, group) << "\n";

        std::cout << "    Registers per thread: " << estimateRegistersPerThread(graph, group, hardware, 2048, 1) << "\n";

        std::cout << "    Occupancy: " << estimateOccupancy(graph, group, hardware, 2048, 1) * 100 << "%\n";

        std::cout << "    Occupancy Efficiency: " << estimateOccupancyEfficiency(graph, group, hardware, 2048, 1) * 100 << "%\n";

    }

    std::cout << "\nTotal graph time: "
              << estimateGraphTime(graph, groups, hardware, 2048, 1) * 1000
              << " ms\n";

              
}

// ==================== IR Tests ====================

void testIR(){
    std::cout << "\n========== IR Tests ==========\n";

    Graph g = createBranchingGraph();
    g.print();
}

// ==================== Analysis Tests ====================

void testAnalysis(){
    std::cout << "\n========== Analysis Tests ==========\n";

    Graph g = createBranchingGraph();

    std::cout << "Use Counts: ";
    printVector(computeUseCounts(g));

    std::vector<std::vector<int>> consumers = computeConsumers(g);

    for(int i = 0; i < static_cast<int>(consumers.size()); i++){
        std::cout << "Node " << i << " Consumers: ";
        printVector(consumers[i]);
    }

    std::cout << "Outputs: ";
    printVector(detectOutputs(g));

    std::cout << "Topological Ordering: ";
    printVector(topologicalOrder(g));
}

void testTensorSizes(){
    std::cout << "\n========== Tensor Size Tests ==========\n";

    Graph g;

    g.addInput("vector", {1024});
    g.addInput("matrix", {32, 64});
    g.addInput("tensor", {2, 3, 4});
    g.addInput("large_matrix", {32768, 32768});

    for(const Node& node : g.getNodes()){
        std::cout << node.name
                  << " Elements: " << computeNumElements(node)
                  << " Bytes: " << computeTensorBytes(node)
                  << "\n";
    }
}

// ==================== Fusion Tests ====================

void testFusionEligibility(){
    std::cout << "\n========== Fusion Eligibility Tests ==========\n";

    Graph g = createBranchingGraph();
    std::vector<int> counts = computeUseCounts(g);

    std::cout << std::boolalpha;

    std::cout << "3 -> 4: " << canFuse(g, 3, 4, counts) << "\n";
    std::cout << "4 -> 5: " << canFuse(g, 4, 5, counts) << "\n";
    std::cout << "3 -> 6: " << canFuse(g, 3, 6, counts) << "\n";
    std::cout << "0 -> 3: " << canFuse(g, 0, 3, counts) << "\n";
    std::cout << "4 -> 6: " << canFuse(g, 4, 6, counts) << "\n";
    std::cout << "5 -> 4: " << canFuse(g, 5, 4, counts) << "\n";
}

void runFusionTest(const std::string& name, const Graph& graph){
    std::cout << "\n" << name << "\n";

    std::vector<FusionGroup> groups = greedyFusion(graph);
    printGroups(groups);
}

void testFusion(){
    std::cout << "\n========== Fusion Tests ==========\n";

    runFusionTest("Test 1: Linear Chain", createLinearGraph());
    runFusionTest("Test 2: Branching Graph", createBranchingGraph());
    runFusionTest("Test 3: Independent Operations", createIndependentGraph());
    runFusionTest("Test 4: Multiple Producers", createMultipleProducerGraph());
    runFusionTest("Test 5: Input Only", createInputOnlyGraph());
    runFusionTest("Test 6: Empty Graph", Graph{});
    runFusionTest("Test 7: Repeated Operand", createRepeatedOperandGraph());
}

// ==================== Code Generation Tests ====================

void writeGeneratedModule(const Graph& graph, const std::string& filename){
    std::vector<FusionGroup> groups = greedyFusion(graph);
    std::string result = generateModule(graph, groups);

    std::ofstream file(filename);

    if(!file.is_open()){
        throw std::runtime_error("Failed to open file: " + filename);
    }

    file << result;
    file.close();

    std::cout << "\nGenerated " << filename << "\n";
    std::cout << result << "\n";
}

void testCodegen(){
    std::cout << "\n========== Code Generation Tests ==========\n";

    writeGeneratedModule(createLinearGraph(), "generated_kernels.py");
    writeGeneratedModule(createBranchingGraph(), "generated_kernels2.py");
}

// ==================== Cost Model Tests ====================

void runCostModelTest(const std::string& name, const Graph& graph){
    std::cout << "\n========== " << name << " ==========\n";

    std::vector<FusionGroup> fused = greedyFusion(graph);
    std::vector<FusionGroup> unfused = unfusedPlan(graph);

    printGroups(fused);
    printGroups(unfused);

    std::cout << "Fused RTX 3060 Cost Model:\n";
    printCostModel(graph, fused, getRTX3060());
    std::cout << "Unfused RTX 3060 Cost Model:\n";
    printCostModel(graph, unfused, getRTX3060());

    std::cout << "Fused A100 Cost Model:\n";
    printCostModel(graph, fused, getA100());
    std::cout << "Unfused A100 Cost Model:\n";
    printCostModel(graph, unfused, getA100());
}

void testCostModel(){
    runCostModelTest("Linear Chain Cost Model", createLinearGraph());
    runCostModelTest("Branching Graph Cost Model", createBranchingGraph());
}

// ==================== Main ====================

int main(){
    testIR();
    testAnalysis();
    testTensorSizes();
    testFusionEligibility();
    testFusion();
    testCodegen();
    testCostModel();

    return 0;
}
