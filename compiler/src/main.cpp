#include "ir.hpp"

int main() {
    Graph graph;

    int a = graph.addInput("a", {1024});
    int b = graph.addInput("b", {1024});
    int c = graph.addInput("c", {1024});

    int t1 = graph.addOperation(OpType::Multiply, {a,b}, "t1");
    int t2 = graph.addOperation(OpType::Add, {t1,c}, "t2");
    graph.addOperation(OpType::ReLU, {t2}, "y");

    graph.print();

    return 0;
}