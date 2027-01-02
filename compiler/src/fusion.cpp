#include "fusion.hpp"
#include "analysis.hpp"
#include <algorithm>
#include <unordered_set>
#include "cost_model.hpp"
#include "scheduler.hpp"


bool isElementwise(OpType op){
    return (op == OpType::Multiply || op == OpType::Add || op == OpType::ReLU);
}

/* rules for can fuse:
both nodes are supported elementwise operations
both nodes have matching tensor shapes
producer has exactly one use
producer is input to consumer
*/ 
bool canFuse(const Graph& graph, int producerId, int consumerId, const std::vector<int>& useCounts){
    const Node& pNode = graph.getNode(producerId);
    const Node& cNode = graph.getNode(consumerId);

    if(!isElementwise(pNode.op) || !isElementwise(cNode.op)){
        return false;
    }

    if(pNode.shape != cNode.shape){
        return false;
    }

    if(useCounts[producerId] != 1){
        return false;
    }

    for(int i : cNode.inputs){
        if(i == producerId){
            return true;
        }
    }
    return false;
}

void fusionHelper(const Graph& graph, int initialID, FusionGroup& group, std::vector<int>& fg, const std::vector<int>& useCounts){
    const Node& node = graph.getNode(initialID);

    for(int input : node.inputs){
        if(canFuse(graph, input, initialID, useCounts)){
            fg[input] = group.id;
            fusionHelper(graph, input, group, fg, useCounts);
            group.operations.push_back(input);
        }
    }
    return;
}

std::vector<FusionGroup> greedyFusion(const Graph& graph){
    std::vector<int> ordering = topologicalOrder(graph);
    std::vector<FusionGroup> groups;

    int n = ordering.size();

    std::vector<int> fg(n,-1); //to see if node already in fusion group create vector of nodes and what groups they are in

    std::vector<int> useCounts = computeUseCounts(graph);

    for(int i = n-1; i >=0; i--){
        int nodeID = ordering[i];
        const Node& node = graph.getNode(nodeID);

        if(node.op == OpType::Input){
            continue;
        }

        if(fg[nodeID] != -1){
            continue;
        }

        FusionGroup group{};
        group.id = groups.size();
        fg[nodeID] = group.id;
        fusionHelper(graph, nodeID, group, fg, useCounts);
        group.operations.push_back(nodeID);          
        groups.push_back(group);
    }
    std::reverse(groups.begin(), groups.end());
    int count = 0;
    for(FusionGroup& group : groups){
        group.id = count;
        for(int opNode : group.operations){
            fg[opNode] = group.id;
        }
        count++;
    }
    for(FusionGroup& group : groups){ //external input detection (external input is either actual input node or input from another fusion group)
        std::unordered_set<int> seen;
        for(int operation : group.operations){
            const Node& node = graph.getNode(operation);
            for(int input : node.inputs){
                if(fg[input] != group.id && !seen.count(input)){
                    group.inputs.push_back(input);
                    seen.insert(input);
                }
            }
        }
    }
    std::vector<std::vector<int>> consumers = computeConsumers(graph);
    for(FusionGroup& group : groups){ //external output detection (external output is one with zero consumers or consumers in diff fusion group)
        for(int operation : group.operations){
            if(consumers[operation].empty()){
                group.outputs.push_back(operation);
                continue;
            }
            for(int consumer : consumers[operation]){
                if(fg[consumer] != group.id){
                    group.outputs.push_back(operation);
                    break;
                }
            }
            
        }
    }
    return groups;
}

std::vector<FusionGroup> unfusedPlan(const Graph& graph){
    std::vector<FusionGroup> groups;
    std::vector<int> ordering = topologicalOrder(graph);
    for(int nodeID : ordering){
        const Node& node = graph.getNode(nodeID);
        if(isElementwise(node.op)){
            FusionGroup group{};
            group.id = groups.size();
            group.operations.push_back(nodeID);
            std::unordered_set<int> seen;
            for(int input : node.inputs){
                if(!seen.count(input)){
                    group.inputs.push_back(input);
                    seen.insert(input);
                }
            }
            group.outputs.push_back(nodeID);
            groups.push_back(group);
        }
    }
    return groups;
}

FusionGroup mergeGroups(const Graph& graph, const FusionGroup& producer, const FusionGroup& consumer){
    FusionGroup merged{};
    merged.id = consumer.id;
    for(int operation : producer.operations){
        merged.operations.push_back(operation);
    }
    for(int operation : consumer.operations){
        merged.operations.push_back(operation);
    }
    std::sort(merged.operations.begin(), merged.operations.end());
    std::unordered_set<int> internalOps(merged.operations.begin(), merged.operations.end());    
    std::unordered_set<int> seen;
    for(int input : producer.inputs){
        if(!seen.count(input) && !internalOps.count(input)){
            merged.inputs.push_back(input);
            seen.insert(input);
        }
    }
    for(int input : consumer.inputs){
        if(!seen.count(input) && !internalOps.count(input)){
            merged.inputs.push_back(input);
            seen.insert(input);
        }
    }
    
    std::vector<std::vector<int>> consumers = computeConsumers(graph);
    for(int operation : merged.operations){
        if(consumers[operation].empty()){
            merged.outputs.push_back(operation);
            continue;
        }
        for(int consumer : consumers[operation]){
            if(!internalOps.count(consumer)){
                merged.outputs.push_back(operation);
                break;
            }
        }         
    }   

    return merged;

}

bool isFusionProfitable(const Graph& graph, const FusionGroup& producer, const FusionGroup& consumer, const FusionGroup& merged, const HardwareConfig& hardware){
    ScheduleConfig producerConfig = selectBestSchedule(graph, producer, hardware);
    ScheduleConfig consumerConfig = selectBestSchedule(graph, consumer, hardware);
    ScheduleConfig mergedConfig = selectBestSchedule(graph, merged, hardware);

    return (mergedConfig.estimatedTime < producerConfig.estimatedTime + consumerConfig.estimatedTime);
  
}

std::vector<FusionGroup> costAwareFusion(const Graph& graph, const HardwareConfig& hardware){
    std::vector<FusionGroup> groups = unfusedPlan(graph);
    std::vector<int> useCounts = computeUseCounts(graph);

    int n = groups.size();

    for(int i = n-1; i >=0; i--){
        for(int j = i-1; j>=0; j--){            
        bool dependency = false;
            for(int producerID : groups[j].outputs){
                for(int consumerID : groups[i].operations){
                    if(canFuse(graph, producerID, consumerID, useCounts)){
                        dependency = true;
                        break;
                    }
                }
                if(dependency){
                    break;
                }
            }
            if(!dependency){
                continue;
            }
            FusionGroup merged = mergeGroups(graph, groups[j], groups[i]);
            if(isFusionProfitable(graph, groups[j], groups[i], merged, hardware)){
                groups[i] = merged;
                groups.erase(groups.begin() + j);
                i--;
                j=i;
            }
        }
    }
    for(int k = 0; k < groups.size(); k++){
        groups[k].id = k;
    }

    return groups;
}