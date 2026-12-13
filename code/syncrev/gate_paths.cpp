#include <cmath>
#include <limits>
#include <queue>
#include <vector>
#include <utility>
#include <functional>
#include <algorithm>
#include <tuple>
// Reverse shortest-path tree on the legal, no-corner-cutting grid.
// The returned distances are also an exact A* heuristic for every source.
extern "C" int gate_astar(int n, const int* offsets, const int* targets,
                          const double* weights, const int* gates, int mask, int start,
                          int goal, const double* h, int* result) {
    using Item = std::tuple<double,double,int>;
    std::priority_queue<Item,std::vector<Item>,std::greater<Item>> open;
    std::vector<double> best(n,INFINITY);
    std::vector<int> prev(n,-1);
    best[start]=0;
    open.emplace(h[start],0,start);
    while (!open.empty()) {
        auto [f,neg_cost,u]=open.top(); open.pop();
        double du=-neg_cost;
        if (du > best[u]+1e-10) continue;
        if (u==goal) {
            int length=0;
            for (int v=u; v>=0; v=prev[v]) result[length++]=v;
            std::reverse(result,result+length);
            return length;
        }
        for (int k=offsets[u]; k<offsets[u+1]; ++k) {
            if (gates[k] & mask) continue;
            int v=targets[k]; double d=du+weights[k];
            if (d < best[v]-1e-10) {
                prev[v]=u; best[v]=d;
                open.emplace(d+h[v],-d,v);
            }
        }
    }
    return 0;
}
extern "C" void gate_tree(int n, const int* offsets, const int* targets,
                           const double* weights, const int* gates, int mask,
                           int goal, double* dist, int* next) {
    using Item = std::pair<double,int>;
    std::priority_queue<Item,std::vector<Item>,std::greater<Item>> queue;
    for (int u=0; u<n; ++u) { dist[u]=INFINITY; next[u]=-1; }
    dist[goal]=0; next[goal]=goal; queue.emplace(0,goal);
    while (!queue.empty()) {
        auto [du,u]=queue.top(); queue.pop();
        if (du > dist[u]+1e-10) continue;
        for (int k=offsets[u]; k<offsets[u+1]; ++k) {
            if (gates[k] & mask) continue;
            int v=targets[k]; double d=du+weights[k];
            if (d < dist[v]-1e-10) {
                dist[v]=d; next[v]=u; queue.emplace(d,v);
            }
        }
    }
}
