#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>
#include <usearch/index_dense.hpp>

namespace us = unum::usearch;

int main() {
    float points[] = {0, 1, 2, -3};
    auto distance = [&](std::size_t a, std::size_t b) {
        return std::abs(points[a] - points[b]);
    };

    auto pruned = us::nsg_prune_neighbors(0, {1, 2, 3}, 2, distance);
    assert((pruned == std::vector<std::size_t>{1, 3}));

    auto knn = us::nsg_build_knn_approx({{0}, {1}, {2}, {-3}}, 1);
    assert(knn.size() == 4);
    assert((knn[0] == std::vector<std::size_t>{1}));
    assert((knn[3] == std::vector<std::size_t>{0}));

    std::vector<std::vector<std::size_t>> chain = {{1}, {2}, {}};
    auto found = us::nsg_search_graph(chain, 0, 1, [&](std::size_t id) { return distance(id, 2); });
    assert((found == std::vector<std::size_t>{2}));

    std::vector<std::vector<float>> line = {{0}, {2}, {4}};
    assert((us::nsg_compute_centroid(line) == std::vector<float>{2}));
    assert(us::nsg_choose_entry(line, chain, 1, us::nsg_l2_squared) == 1);

    std::vector<std::vector<std::size_t>> disconnected = {{1}, {}, {}};
    us::nsg_connect_graph(disconnected, 0, distance);
    found = us::nsg_search_graph(disconnected, 0, 3, [&](std::size_t id) { return distance(id, 2); });
    assert(found.size() == 3);

    auto index = us::nsg_build({{0}, {1}, {10}, {11}}, 1, 4, 1);
    auto nearest = us::nsg_search(index, {11}, 1, 4);
    assert((nearest == std::vector<std::size_t>{3}));

    auto metric = us::metric_punned_t::builtin(1, us::metric_kind_t::l2sq_k, us::scalar_kind_t::f32_k);
    us::index_dense_t dense = us::index_dense_t::make(metric);
    dense.reserve(2);

    float a = 0;
    float b = 4;
    auto added_a = dense.add(10, &a);
    auto added_b = dense.add(20, &b);
    assert(added_a);
    assert(added_b);

    auto snapshot = dense.build_nsg(1, 2, 1);
    auto matches = dense.search_nsg(snapshot, {4}, 1, 2);
    assert(matches.size() == 1);
    assert(matches[0].key == 20);
    assert(matches[0].distance == 0);

    std::cout << "Pruebas NSG OK\n";
    return 0;
}
