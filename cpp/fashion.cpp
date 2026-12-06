#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstring>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include <usearch/index_dense.hpp>

namespace us = unum::usearch;

using vectors_t = std::vector<std::vector<float>>;
using ids_t = std::vector<std::size_t>;
using clock_timing = std::chrono::steady_clock;

constexpr std::size_t fashion_size = 6e4;
constexpr std::size_t dimensions = 784;
constexpr std::size_t query_count = 50;
constexpr std::size_t wanted = 50;

vectors_t read_fbin(char const* path, std::size_t count, std::vector<std::uint32_t>* query_rows = nullptr) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        std::cout << "No se pudo abrir " << path << "\n";
        return {};
    }

    std::uint32_t rows = 0;
    std::uint32_t columns = 0;
    if (!file.read(reinterpret_cast<char*>(&rows), sizeof(rows)) ||
        !file.read(reinterpret_cast<char*>(&columns), sizeof(columns)) ||
        columns != dimensions || rows < count) {
        std::cout << "Cabecera invalida en " << path << "\n";
        return {};
    }

    vectors_t vectors;
    vectors.reserve(count);
    if (query_rows) {
        query_rows->clear();
    }

    for (std::uint32_t i = 0; i < rows && vectors.size() < count; ++i) {
        std::vector<float> row(columns);
        if (!file.read(reinterpret_cast<char*>(row.data()),
                       row.size() * sizeof(float))) {
            std::cout << "Archivo incompleto: " << path << "\n";
            return {};
        }

        if (query_rows) {
            if (std::find(vectors.begin(), vectors.end(), row) != vectors.end()) {
                continue;
            }
            query_rows->push_back(i);
        }
        vectors.push_back(std::move(row));
    }

    if (vectors.size() != count) {
        std::cout << "Filas insuficientes en " << path << "\n";
        return {};
    }
    return vectors;
}

std::vector<ids_t> read_fashion_neighbors(std::vector<std::uint32_t> const& query_rows, std::size_t base_count) {
    std::ifstream file("dataset/fashion_neighbors.ibin", std::ios::binary);
    if (!file) {
        std::cout << "No se pudo abrir dataset/fashion_neighbors.ibin" << "\n";
        return {};
    }

    std::uint32_t rows = 0;
    std::uint32_t columns = 0;
    if (!file.read(reinterpret_cast<char*>(&rows), sizeof(rows)) ||
        !file.read(reinterpret_cast<char*>(&columns), sizeof(columns)) ||
        columns < wanted) {
        std::cout << "Cabecera invalida en fashion_neighbors.ibin" << "\n";
        return {};
    }

    std::vector<ids_t> ground_truth;
    ground_truth.reserve(query_rows.size());

    for (std::uint32_t row : query_rows) {
        if (row >= rows) {
            std::cout << "Consulta sin fila de referencia" << "\n";
            return {};
        }

        constexpr std::streamoff header_bytes = 2 * sizeof(std::uint32_t);
        constexpr std::streamoff id_bytes = sizeof(std::int32_t);
        auto offset = header_bytes + static_cast<std::streamoff>(row) * columns * id_bytes;
        file.seekg(offset, std::ios::beg);

        ids_t ids;
        ids.reserve(wanted);
        for (std::size_t i = 0; i < wanted; ++i) {
            std::int32_t id = 0;
            if (!file.read(reinterpret_cast<char*>(&id), sizeof(id)) ||
                id < 0 || static_cast<std::size_t>(id) >= base_count) {
                std::cout << "Vecino invalido en fashion_neighbors.ibin" << "\n";
                return {};
            }
            ids.push_back(static_cast<std::size_t>(id));
        }
        ground_truth.push_back(std::move(ids));
    }

    return ground_truth;
}

ids_t exact_neighbors(vectors_t const& points, std::vector<float> const& query) {
    std::vector<std::pair<float, std::size_t>> ranked;
    ranked.reserve(points.size());

    for (std::size_t id = 0; id < points.size(); ++id) {
        ranked.emplace_back(us::nsg_l2_squared(points[id], query), id);
    }
    std::partial_sort(ranked.begin(), ranked.begin() + wanted, ranked.end());

    ids_t ids;
    ids.reserve(wanted);
    for (std::size_t i = 0; i < wanted; ++i) {
        ids.push_back(ranked[i].second);
    }
    return ids;
}

double elapsed_ms(clock_timing::time_point start) {
    return std::chrono::duration<double, std::milli>(clock_timing::now() - start).count();
}

template <typename search_at>
bool measure(char const* algorithm, std::size_t base_count, double build_ms,
             vectors_t const& queries, std::vector<ids_t> const& ground_truth,
             search_at const& search) {
    double total_query_ms = 0.0;
    std::size_t hits = 0;

    for (std::size_t q = 0; q < queries.size(); ++q) {
        auto start = clock_timing::now();
        ids_t found;
        if (!search(queries[q], found)) {
            return false;
        }
        total_query_ms += elapsed_ms(start);

        for (std::size_t id : ground_truth[q]) {
            if (std::find(found.begin(), found.end(), id) != found.end()) {
                ++hits;
            }
        }
    }

    double recall_percent = 100.0 * hits / (queries.size() * wanted);

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "Algoritmo: " << algorithm << "\n";
    std::cout << "Vectores indexados: " << base_count << "\n";
    std::cout << "Consultas: " << queries.size() << "\n";
    std::cout << "Vecinos solicitados por consulta: " << wanted << "\n";
    std::cout << "Indexado (ms): " << build_ms << "\n";
    std::cout << "Consulta promedio (ms): " << total_query_ms / queries.size() << "\n";
    std::cout << "Recall@50 (%): " << recall_percent << "\n";
    return true;
}

bool read_number(char const* text, std::size_t& value) {
    auto end = text + std::strlen(text);
    auto result = std::from_chars(text, end, value);
    return result.ec == std::errc{} && result.ptr == end;
}

int main(int argc, char** argv) {
    std::string algorithm = argc > 1 ? argv[1] : "nsg";
    if (algorithm != "nsg" && algorithm != "hnsw") {
        std::cout << "Uso: fashion.exe [nsg|hnsw] [vectores] [limites NSG...]\n";
        return 1;
    }

    std::size_t count = 1000;
    if ((argc > 2 && !read_number(argv[2], count)) ||
        count < wanted || count > fashion_size) {
        std::cout << "Usa entre " << wanted << " y " << fashion_size << " vectores.\n";
        return 1;
    }

    std::vector<std::size_t> search_limits;
    if (algorithm == "nsg") {
        for (int arg = 3; arg < argc; ++arg) {
            std::size_t limit = 0;
            if (!read_number(argv[arg], limit) || limit < wanted || limit > count) {
                std::cout << "Limite NSG fuera de rango: " << argv[arg] << "\n";
                return 1;
            }
            search_limits.push_back(limit);
        }
        if (search_limits.empty()) {
            search_limits.push_back((std::min)(count, std::size_t{1600}));
        }
    }

    auto points = read_fbin("dataset/fashion_base.fbin", count);
    if (points.empty()) {
        return 1;
    }

    std::vector<std::uint32_t> query_rows;
    auto queries = read_fbin("dataset/fashion_query.fbin", query_count, &query_rows);
    if (queries.empty()) {
        return 1;
    }

    std::vector<ids_t> ground_truth;
    if (count == fashion_size) {
        ground_truth = read_fashion_neighbors(query_rows, count);
        if (ground_truth.empty()) {
            return 1;
        }
    } else {
        for (auto const& query : queries) {
            ground_truth.push_back(exact_neighbors(points, query));
        }
    }

    std::cout << "Iniciando indexado de " << algorithm << " con " << count << " vectores.\n";
    std::cout.flush();

    auto start = clock_timing::now();
    if (algorithm == "nsg") {
        auto index = us::nsg_build(std::move(points), 32, 120, 32);
        double build_ms = elapsed_ms(start);

        for (std::size_t limit : search_limits) {
            std::cout << "Limite de busqueda NSG: " << limit << "\n";
            measure("NSG", count, build_ms, queries, ground_truth,
                    [&](std::vector<float> const& query, ids_t& ids) {
                        ids = us::nsg_search(index, query, wanted, limit);
                        return true;
                    });
        }
        return 0;
    }

    auto metric = us::metric_punned_t::builtin(dimensions, us::metric_kind_t::l2sq_k, us::scalar_kind_t::f32_k);
    start = clock_timing::now();
    auto created = us::index_dense_t::make(metric);
    if (!created) {
        std::cout << "Error al crear HNSW.\n";
        return 1;
    }

    auto index = std::move(created.index);
    index.change_expansion_search(100);
    if (!index.try_reserve(count)) {
        std::cout << "No se pudo reservar espacio para HNSW.\n";
        return 1;
    }

    for (std::size_t id = 0; id < points.size(); ++id) {
        auto added = index.add(id, points[id].data());
        if (!added) {
            std::cout << "Error al insertar el vector " << id << "\n";
            return 1;
        }
    }
    double build_ms = elapsed_ms(start);

    bool ok = measure("HNSW", count, build_ms, queries, ground_truth,
                      [&](std::vector<float> const& query, ids_t& ids) {
                          auto found = index.search(query.data(), wanted);
                          if (!found) {
                              std::cout << "Error en la consulta HNSW.\n";
                              return false;
                          }
                          ids.reserve(found.size());
                          for (std::size_t i = 0; i < found.size(); ++i) {
                              ids.push_back(found[i].member.key);
                          }
                          return true;
                      });
    return ok ? 0 : 1;
}
