// SPDX-License-Identifier: GPL-3.0-or-later
#include "./M4_dlr.hpp"
#include "./M4_update.hpp"
#include <map>

namespace triqs_ctint::measures {
  M4_dlr::M4_dlr(params_t const &p, qmc_config_t const &cfg, container_set *out, mpi::communicator comm)
     : params(p), config(cfg), results(*out) {
    auto grid = p.make_dlr3d_grid(comm);
    results.M4_dlr_n_basis = grid.basis_size();
    results.M4_dlr_symmetrize = grid.symmetrize;
    results.M4_dlr_rf = std::move(grid.rf);
    auto &nodes = results.M4_dlr_nodes.emplace(std::move(grid.nodes));

    // Both Wick products use the same scattering matrix. Index only the
    // union of required frequency pairs; no interpolation inside a sample.
    std::map<std::pair<int, int>, long> ids;
    std::vector<std::array<mesh::matsubara_freq, 2>> targets;
    auto id = [&](int a, int b) {
      auto [it, added] = ids.try_emplace({a, b}, targets.size());
      if (added) targets.push_back({mesh::matsubara_freq{a, p.beta, Fermion}, mesh::matsubara_freq{b, p.beta, Fermion}});
      return it->second;
    };
    for (long i = 0; i < nodes.shape(0); ++i) {
      int m = nodes(i, 0), n = nodes(i, 1), np = nodes(i, 2);
      pair_ids.push_back({id(n + m, n), id(np, np + m), id(np, n), id(n + m, np + m)});
    }
    auto &values = results.M4_dlr.emplace(p.n_blocks());
    M.reserve(p.n_blocks());
    for (int a : range(p.n_blocks())) {
      long na = p.gf_struct[a].second;
      auto &matrix = M.emplace_back(targets.size(), na, na);
      buffers.emplace_back(matrix, targets, na);
      for (int b : range(p.n_blocks())) {
        long nb = p.gf_struct[b].second;
        values[a].emplace_back(nodes.shape(0), na, na, nb, nb) = 0;
      }
    }
  }

  void M4_dlr::accumulate(mc_weight_t sign) {
    Z += sign;
    for (int a : range(params.n_blocks())) {
      auto const &det = config.dets[a];
      M[a]() = 0;
      if (det.size()) add_scattering_matrix(buffers[a], det, det.inverse_matrix(), params.beta);
    }
    auto all = nda::range::all;
    for (int a : range(params.n_blocks()))
      for (int b : range(params.n_blocks())) {
        auto &acc = results.M4_dlr.value()[a][b];
        long na = M[a].shape(1), nb = M[b].shape(1);
        const int size = nb <= max_block ? int(nb) : 0;
        poet::dispatch(
           [&]<int N, int Diag>() {
             for (long t = 0; t < acc.shape(0); ++t) {
               auto [ab, cd, ad, cb] = pair_ids[t];
               add_m4_point<N, bool(Diag)>(sign, M[a](ab, all, all), M[b](cd, all, all), M[a](ad, all, all), M[b](cb, all, all),
                                          acc(t, all, all, all, all), na, nb);
             }
           },
           poet::dispatch_param<poet::inclusive_range<0, max_block>>{size}, poet::dispatch_param<poet::inclusive_range<0, 1>>{a == b});
      }
  }

  void M4_dlr::collect_results(mpi::communicator const &comm) {
    Z = mpi::all_reduce(Z, comm);
    for (auto &row : results.M4_dlr.value())
      for (auto &block : row) {
        block = mpi::all_reduce(block, comm);
        block /= Z * params.beta;
      }
  }
} // namespace triqs_ctint::measures
