// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "../container_set.hpp"
#include "./scattering.hpp"

namespace triqs_ctint::measures {
  struct M4_dlr {
    M4_dlr(params_t const &params, qmc_config_t const &config, container_set *results, mpi::communicator comm);
    M4_dlr(M4_dlr const &) = delete;
    M4_dlr(M4_dlr &&) = default;
    void accumulate(mc_weight_t sign);
    void collect_results(mpi::communicator const &comm);

    private:
    params_t const &params;
    qmc_config_t const &config;
    container_set &results;
    mc_weight_t Z = 0;
    std::vector<std::array<long, 4>> pair_ids;
    std::vector<nda::array<dcomplex, 3, M3_M_layout>> M;
    std::vector<nfft::matrix_buffer_t<M3_M_layout>> buffers;
  };
} // namespace triqs_ctint::measures
