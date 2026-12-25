// Copyright (c) 2023--present, The Simons Foundation
// This file is part of TRIQS/ctint and is licensed under the terms of GPLv3 or later.
// SPDX-License-Identifier: GPL-3.0-or-later
// See LICENSE in the root of this distribution for details.

#include "./M4ph_iw.hpp"
#include "./M4_update.hpp"

#include <poet/poet.hpp>

#include <array>
#include <cassert>

namespace triqs_ctint::measures {


  void iw4ph_accumulate(const mc_weight_t sign, M4_M_t const &M, chi4_iw_v_t &M4ph, const int bl1, const int bl2, const long bl2_size) noexcept {
    // Dispatch once per block pair, outside the mesh sweep: inside, N and diagonal are compile-time
    // so every accumulation loop has a known trip count and unrolls. A block size beyond max_block
    // maps to N == 0, the runtime-length path.
    const int n = (bl2_size <= max_block) ? static_cast<int>(bl2_size) : 0;
    poet::dispatch(
       [&]<int N, int Diag>() {
         constexpr bool diagonal = static_cast<bool>(Diag);

         // poet passes this lambda to the dispatch table by reference, so anything reached through a
         // capture stays a memory load the stores to acc can appear to alias. Copy it out once here.
         const mc_weight_t sgn = sign;

         auto const &[iW_mesh, iw_mesh, _] = M4ph(0, 0).mesh();
         auto const &M1                    = M[bl1];
         auto const &M2                    = M[bl2];
         auto const bl1_size               = M1.target_shape()[0];
         auto &acc_bl                      = M4ph(bl1, bl2);

         for (auto iW : iW_mesh) {
           for (auto iw : iw_mesh) {
             // iW + iw is fixed for the whole iwp sweep, and so is the M1a it selects.
             const auto iW_iw = iW + iw;
             const auto M1a   = M1[iW_iw, iw.value()];
             for (auto iwp : iw_mesh) {
               const auto iW_iwp = iW + iwp;
               const auto M2a    = M2[iwp.value(), iW_iwp];
               const auto M1b    = M1[iwp.value(), iw.value()];
               const auto M2b    = M2[iW_iw, iW_iwp];
               auto acc          = acc_bl[iW, iw, iwp];

               add_m4_point<N, diagonal>(sgn, M1a, M2a, M1b, M2b, acc, bl1_size, bl2_size);
             }
           }
         }
       },
       poet::dispatch_param<poet::inclusive_range<0, max_block>>{n}, poet::dispatch_param<poet::inclusive_range<0, 1>>{bl1 == bl2});
  }

  M4ph_iw::M4ph_iw(params_t const &params_, qmc_config_t const &qmc_config_, container_set *results)
     : params(params_), qmc_config(qmc_config_), buf_arrarr(params_.n_blocks()) {

    // Construct Matsubara mesh
    mesh::imfreq iW_mesh{params.beta, Boson, params.n_iW_M4};
    mesh::imfreq iw_mesh{params.beta, Fermion, params.n_iw_M4};
    mesh::prod<imfreq, imfreq, imfreq> M4ph_iw_mesh{iW_mesh, iw_mesh, iw_mesh};

    // Init measurement container and capture view
    results->M4ph_iw = make_block2_gf(M4ph_iw_mesh, params.gf_struct);
    M4ph_iw_.rebind(results->M4ph_iw.value());
    M4ph_iw_() = 0;

    // Construct Matsubara mesh for temporary Matrix
    mesh::imfreq iw_mesh_large{params.beta, Fermion, params.n_iW_M4 + params.n_iw_M4 + 1};
    mesh::prod<imfreq, imfreq> M_mesh{iw_mesh_large, iw_mesh_large};

    // Initialize intermediate scattering matrix
    M = block_gf{M_mesh, params.gf_struct};

    // Create nfft buffers
    for (int bl : range(params.n_blocks())) {
      auto init_target_func = [&](int i, int j) {
        return nfft::buffer_t<2>{slice_target_to_scalar(M[bl], i, j).data(), params.nfft_buf_size, params.beta, params.nfft_tol};
      };
      buf_arrarr(bl) = array_adapter{M[bl].target_shape(), init_target_func};
    }
  }

  void M4ph_iw::accumulate(mc_weight_t sign) {
    // Accumulate sign
    Z += sign;

    // Calculate intermediate scattering matrix
    M() = 0;
    for (int bl : range(params.n_blocks()))
      //for (auto &[c_i, cdag_j, Ginv1] : qmc_config.dets[b1]) // FIXME c++17
      foreach (qmc_config.dets[bl],
               [&](c_t const &c_i, cdag_t const &cdag_j, auto const &Ginv_ji) { // Care for negative frequency in c transform (for M-objects)
                 buf_arrarr(bl)(cdag_j.u, c_i.u).push_back({double(cdag_j.tau), params.beta - double(c_i.tau)}, -Ginv_ji);
               });
    for (auto &buf_arr : buf_arrarr)
      for (auto &buf : buf_arr) buf.flush(); // Flush remaining points from all buffers

    for (int bl1 : range(params.n_blocks()))
      for (int bl2 : range(params.n_blocks())) iw4ph_accumulate(sign, M, M4ph_iw_, bl1, bl2, M[bl2].target_shape()[0]);
  }

  void M4ph_iw::collect_results(mpi::communicator const &comm) {
    // Collect results and normalize
    Z        = mpi::all_reduce(Z, comm);
    M4ph_iw_ = mpi::all_reduce(M4ph_iw_, comm);
    M4ph_iw_ = M4ph_iw_ / (Z * params.beta);
  }

} // namespace triqs_ctint::measures
