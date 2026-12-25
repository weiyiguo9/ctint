// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "../qmc_config.hpp"
#include <triqs/utility/nfft/matrix_buffer.hpp>

namespace triqs_ctint::measures {
  // Both M3ph and M4 require M(w_out,w_in). Wrapping -tau to beta-tau
  // contributes a minus sign on the fermionic incoming leg.
  inline void add_scattering_matrix(nfft::matrix_buffer_t<M3_M_layout> &buffer, det_t const &det, det_t::matrix_type const &inverse, double beta) {
    long k = det.size();
    std::vector<double> x(k), y(k);
    std::vector<int> u_x(k), u_y(k);
    for (long j = 0; j < k; ++j) {
      x[j]   = double(det.get_y(j).tau);
      u_x[j] = det.get_y(j).u;
      y[j]   = beta - double(det.get_x(j).tau);
      u_y[j] = det.get_x(j).u;
    }
    buffer.push_product(x.data(), u_x.data(), k, y.data(), u_y.data(), k, nda::matrix<dcomplex>(-inverse));
  }
} // namespace triqs_ctint::measures
