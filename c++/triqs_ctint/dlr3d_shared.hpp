// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cppdlr2d/dlr3d.hpp>
#include <mpi/window.hpp>

namespace triqs_ctint {

  /// Own one read-only DLR3D factorization per shared-memory group in comm.
  /// Construct collectively with the same grid, and destroy collectively within each group before MPI finalization.
  class dlr3d_shared {
    public:
    dlr3d_shared(cppdlr2d::dlr3d_grid grid, mpi::communicator comm);
    dlr3d_shared(dlr3d_shared const &) = delete;
    dlr3d_shared &operator=(dlr3d_shared const &) = delete;

    /// No MPI calls. Samples may differ by rank, and the fit can outlive the windows.
    [[nodiscard]] cppdlr2d::dlr3d_fit fit(nda::matrix_const_view<double> samples) const;

    private:
    struct node_communicator {
      mpi::shared_communicator comm;
      ~node_communicator() { comm.free(); }
    };

    cppdlr2d::dlr3d_grid grid_;
    long size_;
    // Destroy both windows before freeing their communicator.
    node_communicator node_;
    mpi::shared_window<double> lu_;
    mpi::shared_window<int> piv_;
    double *lu_data_;
    int *piv_data_;
  };

} // namespace triqs_ctint
