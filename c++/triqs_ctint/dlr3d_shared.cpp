// SPDX-License-Identifier: GPL-3.0-or-later
#include "dlr3d_shared.hpp"
#include <mpi/string.hpp>
#include <array>
#include <stdexcept>
#include <string>
#include <utility>

namespace triqs_ctint {

  dlr3d_shared::dlr3d_shared(cppdlr2d::dlr3d_grid grid, mpi::communicator comm)
     : grid_(std::move(grid)),
       size_(grid_.basis_size()),
       node_{comm.split_shared()},
       lu_(node_.comm, node_.comm.rank() == 0 ? size_ * size_ : 0),
       piv_(node_.comm, node_.comm.rank() == 0 ? size_ : 0),
       lu_data_(lu_.base(0)),
       piv_data_(piv_.base(0)) {
    lu_.lock();
    piv_.lock();
    int failed_rank = comm.size();
    std::string error;
    if (node_.comm.rank() == 0) {
      try {
        cppdlr2d::factorize_dlr3d(grid_, nda::matrix_view<double>{std::array{size_, size_}, lu_data_},
                                 nda::vector_view<int>{std::array{size_}, piv_data_});
      } catch (std::exception const &e) {
        failed_rank = comm.rank();
        error = e.what();
      }
      lu_.sync();
      piv_.sync();
    }
    // Publish the leader's stores, then synchronize each reader's view of the shared memory.
    node_.comm.barrier(0);
    lu_.sync();
    piv_.sync();
    piv_.unlock();
    lu_.unlock();

    failed_rank = mpi::all_reduce(failed_rank, comm, MPI_MIN);
    if (failed_rank != comm.size()) {
      mpi::broadcast(error, comm, failed_rank);
      throw std::runtime_error("DLR3D factorization on communicator rank " + std::to_string(failed_rank) + ": " + error);
    }
  }

  cppdlr2d::dlr3d_fit dlr3d_shared::fit(nda::matrix_const_view<double> samples) const {
    return cppdlr2d::dlr3d_fit{grid_, samples, nda::matrix_const_view<double>{std::array{size_, size_}, lu_data_},
                              nda::vector_const_view<int>{std::array{size_}, piv_data_}};
  }

} // namespace triqs_ctint
