// Copyright (c) 2017--present, The Simons Foundation
// This file is part of TRIQS/ctint and is licensed under the terms of GPLv3 or later.
// SPDX-License-Identifier: GPL-3.0-or-later
// See LICENSE in the root of this distribution for details.

#include "./params.hpp"
#include <h5/serialization.hpp>
#include <mpi/string.hpp>
#include <filesystem>
#include <unistd.h>

namespace triqs_ctint {

  namespace {
    // Only rank zero touches the grid directory. Propagate a failed load to all
    // ranks before any of them enter the payload broadcast.
    void prepare_grid(mpi::communicator comm, std::string const &dir, char const *name, auto build, auto load, auto save) {
      namespace fs = std::filesystem;
      std::string error;
      if (comm.rank() == 0) {
        auto path = fs::path(dir) / name;
        try {
          if (dir.empty()) {
            build();
          } else if (fs::exists(path)) {
            load(h5::file(path.string(), 'r'));
          } else {
            fs::create_directories(dir);
            build();
            // Concurrent jobs must never see a partially written HDF5 file.
            auto tmp = path.string() + ".XXXXXX";
            int fd = ::mkstemp(tmp.data());
            if (fd < 0) throw std::system_error(errno, std::generic_category(), "mkstemp");
            ::close(fd);
            save(h5::file(tmp, 'w'));
            fs::rename(tmp, path);
          }
        } catch (std::exception const &e) {
          error = path.string() + ": " + e.what();
        }
      }
      if (comm.size() > 1) mpi::broadcast(error, comm);
      if (!error.empty()) throw std::runtime_error(error);
    }
  } // namespace

  mesh::dlr2d_imfreq params_t::make_dlr2d_mesh(mesh::channel_enum channel, mpi::communicator comm) const {
    mesh::dlr2d_imfreq grid;
    double eps = dlr2d_eps.value_or(dlr_eps);
    prepare_grid(comm, dlr_grid_dir, channel == mesh::PH ? "M3ph.h5" : "M3pp.h5",
                 [&] { grid = {beta, dlr_wmax, eps, channel, dlr2d_compress_grid}; },
                 [&](h5::group f) {
                   grid = h5::read<mesh::dlr2d_imfreq>(f, "grid");
                   if (grid.channel() != channel || grid.beta() != beta || grid.compressgrid() != dlr2d_compress_grid
                       || grid.w_max() < dlr_wmax || grid.eps() > eps)
                     throw std::runtime_error("M3 grid incompatible with beta, channel, compression, cutoff or tolerance; choose another dlr_grid_dir");
                 },
                 [&](h5::group f) { h5::write(f, "grid", grid); });
    if (comm.size() == 1) return grid;
    // The TRIQS mesh archive includes the two pivot lists; deserialization
    // builds only the evaluation matrix, not the expensive pivoted QR.
    std::vector<std::byte> bytes;
    if (comm.rank() == 0) bytes = h5::serialize(grid);
    auto size = bytes.size();
    mpi::broadcast(size, comm);
    bytes.resize(size);
    mpi::check_mpi_call(MPI_Bcast(bytes.data(), size, MPI_BYTE, 0, comm.get()), "DLR2D mesh broadcast");
    if (comm.rank() != 0) grid = h5::deserialize<mesh::dlr2d_imfreq>(bytes);
    return grid;
  }

  cppdlr2d::dlr3d_grid params_t::make_dlr3d_grid(mpi::communicator comm) const {
    cppdlr2d::dlr3d_grid grid;
    double lambda = beta * dlr_wmax;
    prepare_grid(comm, dlr_grid_dir, "M4.h5",
                 [&] { grid = cppdlr2d::build_dlr3d(lambda, dlr3d_eps); },
                 [&](h5::group f) {
                   if (h5::read<double>(f, "lambda") < lambda || h5::read<double>(f, "eps") > dlr3d_eps)
                     throw std::runtime_error("M4 grid has insufficient cutoff or accuracy; choose another dlr_grid_dir");
                   grid.nodes = h5::read<nda::array<int, 2>>(f, "nodes");
                   grid.rf    = h5::read<nda::vector<double>>(f, "rf");
                 },
                 [&](h5::group f) {
                   h5::write(f, "lambda", lambda);
                   h5::write(f, "eps", dlr3d_eps);
                   h5::write(f, "nodes", grid.nodes);
                   h5::write(f, "rf", grid.rf);
                 });
    if (comm.size() > 1) {
      mpi::broadcast(grid.nodes, comm);
      mpi::broadcast(grid.rf, comm);
    }
    return cppdlr2d::augment_dlr3d(std::move(grid), dlr3d_symmetrize, dlr3d_diagonal_niv, dlr3d_diagonal_niw);
  }

  void h5_write(h5::group h5group, std::string subgroup_name, constr_params_t const &cp) {
    auto grp = h5group.create_group(subgroup_name);
    h5_write(grp, "n_tau", cp.n_tau);
    h5_write(grp, "dlr_wmax", cp.dlr_wmax);
    h5_write(grp, "dlr_eps", cp.dlr_eps);
    h5_write(grp, "beta", cp.beta);
    h5_write(grp, "gf_struct", cp.gf_struct);
    h5_write(grp, "use_D", cp.use_D);
    h5_write(grp, "use_Jperp", cp.use_Jperp);
    h5_write(grp, "n_tau_dynamical_interactions", cp.n_tau_dynamical_interactions);
  }

  void h5_read(h5::group h5group, std::string subgroup_name, constr_params_t &cp) {
    auto grp = h5group.open_group(subgroup_name);
    h5_read(grp, "n_tau", cp.n_tau);
    h5::try_read(grp, "dlr_wmax", cp.dlr_wmax);
    h5::try_read(grp, "dlr_eps", cp.dlr_eps);
    h5_read(grp, "beta", cp.beta);
    h5_read_gf_struct(grp, "gf_struct", cp.gf_struct);
    h5_read(grp, "use_D", cp.use_D);
    h5_read(grp, "use_Jperp", cp.use_Jperp);
    h5_read(grp, "n_tau_dynamical_interactions", cp.n_tau_dynamical_interactions);
  }

  void h5_write(h5::group h5group, std::string subgroup_name, solve_params_t const &sp) {
    auto grp = h5group.create_group(subgroup_name);
    h5_write(grp, "h_int", sp.h_int);
    h5_write(grp, "n_s", sp.n_s);
    h5_write(grp, "alpha", sp.alpha);
    h5_write(grp, "n_cycles", sp.n_cycles);
    h5_write(grp, "length_cycle", sp.length_cycle);
    h5_write(grp, "max_length_cycle", sp.max_length_cycle);
    h5_write(grp, "target_auto_corr_time", sp.target_auto_corr_time);
    h5_write(grp, "n_warmup_cycles", sp.n_warmup_cycles);
    h5_write(grp, "max_warmup_cycles", sp.max_warmup_cycles);
    h5_write(grp, "random_seed", sp.random_seed);
    h5_write(grp, "random_name", sp.random_name);
    h5_write(grp, "use_double_insertion", sp.use_double_insertion);
    h5_write(grp, "insertion_types", sp.insertion_types);
    h5_write(grp, "use_auxiliary_spin_flip", sp.use_auxiliary_spin_flip);
    h5_write(grp, "max_time", sp.max_time);
    h5_write(grp, "verbosity", sp.verbosity);
    h5_write(grp, "rethrow_exception", sp.rethrow_exception);
    h5_write(grp, "measure_average_sign", sp.measure_average_sign);
    h5_write(grp, "measure_average_k", sp.measure_average_k);
    h5_write(grp, "measure_histogram", sp.measure_histogram);
    h5_write(grp, "measure_densities", sp.measure_densities);
    h5_write(grp, "measure_density_matrix", sp.measure_density_matrix);
    h5_write(grp, "measure_M_tau", sp.measure_M_tau);
    h5_write(grp, "measure_M_iw", sp.measure_M_iw);
    h5_write(grp, "measure_M4_iw", sp.measure_M4_iw);
    h5_write(grp, "measure_M4_dlr", sp.measure_M4_dlr);
    h5_write(grp, "dlr3d_eps", sp.dlr3d_eps);
    h5_write(grp, "dlr3d_symmetrize", sp.dlr3d_symmetrize);
    h5_write(grp, "dlr3d_diagonal_niv", sp.dlr3d_diagonal_niv);
    h5_write(grp, "dlr3d_diagonal_niw", sp.dlr3d_diagonal_niw);
    h5_write(grp, "dlr2d_eps", sp.dlr2d_eps);
    h5_write(grp, "dlr_grid_dir", sp.dlr_grid_dir);
    h5_write(grp, "n_iw_M4", sp.n_iw_M4);
    h5_write(grp, "measure_M3pp_iw", sp.measure_M3pp_iw);
    h5_write(grp, "measure_M3ph_iw", sp.measure_M3ph_iw);
    h5_write(grp, "n_iw_M3", sp.n_iw_M3);
    h5_write(grp, "n_iW_M3", sp.n_iW_M3);
    h5_write(grp, "dlr2d_compress_grid", sp.dlr2d_compress_grid);
    h5_write(grp, "measure_M3pp_tau", sp.measure_M3pp_tau);
    h5_write(grp, "measure_M3ph_tau", sp.measure_M3ph_tau);
    h5_write(grp, "n_tau_M3", sp.n_tau_M3);
    h5_write(grp, "measure_chi2pp_tau", sp.measure_chi2pp_tau);
    h5_write(grp, "measure_chi2ph_tau", sp.measure_chi2ph_tau);
    h5_write(grp, "measure_chiAB_tau", sp.measure_chiAB_tau);
    h5_write(grp, "chi_ops", sp.chi_ops);
    h5_write(grp, "measure_static_obs", sp.measure_static_obs);
    h5_write(grp, "static_obs", sp.static_obs);
    h5_write(grp, "n_tau_static_obs", sp.n_tau_static_obs);
    h5_write(grp, "nfft_buf_size", sp.nfft_buf_size);
    h5_write(grp, "nfft_tol", sp.nfft_tol);
    h5_write(grp, "post_process", sp.post_process);
    h5_write(grp, "det_init_size", sp.det_init_size);
    h5_write(grp, "det_n_operations_before_check", sp.det_n_operations_before_check);
    h5_write(grp, "det_precision_warning", sp.det_precision_warning);
    h5_write(grp, "det_precision_error", sp.det_precision_error);
    h5_write(grp, "det_singular_threshold", sp.det_singular_threshold);
  }

  void h5_read(h5::group h5group, std::string subgroup_name, solve_params_t &sp) {
    auto grp = h5group.open_group(subgroup_name);
    // Take care! Do not read random_seed and verbosity as they should be different based on mpi rank
    h5_read(grp, "h_int", sp.h_int);
    h5_read(grp, "n_s", sp.n_s);
    h5_read(grp, "alpha", sp.alpha);
    h5_read(grp, "n_cycles", sp.n_cycles);
    h5_read(grp, "length_cycle", sp.length_cycle);
    h5::try_read(grp, "max_length_cycle", sp.max_length_cycle);
    h5::try_read(grp, "target_auto_corr_time", sp.target_auto_corr_time);
    h5_read(grp, "n_warmup_cycles", sp.n_warmup_cycles);
    h5::try_read(grp, "max_warmup_cycles", sp.max_warmup_cycles);
    h5_read(grp, "random_name", sp.random_name);
    h5_read(grp, "use_double_insertion", sp.use_double_insertion);
    h5::try_read(grp, "insertion_types", sp.insertion_types);
    h5::try_read(grp, "use_auxiliary_spin_flip", sp.use_auxiliary_spin_flip);
    h5_read(grp, "max_time", sp.max_time);
    h5_read(grp, "measure_average_sign", sp.measure_average_sign);
    h5_read(grp, "measure_average_k", sp.measure_average_k);
    h5_read(grp, "measure_histogram", sp.measure_histogram);
    h5::try_read(grp, "measure_densities", sp.measure_densities);
    if (!grp.has_key("measure_densities")) h5::try_read(grp, "measure_density", sp.measure_densities); // backward compat
    h5::try_read(grp, "measure_density_matrix", sp.measure_density_matrix);
    h5_read(grp, "measure_M_tau", sp.measure_M_tau);
    h5_read(grp, "measure_M_iw", sp.measure_M_iw);
    h5_read(grp, "measure_M4_iw", sp.measure_M4_iw);
    h5::try_read(grp, "measure_M4_dlr", sp.measure_M4_dlr);
    h5::try_read(grp, "dlr3d_eps", sp.dlr3d_eps);
    h5::try_read(grp, "dlr3d_symmetrize", sp.dlr3d_symmetrize);
    h5::try_read(grp, "dlr3d_diagonal_niv", sp.dlr3d_diagonal_niv);
    h5::try_read(grp, "dlr3d_diagonal_niw", sp.dlr3d_diagonal_niw);
    h5::try_read(grp, "dlr2d_eps", sp.dlr2d_eps);
    h5::try_read(grp, "dlr_grid_dir", sp.dlr_grid_dir);
    h5_read(grp, "n_iw_M4", sp.n_iw_M4);
    h5_read(grp, "measure_M3pp_iw", sp.measure_M3pp_iw);
    h5_read(grp, "measure_M3ph_iw", sp.measure_M3ph_iw);
    h5_read(grp, "n_iw_M3", sp.n_iw_M3);
    h5_read(grp, "n_iW_M3", sp.n_iW_M3);
    h5::try_read(grp, "dlr2d_compress_grid", sp.dlr2d_compress_grid);
    h5_read(grp, "measure_M3pp_tau", sp.measure_M3pp_tau);
    h5_read(grp, "measure_M3ph_tau", sp.measure_M3ph_tau);
    h5_read(grp, "n_tau_M3", sp.n_tau_M3);
    h5_read(grp, "measure_chi2pp_tau", sp.measure_chi2pp_tau);
    h5_read(grp, "measure_chi2ph_tau", sp.measure_chi2ph_tau);
    h5_read(grp, "measure_chiAB_tau", sp.measure_chiAB_tau);
    h5::try_read(grp, "chi_ops", sp.chi_ops);
    h5::try_read(grp, "measure_static_obs", sp.measure_static_obs);
    h5::try_read(grp, "static_obs", sp.static_obs);
    h5::try_read(grp, "n_tau_static_obs", sp.n_tau_static_obs);
    h5_read(grp, "nfft_buf_size", sp.nfft_buf_size);
    h5::try_read(grp, "nfft_tol", sp.nfft_tol);
    h5_read(grp, "post_process", sp.post_process);
    h5::try_read(grp, "det_init_size", sp.det_init_size);
    h5::try_read(grp, "det_n_operations_before_check", sp.det_n_operations_before_check);
    h5::try_read(grp, "det_precision_warning", sp.det_precision_warning);
    h5::try_read(grp, "det_precision_error", sp.det_precision_error);
    h5::try_read(grp, "det_singular_threshold", sp.det_singular_threshold);
  }

} // namespace triqs_ctint
