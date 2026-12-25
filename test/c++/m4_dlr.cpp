// SPDX-License-Identifier: GPL-3.0-or-later
#include <triqs_ctint/solver_core.hpp>
#include <h5/serialization.hpp>
#include <gtest/gtest.h>
#include <mpi/string.hpp>
#include <filesystem>
#include <set>

using namespace triqs_ctint;

TEST(DLR3D, SameConfigurations) {
  // Two orbitals exercise both the transposed scattering matrices and exchange.
  constr_params_t cp{};
  cp.beta      = 4;
  cp.dlr_wmax  = 4;
  cp.dlr_eps   = 1e-10;
  cp.gf_struct = {{"up", 2}, {"dn", 2}};
  solver_core s(cp);
  nda::matrix<double> h0{{-0.4, 0.3}, {0.3, -0.5}};
  for (auto &&g : s.G0_iw) {
    g(iw_) << iw_ - h0;
    g = inverse(g);
  }
  solve_params_t p{};
  p.alpha = alpha_t(2, 2, 2, 2);
  for (int a : range(2)) {
    p.h_int += n("up", a) * n("dn", a);
    p.alpha(a, nda::range::all, nda::range::all, 0) = nda::matrix<double>{{0.4, 0.}, {0., 0.6}};
    p.alpha(a, nda::range::all, nda::range::all, 1) = nda::matrix<double>{{0.6, 0.}, {0., 0.4}};
  }
  p.n_warmup_cycles = 40;
  p.length_cycle = 20;
  p.n_cycles = 32;
  p.verbosity = 0;
  p.post_process = true;
  p.measure_M_tau = false;
  p.measure_M_iw = true;
  p.measure_M3ph_iw = p.measure_M3pp_iw = true;
  p.dlr2d_eps = 1e-6;
  p.dlr2d_compress_grid = true;
  p.measure_M4ph_iw = p.measure_M4pp_iw = p.measure_M4_dlr = true;
  p.dlr3d_eps = 1e-4;
  constexpr int diagonal_niv = 3;
  constexpr int diagonal_niw = 1;
  p.dlr3d_symmetrize = true;
  p.dlr3d_diagonal_niv = diagonal_niv;
  p.dlr3d_diagonal_niw = diagonal_niw;
  p.nfft_tol = 1e-10;
  p.n_iw_M4 = 5;
  p.n_iW_M4 = 6;
  mpi::communicator world;
  if (world.rank() == 0) {
    p.dlr_grid_dir = (std::filesystem::temp_directory_path() / "ctint-grid-XXXXXX").string();
    ASSERT_NE(::mkdtemp(p.dlr_grid_dir.data()), nullptr);
  }
  mpi::broadcast(p.dlr_grid_dir, world);
  s.solve(p);

  auto const &nodes = s.M4_dlr_nodes.value();
  EXPECT_EQ(s.G0_iw[0].mesh().eps(), cp.dlr_eps);
  EXPECT_EQ(s.M3ph_iw_nfft.value()(0, 0).mesh().eps(), *p.dlr2d_eps);
  EXPECT_EQ(s.M3pp_iw_nfft.value()(0, 0).mesh().eps(), *p.dlr2d_eps);
  EXPECT_EQ(s.M4_dlr_rf->size(), cppdlr::build_dlr_rf(cp.beta * cp.dlr_wmax, p.dlr3d_eps, true).size());
  std::set<std::array<int, 3>> seen;
  std::array<double, 4> worst{}, peak{};
  long ph_count = 0, pp_count = 0;
  for (long t = 0; t < nodes.shape(0); ++t) {
    int m = nodes(t, 0), i = nodes(t, 1), j = nodes(t, 2);
    ASSERT_TRUE(seen.insert({m, i, j}).second);
    int f = p.n_iw_M4;
    if (i < -f || i >= f || j < -f || j >= f) continue;
    auto compare = [&](int q, chi4_dlr_t const &sparse, chi4_iw_t const &dense, int transfer) {
      for (int a : range(2))
        for (int b : range(2)) {
          auto ref = dense(a, b).data()(transfer + p.n_iW_M4 - 1, i + f, j + f, nda::ellipsis());
          auto got = sparse[a][b](t, nda::ellipsis());
          for (long l = 0; l < ref.size(); ++l) {
            double err = std::abs(got.data()[l] - ref.data()[l]);
            ASSERT_TRUE(std::isfinite(err));
            worst[q] = std::max(worst[q], err);
            peak[q] = std::max(peak[q], std::abs(ref.data()[l]));
          }
        }
    };
    if (std::abs(m) < p.n_iW_M4) {
      ++ph_count;
      compare(0, *s.M4_dlr, *s.M4ph_iw, m);
      compare(1, *s.G2_conn_dlr, *s.G2ph_conn_iw, m);
      compare(2, *s.G2_dlr, *s.G2ph_iw, m);
      compare(3, *s.F_dlr, *s.Fph_iw, m);
    }
    int pp = m + i + j + 1;
    if (std::abs(pp) < p.n_iW_M4) {
      ++pp_count;
      compare(0, *s.M4_dlr, *s.M4pp_iw, pp);
      compare(1, *s.G2_conn_dlr, *s.G2pp_conn_iw, pp);
      compare(2, *s.G2_dlr, *s.G2pp_iw, pp);
      compare(3, *s.F_dlr, *s.Fpp_iw, pp);
    }
  }
  ASSERT_GT(s.M4_dlr_n_basis, 0);
  EXPECT_TRUE(s.M4_dlr_symmetrize);
  for (auto const &node : seen) EXPECT_NE(seen.count(std::array<int, 3>{-node[0], -node[1] - 1, -node[2] - 1}), 0);
  for (int m = -diagonal_niw; m <= diagonal_niw; ++m)
    for (int n = -diagonal_niv; n < diagonal_niv; ++n) {
      EXPECT_NE(seen.count(std::array<int, 3>{m, n, n}), 0);
      int np = -m - n - 1;
      if (np >= -diagonal_niv && np < diagonal_niv) EXPECT_NE(seen.count(std::array<int, 3>{m, n, np}), 0);
    }
  std::cout << "M4 nodes=" << nodes.shape(0) << " PH overlap=" << ph_count << " PP overlap=" << pp_count << '\n';
  EXPECT_GT(ph_count, 0);
  EXPECT_GT(pp_count, 0);
  std::array labels{"M4", "G2_conn", "G2", "F"};
  for (int q : range(4)) {
    std::cout << labels[q] << " peak=" << peak[q] << " max error=" << worst[q] << '\n';
    EXPECT_GT(peak[q], 0) << labels[q];
    EXPECT_LE(worst[q], 1e-8) << labels[q];
  }

  auto restored = h5::deserialize<solver_core>(h5::serialize(s));
  EXPECT_EQ(restored.last_solve_params->dlr2d_eps, p.dlr2d_eps);
  EXPECT_EQ(restored.last_solve_params->dlr3d_eps, p.dlr3d_eps);
  EXPECT_EQ(restored.last_solve_params->dlr3d_symmetrize, p.dlr3d_symmetrize);
  EXPECT_EQ(restored.last_solve_params->dlr3d_diagonal_niv, p.dlr3d_diagonal_niv);
  EXPECT_EQ(restored.last_solve_params->dlr3d_diagonal_niw, p.dlr3d_diagonal_niw);
  EXPECT_EQ(restored.last_solve_params->dlr_grid_dir, p.dlr_grid_dir);
  EXPECT_TRUE(restored.last_solve_params->measure_M4_dlr);
  EXPECT_EQ(*restored.M4_dlr_nodes, nodes);
  EXPECT_EQ(*restored.M4_dlr_rf, *s.M4_dlr_rf);
  EXPECT_EQ(restored.M4_dlr_n_basis, s.M4_dlr_n_basis);
  EXPECT_EQ(restored.M4_dlr_symmetrize, s.M4_dlr_symmetrize);
  auto restored_grid = restored.m4_dlr_grid();
  EXPECT_EQ(restored_grid.nodes, nodes);
  EXPECT_EQ(restored_grid.basis_size(), s.M4_dlr_n_basis);
  EXPECT_TRUE(restored_grid.symmetrize);
  EXPECT_EQ(*restored.M4_dlr, *s.M4_dlr);
  EXPECT_EQ(*restored.G2_conn_dlr, *s.G2_conn_dlr);
  EXPECT_EQ(*restored.G2_dlr, *s.G2_dlr);
  EXPECT_EQ(*restored.F_dlr, *s.F_dlr);

  // Relax both the cutoff and tolerances. A new build would give different
  // grids; loading the originals must preserve the actual sampling points.
  params_t reuse(cp, p);
  reuse.dlr_wmax = 3;
  reuse.dlr2d_eps = 1e-5;
  reuse.dlr3d_eps = 1e-3;
  auto ph = reuse.make_dlr2d_mesh(mesh::PH, world);
  auto pp = reuse.make_dlr2d_mesh(mesh::PP, world);
  EXPECT_EQ(ph.eps(), *p.dlr2d_eps);
  EXPECT_EQ(pp.eps(), *p.dlr2d_eps);
  EXPECT_EQ(ph.dlr2d_if(), s.M3ph_iw_nfft.value()(0, 0).mesh().dlr2d_if());
  EXPECT_EQ(pp.dlr2d_if(), s.M3pp_iw_nfft.value()(0, 0).mesh().dlr2d_if());
  auto grid = reuse.make_dlr3d_grid(world);
  EXPECT_EQ(grid.nodes, nodes);
  EXPECT_EQ(grid.rf, *s.M4_dlr_rf);
  reuse.dlr3d_symmetrize = false;
  reuse.dlr3d_diagonal_niv = 0;
  reuse.dlr3d_diagonal_niw = 0;
  auto base_grid = reuse.make_dlr3d_grid(world);
  EXPECT_FALSE(base_grid.symmetrize);
  EXPECT_EQ(base_grid.basis_size(), base_grid.nodes.shape(0));
  EXPECT_EQ(base_grid.nodes.shape(0), s.M4_dlr_n_basis);
  for (long i = 0; i < base_grid.nodes.shape(0); ++i)
    for (int j = 0; j < 3; ++j) EXPECT_EQ(base_grid.nodes(i, j), nodes(i, j));
  if (world.rank() == 0) {
    std::filesystem::path dir = p.dlr_grid_dir;
    for (auto file : {"M3ph.h5", "M3pp.h5", "M4.h5"}) EXPECT_TRUE(std::filesystem::remove(dir / file));
    EXPECT_TRUE(std::filesystem::remove(dir));
  }
}

TEST(DLR3D, StaticWickTerms) {
  // Purely disconnected input with a constant M. The second row tests a
  // shifted external leg beyond the usual one-particle post-processing box.
  constr_params_t cp{};
  cp.beta = 4;
  cp.dlr_wmax = 4;
  cp.gf_struct = {{"up", 1}};
  solver_core s(cp);
  s.last_solve_params.emplace();
  s.G0_iw[0](iw_) << 1.0 / iw_;
  s.G0_iw_inv = inverse(s.G0_iw);
  s.G0_shift_iw = s.G0_iw;
  constexpr double h = 0.25;
  s.M_hartree = triqs_ctint::block_matrix_t{nda::matrix<g_tau_scalar_t>{{h}}};
  s.M_iw_nfft = s.G0_iw;
  s.M_iw_nfft.value()() = 0;
  s.M4_dlr_nodes = nda::array<int, 2>{{0, -141, 0}, {180, 0, 0}};
  auto &raw = s.M4_dlr.emplace(1)[0].emplace_back(2, 1, 1, 1, 1);
  raw(0, 0, 0, 0, 0) = cp.beta * h * h;
  raw(1, 0, 0, 0, 0) = -cp.beta * h * h;
  s.post_process();
  auto g = [&](int n) {
    dcomplex z = mesh::matsubara_freq{n, cp.beta, Fermion};
    return 1.0 / z + h / (z * z);
  };
  std::array ref{cp.beta * g(-141) * g(0), -cp.beta * g(0) * g(180)};
  for (int t : range(2)) {
    EXPECT_LE(std::abs(s.G2_conn_dlr.value()[0][0](t, 0, 0, 0, 0)), 1e-8);
    EXPECT_LE(std::abs(s.F_dlr.value()[0][0](t, 0, 0, 0, 0)), 1e-8);
    EXPECT_LE(std::abs(s.G2_dlr.value()[0][0](t, 0, 0, 0, 0) - ref[t]), 1e-8);
  }
}

int main(int argc, char **argv) {
  mpi::environment env(argc, argv);
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
