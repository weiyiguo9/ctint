// SPDX-License-Identifier: GPL-3.0-or-later
#include <triqs_ctint/dlr3d_shared.hpp>
#include <gtest/gtest.h>
#include <mpi/environment.hpp>
#include <cmath>

TEST(DLR3DShared, IndependentRankSamples) {
  mpi::communicator world;
  ASSERT_EQ(world.size(), 2);
  auto node = world.split_shared();
  int node_size = node.size();
  node.free();
  ASSERT_EQ(node_size, 2);

  auto grid = cppdlr2d::build_dlr3d(4., 1e-2);
  auto const &nodes = grid.nodes;
  nda::matrix<double> samples(nodes.shape(0), 2);
  nda::array<int, 2> targets{{nodes(0, 0), nodes(0, 1), nodes(0, 2)}, {13, -5, 9}};
  double rank = world.rank();
  for (long i = 0; i < nodes.shape(0); ++i) {
    EXPECT_FALSE(nodes(i, 0) == targets(1, 0) && nodes(i, 1) == targets(1, 1) && nodes(i, 2) == targets(1, 2));
    samples(i, 0) = (rank + 1.) / (1. + std::abs(nodes(i, 0)) + std::abs(nodes(i, 1)) + std::abs(nodes(i, 2)));
    samples(i, 1) = samples(i, 0) * (nodes(i, 1) + rank);
  }

  auto fit = [&] {
    triqs_ctint::dlr3d_shared factorization{grid, world};
    return factorization.fit(samples);
  }();
  auto got = fit.evaluate(targets);
  auto ref = cppdlr2d::dlr3d_fit{grid, samples}.evaluate(targets);
  EXPECT_GT(std::abs(ref(1, 0)), 1e-8);
  for (long i = 0; i < targets.shape(0); ++i)
    for (long j = 0; j < samples.shape(1); ++j) EXPECT_NEAR(got(i, j), ref(i, j), 1e-10);
}

int main(int argc, char **argv) {
  mpi::environment env(argc, argv);
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
