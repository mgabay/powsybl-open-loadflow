/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.equations;

import com.powsybl.commons.PowsyblException;
import com.powsybl.ieeecdf.converter.IeeeCdfNetworkFactory;
import com.powsybl.iidm.network.Network;
import com.powsybl.math.matrix.DenseMatrix;
import com.powsybl.math.matrix.DenseMatrixFactory;
import com.powsybl.math.matrix.Matrix;
import com.powsybl.math.matrix.MatrixException;
import com.powsybl.math.matrix.MatrixFactory;
import com.powsybl.math.matrix.SparseMatrixFactory;
import com.powsybl.openloadflow.ac.equations.AcEquationSystemCreator;
import com.powsybl.openloadflow.ac.equations.AcEquationType;
import com.powsybl.openloadflow.ac.equations.AcStateVectorUtil;
import com.powsybl.openloadflow.ac.equations.AcVariableType;
import com.powsybl.openloadflow.ac.equations.vector.AcVectorizedEquationSystemCreator;
import com.powsybl.openloadflow.network.FirstSlackBusSelector;
import com.powsybl.openloadflow.network.LfBranch;
import com.powsybl.openloadflow.network.LfBus;
import com.powsybl.openloadflow.network.LfNetwork;
import com.powsybl.openloadflow.network.impl.Networks;
import com.powsybl.openloadflow.network.util.UniformValueVoltageInitializer;
import com.powsybl.openloadflow.test.CountingMatrixFactory;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

import java.util.ArrayDeque;
import java.util.Arrays;
import java.util.Deque;
import java.util.HashSet;
import java.util.List;
import java.util.Random;
import java.util.Set;
import java.util.function.Consumer;
import java.util.function.Supplier;
import java.util.stream.LongStream;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Random sequences of changes of an AC equation system (branch outages, bus losses, PV/PQ switching, saves and
 * restorations of the topology, choices of the reference structure, state updates, changes accumulated between
 * solves): a {@link JacobianMatrix} reusing the matrix and LU decomposition of its reference structure, possibly
 * preserving its structure, must solve like a Jacobian matrix that never reuses them.
 * <p>
 * The oracle is a Jacobian matrix listening to the same equation system that builds a new matrix and LU decomposition
 * at each structure change, as before reference structure reuse existed ({@link OracleJacobianMatrix}). Both go through
 * the same sequence of value updates, so that their LU decompositions are computed the same way: a Jacobian matrix
 * built from scratch at each step would not be a valid oracle, since an update reusing the pivots chosen for previous
 * values does not give the same rounding errors as a full decomposition. Solutions are then exactly the ones of the
 * oracle, except with a sparse LU decomposition and a preserved structure, whose solutions are checked through their
 * backward error for the matrix of the oracle.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class JacobianMatrixReuseFuzzTest {

    /**
     * Accuracy of the solutions when the structure is preserved with a sparse LU decomposition (KLU): the normwise
     * backward error of a solution may be at most this factor larger than the one of the oracle, or at most
     * {@link #BACKWARD_ERROR_FLOOR}.
     * <p>
     * Reusing the reference LU decomposition gives exactly the same solutions as a full decomposition: values are
     * re-factorized from scratch and the symbolic analysis of a sparse LU only depends on the structure. With a dense LU
     * decomposition, a mapped structure also gives exactly the same solutions (checked on all seeds): partial pivoting
     * finds the same pivots in the live rows and columns, which keep their relative order in the reference structure,
     * and the unit pivots of the dead ones change no other value. With KLU, a mapped structure is solved with another
     * pivot sequence than a full decomposition (the fill-reducing ordering of the reference structure, pivots chosen
     * again with the threshold partial pivoting of KLU), so that its solutions differ from the ones of the oracle by
     * rounding errors amplified by the conditioning of the matrix: they are checked through their backward error, which
     * does not depend on the conditioning.
     */
    private static final double BACKWARD_ERROR_FACTOR = 10;

    /**
     * Backward error always accepted with KLU, as the one of the oracle may be close to the machine precision: on the
     * steps solved with a mapped structure, measured on these cases with 20 seeds, the backward error is at most 5e-12,
     * and exceeds the factor where the one of the oracle is close to the machine precision (1e-13 against 1e-16); on the
     * other steps, KLU itself reaches 7e-9 (vectorized equation system of the 118 buses network). A solve of another
     * system than the one of the current structure (a mapping error) gives a backward error of about 1, and a relative
     * error of 1e-9 on a single right-hand side value of a mapped solve is already detected.
     */
    private static final double BACKWARD_ERROR_FLOOR = 1e-10;

    /**
     * Random topology changes. As after a contingency in a security analysis, the buses disconnected from the slack bus
     * are disabled with all their branches. The topology can be saved and restored, as security and sensitivity
     * analyses do with the base case.
     */
    private static final class TopologyChanges {

        private final Random random;

        private final LfBus slackBus;

        private final List<LfBranch> branches;

        private final List<LfBus> buses;

        private final List<LfBus> voltageControlledBuses;

        private final Set<LfBranch> branchesInOutage = new HashSet<>();

        private final Set<LfBus> lostBuses = new HashSet<>(); // buses disconnected from all their branches

        private final Set<LfBus> pqBuses = new HashSet<>(); // voltage controlled buses switched to PQ

        private final Set<LfBranch> savedBranchesInOutage = new HashSet<>();

        private final Set<LfBus> savedLostBuses = new HashSet<>();

        private final Set<LfBus> savedPqBuses = new HashSet<>();

        private TopologyChanges(LfNetwork network, Random random) {
            this.random = random;
            branches = network.getBranches();
            buses = network.getBuses();
            slackBus = buses.stream().filter(LfBus::isSlack).findFirst().orElseThrow();
            voltageControlledBuses = buses.stream().filter(LfBus::isGeneratorVoltageControlEnabled).toList();
        }

        private void save() {
            savedBranchesInOutage.clear();
            savedBranchesInOutage.addAll(branchesInOutage);
            savedLostBuses.clear();
            savedLostBuses.addAll(lostBuses);
            savedPqBuses.clear();
            savedPqBuses.addAll(pqBuses);
        }

        private void applyRandomChange() {
            int kind = random.nextInt(10);
            if (kind < 3) {
                // restoration of the saved topology: gives back the saved structure
                branchesInOutage.clear();
                branchesInOutage.addAll(savedBranchesInOutage);
                lostBuses.clear();
                lostBuses.addAll(savedLostBuses);
                pqBuses.clear();
                pqBuses.addAll(savedPqBuses);
            } else if (kind < 5) {
                // outage or restoration of a branch: values and zeros change, buses may be disconnected
                LfBranch branch = branches.get(random.nextInt(branches.size()));
                if (!branchesInOutage.remove(branch)) {
                    branchesInOutage.add(branch);
                }
            } else if (kind < 7) {
                // loss or restoration of a bus: equations and variables leave or enter the structure
                LfBus bus = buses.get(random.nextInt(buses.size()));
                if (!bus.isSlack() && !bus.isReference() && !lostBuses.remove(bus)) {
                    lostBuses.add(bus);
                }
            } else if (kind < 9) {
                // PV/PQ switching: equations change
                LfBus bus = voltageControlledBuses.get(random.nextInt(voltageControlledBuses.size()));
                if (!pqBuses.remove(bus)) {
                    pqBuses.add(bus);
                }
            } else {
                movePqSwitching();
            }
            apply();
        }

        /**
         * Moves a PV to PQ switching to a bus with the same number of branches: the structure often has the same
         * dimensions and the same number of matrix elements as before, but another pattern.
         */
        private void movePqSwitching() {
            // drawn from lists, not sets, so that the sequence of changes is reproducible
            List<LfBus> switchedBuses = voltageControlledBuses.stream().filter(pqBuses::contains).toList();
            if (switchedBuses.isEmpty()) {
                return;
            }
            LfBus switchedBus = switchedBuses.get(random.nextInt(switchedBuses.size()));
            List<LfBus> similarBuses = voltageControlledBuses.stream()
                    .filter(bus -> !pqBuses.contains(bus) && bus.getBranches().size() == switchedBus.getBranches().size())
                    .toList();
            if (!similarBuses.isEmpty()) {
                pqBuses.remove(switchedBus);
                pqBuses.add(similarBuses.get(random.nextInt(similarBuses.size())));
            }
        }

        private boolean isConnected(LfBranch branch) {
            return !branchesInOutage.contains(branch) && !lostBuses.contains(branch.getBus1()) && !lostBuses.contains(branch.getBus2());
        }

        /**
         * Applies the topology to the network: branches are disabled before their buses and enabled after them, and
         * PV/PQ switching is applied to enabled buses only (to disabled ones when they are enabled again).
         */
        private void apply() {
            Set<LfBus> connectedBuses = new HashSet<>();
            Deque<LfBus> toVisit = new ArrayDeque<>(List.of(slackBus));
            while (!toVisit.isEmpty()) {
                LfBus bus = toVisit.pop();
                if (connectedBuses.add(bus)) {
                    bus.getBranches().stream()
                            .filter(this::isConnected)
                            .map(branch -> branch.getBus1() == bus ? branch.getBus2() : branch.getBus1())
                            .forEach(toVisit::push);
                }
            }
            branches.stream()
                    .filter(branch -> !branch.isDisabled() && !(isConnected(branch) && connectedBuses.contains(branch.getBus1())))
                    .forEach(branch -> branch.setDisabled(true));
            buses.stream()
                    .filter(bus -> bus.isDisabled() == connectedBuses.contains(bus))
                    .forEach(bus -> bus.setDisabled(!connectedBuses.contains(bus)));
            branches.stream()
                    .filter(branch -> branch.isDisabled() && isConnected(branch) && connectedBuses.contains(branch.getBus1()))
                    .forEach(branch -> branch.setDisabled(false));
            voltageControlledBuses.stream()
                    .filter(bus -> !bus.isDisabled() && bus.isGeneratorVoltageControlEnabled() == pqBuses.contains(bus))
                    .forEach(bus -> bus.setGeneratorVoltageControlEnabledAndRecomputeTargetQ(!pqBuses.contains(bus)));
        }
    }

    /**
     * Matrices built by the test matrix factories are Mockito spies, whose calls are slow: the number of steps and of
     * seeds on the larger network is limited to keep the test fast.
     */
    private static Stream<Arguments> cases() {
        return Stream.of(
                withSeeds(3, 14, "dense", false, 150, false, false),
                withSeeds(3, 14, "sparse", false, 150, false, false),
                withSeeds(1, 118, "sparse", true, 75, false, false),
                withSeeds(6, 14, "dense", false, 150, true, false),
                withSeeds(6, 14, "sparse", true, 150, true, false),
                withSeeds(6, 14, "sparse", false, 150, true, false),
                withSeeds(1, 118, "sparse", false, 75, true, false),
                withSeeds(2, 118, "sparse", true, 75, true, false),
                // with the natural pairing: the reference structure is the solver matrix of its layout
                withSeeds(3, 14, "dense", false, 150, false, true),
                withSeeds(3, 14, "sparse", true, 150, false, true),
                withSeeds(6, 14, "dense", false, 150, true, true),
                withSeeds(6, 14, "sparse", true, 150, true, true),
                withSeeds(6, 14, "sparse", false, 150, true, true),
                withSeeds(2, 118, "sparse", false, 75, true, true))
                .flatMap(s -> s);
    }

    /**
     * A case run with the random seeds 1 to seedCount.
     */
    private static Stream<Arguments> withSeeds(int seedCount, Object... arguments) {
        return LongStream.rangeClosed(1, seedCount).mapToObj(seed -> {
            Object[] argumentsWithSeed = Arrays.copyOf(arguments, arguments.length + 1);
            argumentsWithSeed[arguments.length] = seed;
            return Arguments.of(argumentsWithSeed);
        });
    }

    private static Network createNetwork(int busCount) {
        return busCount == 14 ? IeeeCdfNetworkFactory.create14() : IeeeCdfNetworkFactory.create118();
    }

    private static double[] createRhs(int size) {
        double[] b = new double[size];
        for (int i = 0; i < size; i++) {
            b[i] = 1.0 + (i % 7) * 0.25 - (i % 3) * 0.5;
        }
        return b;
    }

    /**
     * Outcome of a solve: the solution, or a description of the exception (random changes can give a structure that is
     * not square, or a singular matrix).
     */
    private static Object outcome(Supplier<double[]> solve) {
        try {
            return solve.get();
        } catch (MatrixException e) {
            // the message depends on the operation that fails (decomposition or update)
            return MatrixException.class.getSimpleName();
        } catch (PowsyblException e) {
            return e.toString();
        }
    }

    private static double[] solveVector(Consumer<double[]> solver, int size) {
        double[] b = createRhs(size);
        solver.accept(b);
        return b;
    }

    private static double[] createSecondRhs(int size) {
        double[] b = createRhs(size);
        double[] b2 = new double[size];
        for (int i = 0; i < size; i++) {
            b2[i] = -b[size - 1 - i];
        }
        return b2;
    }

    private static double[] solveMatrix(Consumer<DenseMatrix> solver, int size) {
        double[] b = createRhs(size);
        double[] b2 = createSecondRhs(size);
        DenseMatrix m = new DenseMatrix(size, 2);
        for (int i = 0; i < size; i++) {
            m.set(i, 0, b[i]);
            m.set(i, 1, b2[i]);
        }
        solver.accept(m);
        double[] x = new double[2 * size];
        for (int i = 0; i < size; i++) {
            x[i] = m.get(i, 0);
            x[size + i] = m.get(i, 1);
        }
        return x;
    }

    /**
     * Outcomes of solves with vector and matrix right-hand sides, in both directions.
     */
    private static List<Object> solveAll(JacobianMatrix<AcVariableType, AcEquationType> j, int size) {
        return List.of(
                outcome(() -> solveVector(j::solve, size)),
                outcome(() -> solveVector(j::solveTransposed, size)),
                outcome(() -> solveMatrix(j::solveTransposed, size)),
                outcome(() -> solveMatrix(j::solve, size)));
    }

    /**
     * Checks that outcomes are exactly the same: same exceptions, same solutions (NaN equals NaN).
     */
    private static void assertSameOutcomes(List<Object> expected, List<Object> actual, String context) {
        for (int k = 0; k < expected.size(); k++) {
            String what = context + ", solve " + k;
            if (expected.get(k) instanceof double[] expectedSolution) {
                assertArrayEquals(expectedSolution, assertInstanceOf(double[].class, actual.get(k), what), what);
            } else {
                assertEquals(expected.get(k), actual.get(k), what);
            }
        }
    }

    /**
     * Normwise backward error, in infinity norm, of a solution x of A x = b: ||b - A x|| / (||A|| ||x|| + ||b||), the
     * smallest relative perturbation of A and b of which x is the exact solution (Rigal and Gaches). Unlike the error
     * on the solution, it does not depend on the conditioning of A: a backward stable solve gives a few units of the
     * machine precision times a growth factor, and a solve of another system (a wrong mapping) gives about 1.
     *
     * @param matrix the logical matrix, A or its transpose
     */
    private static double backwardError(DenseMatrix matrix, boolean transposed, double[] b, double[] x, int offset) {
        int n = b.length;
        double residualNorm = 0;
        double matrixNorm = 0;
        double solutionNorm = 0;
        double rhsNorm = 0;
        for (int i = 0; i < n; i++) {
            double residual = b[i];
            double rowNorm = 0;
            for (int j = 0; j < n; j++) {
                double a = transposed ? matrix.get(j, i) : matrix.get(i, j);
                residual -= a * x[offset + j];
                rowNorm += Math.abs(a);
            }
            residualNorm = Math.max(residualNorm, Math.abs(residual));
            matrixNorm = Math.max(matrixNorm, rowNorm);
            solutionNorm = Math.max(solutionNorm, Math.abs(x[offset + i]));
            rhsNorm = Math.max(rhsNorm, Math.abs(b[i]));
        }
        return residualNorm / (matrixNorm * solutionNorm + rhsNorm);
    }

    /**
     * Maximum backward error of the solutions of {@link #solveAll} for the logical matrix (NaN if a solution is not
     * finite, as from a singular matrix that the LU decomposition does not detect).
     */
    private static double maxBackwardError(Matrix logicalMatrix, List<Object> outcomes, int size) {
        DenseMatrix matrix = logicalMatrix.toDense();
        double[] b = createRhs(size);
        double[] b2 = createSecondRhs(size);
        double maxError = 0;
        for (int k = 0; k < outcomes.size(); k++) {
            if (outcomes.get(k) instanceof double[] x) {
                boolean transposed = k == 1 || k == 2;
                maxError = Math.max(maxError, backwardError(matrix, transposed, b, x, 0));
                if (k >= 2) {
                    maxError = Math.max(maxError, backwardError(matrix, transposed, b2, x, size));
                }
            }
        }
        return maxError;
    }

    /**
     * Whether the structure is mapped onto the reference one with removed equations and variables, whose matrix is then
     * not available.
     */
    private static boolean isMapped(JacobianMatrix<AcVariableType, AcEquationType> j) {
        try {
            j.getMatrix();
            return false;
        } catch (IllegalStateException e) {
            return true;
        }
    }

    /**
     * Kind of outcome: a solution or the exception.
     */
    private static Object kind(Object outcome) {
        return outcome instanceof double[] ? "solution" : outcome;
    }

    @ParameterizedTest(name = "ieee{0} {1} vectorized={2} steps={3} preserveStructure={4} naturalPairing={5} seed={6}")
    @MethodSource("cases")
    void testRandomChanges(int busCount, String factoryName, boolean vectorized, int steps, boolean preserveStructure, boolean naturalPairing,
                           long seed) {
        Supplier<MatrixFactory> factory = "dense".equals(factoryName) ? DenseMatrixFactory::new : SparseMatrixFactory::new;
        LfNetwork network = Networks.load(createNetwork(busCount), new FirstSlackBusSelector()).getFirst();
        EquationSystem<AcVariableType, AcEquationType> equationSystem = vectorized
                ? new AcVectorizedEquationSystemCreator(network).create()
                : new AcEquationSystemCreator(network).create();
        AcStateVectorUtil.initStateVector(network, equationSystem, new UniformValueVoltageInitializer());
        Random random = new Random(seed);
        TopologyChanges topologyChanges = new TopologyChanges(network, random);
        CountingMatrixFactory matrixFactory = new CountingMatrixFactory(factory.get());
        CountingMatrixFactory noReuseMatrixFactory = new CountingMatrixFactory(factory.get());

        // a mapped structure is solved like the structure itself with a dense LU decomposition (partial pivoting on the
        // same values in the same relative order), not with KLU. With the natural pairing, the LU decomposition gets the
        // rows and columns in another order than the oracle, which changes rounding errors whatever the LU decomposition
        boolean exact = !naturalPairing && (!preserveStructure || "dense".equals(factoryName));
        int mappedSteps = 0;
        try (JacobianMatrix<AcVariableType, AcEquationType> j = new JacobianMatrix<>(equationSystem, matrixFactory, true, naturalPairing, preserveStructure);
             JacobianMatrix<AcVariableType, AcEquationType> noReuse = new OracleJacobianMatrix<>(equationSystem, noReuseMatrixFactory)) {
            for (int step = 0; step < steps; step++) {
                int changeCount = random.nextInt(3); // 0 to 2 topology changes, none: values only
                for (int c = 0; c < changeCount; c++) {
                    topologyChanges.applyRandomChange();
                }

                // the topology is sometimes saved and its structure chosen as the reference one, before or after the
                // state vector is resized for the new structure (the solvers resize it at the start of their run),
                // then the state is perturbed
                boolean chooseReference = random.nextInt(8) == 0;
                boolean beforeStateResize = random.nextBoolean();
                if (chooseReference) {
                    topologyChanges.save();
                }
                if (chooseReference && beforeStateResize) {
                    j.useCurrentStructureAsReference();
                }
                AcStateVectorUtil.initStateVector(network, equationSystem, new UniformValueVoltageInitializer());
                double[] x = equationSystem.getStateVector().get().clone();
                for (int i = 0; i < x.length; i++) {
                    x[i] += (random.nextDouble() - 0.5) * 0.05;
                }
                equationSystem.getStateVector().set(x);
                if (chooseReference && !beforeStateResize) {
                    j.useCurrentStructureAsReference();
                }

                if (random.nextInt(6) == 0) {
                    continue; // changes accumulated until the next solve
                }
                // the order of the two Jacobian matrices must not matter
                int size = equationSystem.getIndex().getColumnCount();
                List<Object> expected;
                List<Object> actual;
                if (random.nextBoolean()) {
                    expected = solveAll(noReuse, size);
                    actual = solveAll(j, size);
                } else {
                    actual = solveAll(j, size);
                    expected = solveAll(noReuse, size);
                }
                String context = "step " + step;
                if (exact) {
                    assertSameOutcomes(expected, actual, context);
                } else {
                    // same exceptions, solutions as accurate for the matrix of the current structure (the oracle's one)
                    assertEquals(expected.stream().map(JacobianMatrixReuseFuzzTest::kind).toList(), actual.stream().map(JacobianMatrixReuseFuzzTest::kind).toList(), context);
                    if (actual.getFirst() instanceof double[]) {
                        Matrix logicalMatrix = noReuse.getMatrix();
                        double backwardError = maxBackwardError(logicalMatrix, actual, size);
                        double oracleBackwardError = maxBackwardError(logicalMatrix, expected, size);
                        assertTrue(backwardError <= Math.max(BACKWARD_ERROR_FACTOR * oracleBackwardError, BACKWARD_ERROR_FLOOR),
                                context + ": backward error " + backwardError + ", oracle " + oracleBackwardError);
                    }
                }
                // at most the current and the reference LU decompositions are alive
                assertTrue(matrixFactory.getDecompositions() - matrixFactory.getCloses() <= 2, "step " + step + ": LU decompositions alive");
                // (the matrix is updated by the solves, unless they failed)
                if (actual.stream().allMatch(double[].class::isInstance) && isMapped(j)) {
                    mappedSteps++;
                }
            }
            // structures with removed equations and variables have been mapped onto the reference one
            assertEquals(preserveStructure, mappedSteps > 0, "steps solved with a mapped structure");

            // the reference structure has been reused, values being re-factorized without pivot reuse
            assertTrue(matrixFactory.getDecompositions() < noReuseMatrixFactory.getDecompositions(), "full decompositions");
            assertTrue(matrixFactory.getUpdatesWithoutPivotReuse() > noReuseMatrixFactory.getUpdatesWithoutPivotReuse(), "updates without pivot reuse");
            if (preserveStructure) {
                // a mapped structure chosen as the reference is fully decomposed, also when its values only have to be
                // updated
                assertTrue(matrixFactory.getUpdatesWithPivotReuse() <= noReuseMatrixFactory.getUpdatesWithPivotReuse(), "updates with pivot reuse");
            } else {
                assertEquals(noReuseMatrixFactory.getUpdatesWithPivotReuse(), matrixFactory.getUpdatesWithPivotReuse(), "updates with pivot reuse");
            }
        }
        assertEquals(matrixFactory.getDecompositions(), matrixFactory.getCloses(), "LU decompositions released");
    }
}
