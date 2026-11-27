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
import java.util.Deque;
import java.util.HashSet;
import java.util.Iterator;
import java.util.List;
import java.util.Random;
import java.util.Set;
import java.util.function.Consumer;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Random sequences of changes of an AC equation system (branch outages, bus losses, PV/PQ switching, saves and
 * restorations of the topology, choices of the reference structure, state updates, changes accumulated between
 * solves): a {@link JacobianMatrix} reusing the matrix and LU decomposition of its reference structure must solve like
 * a Jacobian matrix that never reuses them.
 * <p>
 * The oracle is a Jacobian matrix listening to the same equation system that builds a new matrix and LU decomposition
 * at each structure change, as before reference structure reuse existed. Both go through the same sequence of value
 * updates, so that their LU decompositions are computed the same way: a Jacobian matrix built from scratch at each step
 * would not be a valid oracle, since an update reusing the pivots chosen for previous values does not give the same
 * rounding errors as a full decomposition.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class JacobianMatrixReuseFuzzTest {

    /**
     * Reusing the reference LU decomposition gives exactly the same solutions as a full decomposition: values are
     * re-factorized from scratch and the symbolic analysis of a sparse LU only depends on the structure.
     */
    private static final double SOLUTION_TOLERANCE = 0;

    /**
     * Jacobian matrix building its own matrix, so that no structure is recorded and nothing is reused. Same matrix
     * construction as {@link JacobianMatrix#initDer()}, so that both matrices are identical.
     */
    private static final class NoReuseJacobianMatrix extends JacobianMatrix<AcVariableType, AcEquationType> {

        private NoReuseJacobianMatrix(EquationSystem<AcVariableType, AcEquationType> equationSystem, MatrixFactory matrixFactory) {
            super(equationSystem, matrixFactory);
        }

        @Override
        protected void initDer() {
            int rowCount = equationSystem.getIndex().getRowCount();
            int columnCount = equationSystem.getIndex().getColumnCount();
            matrix = matrixFactory.create(rowCount, columnCount, rowCount * 3);
            // filled in the column order, as required by sparse matrices
            Iterator<SingleEquation<AcVariableType, AcEquationType>> itEquation = equationSystem.getIndex().getSortedSingleEquationsToSolve().iterator();
            Iterator<EquationArray<AcVariableType, AcEquationType>> itEquationArray = equationSystem.getIndex().getSortedEquationArraysToSolve().iterator();
            SingleEquation<AcVariableType, AcEquationType> eq = itEquation.hasNext() ? itEquation.next() : null;
            EquationArray<AcVariableType, AcEquationType> eqArray = itEquationArray.hasNext() ? itEquationArray.next() : null;
            int index = 0;
            while (eq != null || eqArray != null) {
                while (eq != null && index == eq.getColumn()) {
                    int column = index;
                    eq.der((variable, value, matrixElementIndex) -> matrix.addAndGetIndex(variable.getRow(), column, value));
                    index++;
                    eq = itEquation.hasNext() ? itEquation.next() : null;
                }
                while (eqArray != null && index == eqArray.getFirstColumn()) {
                    eqArray.der((column, row, value, matrixElementIndex) -> matrix.addAndGetIndex(row, column, value));
                    index += eqArray.getLength();
                    eqArray = itEquationArray.hasNext() ? itEquationArray.next() : null;
                }
            }
        }
    }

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
     * Matrices built by the test matrix factories are Mockito spies, whose calls are slow: the number of steps on the
     * larger network is limited to keep the test fast.
     */
    private static Stream<Arguments> cases() {
        return Stream.of(
                Arguments.of(14, "dense", false, 150),
                Arguments.of(14, "sparse", false, 150),
                Arguments.of(118, "sparse", true, 75));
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

    private static double[] solveMatrix(Consumer<DenseMatrix> solver, int size) {
        double[] b = createRhs(size);
        DenseMatrix m = new DenseMatrix(size, 2);
        for (int i = 0; i < size; i++) {
            m.set(i, 0, b[i]);
            m.set(i, 1, -b[size - 1 - i]);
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
     * Checks that outcomes are the same: same exceptions, solutions equal within a tolerance relative to the magnitude
     * of the expected value (at least 1), exactly equal if the tolerance is 0.
     */
    private static void assertSameOutcomes(List<Object> expected, List<Object> actual, double relativeTolerance, String context) {
        for (int k = 0; k < expected.size(); k++) {
            String what = context + ", solve " + k;
            if (expected.get(k) instanceof double[] expectedSolution) {
                assertInstanceOf(double[].class, actual.get(k), what);
                double[] actualSolution = (double[]) actual.get(k);
                for (int i = 0; i < expectedSolution.length; i++) {
                    // NaN equals NaN
                    assertEquals(expectedSolution[i], actualSolution[i], relativeTolerance * Math.max(1, Math.abs(expectedSolution[i])), what);
                }
            } else {
                assertEquals(expected.get(k), actual.get(k), what);
            }
        }
    }

    @ParameterizedTest(name = "ieee{0} {1} vectorized={2} steps={3}")
    @MethodSource("cases")
    void testRandomChanges(int busCount, String factoryName, boolean vectorized, int steps) {
        Supplier<MatrixFactory> factory = "dense".equals(factoryName) ? DenseMatrixFactory::new : SparseMatrixFactory::new;
        LfNetwork network = Networks.load(createNetwork(busCount), new FirstSlackBusSelector()).getFirst();
        EquationSystem<AcVariableType, AcEquationType> equationSystem = vectorized
                ? new AcVectorizedEquationSystemCreator(network).create()
                : new AcEquationSystemCreator(network).create();
        AcStateVectorUtil.initStateVector(network, equationSystem, new UniformValueVoltageInitializer());
        Random random = new Random(1);
        TopologyChanges topologyChanges = new TopologyChanges(network, random);
        CountingMatrixFactory matrixFactory = new CountingMatrixFactory(factory.get());
        CountingMatrixFactory noReuseMatrixFactory = new CountingMatrixFactory(factory.get());

        try (JacobianMatrix<AcVariableType, AcEquationType> j = new JacobianMatrix<>(equationSystem, matrixFactory);
             JacobianMatrix<AcVariableType, AcEquationType> noReuse = new NoReuseJacobianMatrix(equationSystem, noReuseMatrixFactory)) {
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
                assertSameOutcomes(expected, actual, SOLUTION_TOLERANCE, "step " + step);
                // at most the current and the reference LU decompositions are alive
                assertTrue(matrixFactory.getDecompositions() - matrixFactory.getCloses() <= 2, "step " + step + ": LU decompositions alive");
            }

            // the reference structure has been reused, values being re-factorized without pivot reuse
            assertTrue(matrixFactory.getDecompositions() < noReuseMatrixFactory.getDecompositions(), "full decompositions");
            assertTrue(matrixFactory.getUpdatesWithoutPivotReuse() > noReuseMatrixFactory.getUpdatesWithoutPivotReuse(), "updates without pivot reuse");
            assertEquals(noReuseMatrixFactory.getUpdatesWithPivotReuse(), matrixFactory.getUpdatesWithPivotReuse(), "updates with pivot reuse");
        }
        assertEquals(matrixFactory.getDecompositions(), matrixFactory.getCloses(), "LU decompositions released");
    }
}
