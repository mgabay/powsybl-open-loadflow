/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.equations;

import com.powsybl.ieeecdf.converter.IeeeCdfNetworkFactory;
import com.powsybl.iidm.network.test.EurostagTutorialExample1Factory;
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
import org.junit.jupiter.params.provider.ValueSource;

import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Reuse of the matrix and LU decomposition of a reference structure by {@link JacobianMatrix} when the structure becomes
 * identical to it again. Solutions are compared exactly with the ones of a new Jacobian matrix built on the same state
 * (full decomposition): an update without pivot reuse of the reference LU decomposition must give the same result,
 * with dense LU (decomposed again from scratch) and with KLU (same symbolic analysis for the same structure).
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class JacobianMatrixReferenceStructureTest {

    private static Stream<Arguments> factoriesAndVectorization() {
        return Stream.of(
                Arguments.of("dense", false),
                Arguments.of("dense", true),
                Arguments.of("sparse", false),
                Arguments.of("sparse", true));
    }

    private static Supplier<MatrixFactory> factory(String name) {
        return "dense".equals(name) ? DenseMatrixFactory::new : SparseMatrixFactory::new;
    }

    private static double[] createRhs(int size) {
        double[] b = new double[size];
        for (int i = 0; i < size; i++) {
            b[i] = 1.0 + (i % 7) * 0.25 - (i % 3) * 0.5;
        }
        return b;
    }

    /**
     * Solves with the Jacobian matrix under test, and with a new Jacobian matrix on the same equation system and state,
     * whose LU decomposition is a full one, and checks that both solutions are identical (vector and matrix right-hand
     * sides, both directions).
     */
    private static <V extends Enum<V> & Quantity, E extends Enum<E> & Quantity> void assertSameAsFullDecomposition(
            JacobianMatrix<V, E> j, EquationSystem<V, E> equationSystem, MatrixFactory freshMatrixFactory) {
        int n = equationSystem.getIndex().getColumnCount();
        double[] expected = createRhs(n);
        double[] expectedTransposed = createRhs(n);
        DenseMatrix expectedMatrix = new DenseMatrix(n, 2);
        for (int i = 0; i < n; i++) {
            expectedMatrix.set(i, 0, expected[i]);
            expectedMatrix.set(i, 1, -expected[n - 1 - i]);
        }
        DenseMatrix actualMatrix = (DenseMatrix) expectedMatrix.copy(new DenseMatrixFactory());
        try (JacobianMatrix<V, E> fresh = new JacobianMatrix<>(equationSystem, freshMatrixFactory)) {
            fresh.solve(expected);
            fresh.solveTransposed(expectedTransposed);
            fresh.solveTransposed(expectedMatrix);
        }
        double[] actual = createRhs(n);
        double[] actualTransposed = createRhs(n);
        j.solve(actual);
        j.solveTransposed(actualTransposed);
        j.solveTransposed(actualMatrix);
        assertArrayEquals(expected, actual, 0);
        assertArrayEquals(expectedTransposed, actualTransposed, 0);
        for (int i = 0; i < n; i++) {
            assertEquals(expectedMatrix.get(i, 0), actualMatrix.get(i, 0), 0);
            assertEquals(expectedMatrix.get(i, 1), actualMatrix.get(i, 1), 0);
        }
    }

    /**
     * IEEE 14: the outage of L7-8-1 loses bus 8 (a voltage controlled bus), which removes its equations and variables.
     * The restoration gives back the base structure, also with an outage of the meshed line L1-2-1 that only changes
     * values.
     */
    @ParameterizedTest(name = "{0} vectorized={1}")
    @MethodSource("factoriesAndVectorization")
    void testBusLossRestoreAndBranchOutage(String factoryName, boolean vectorized) {
        LfNetwork network = Networks.load(IeeeCdfNetworkFactory.create14(), new FirstSlackBusSelector()).getFirst();
        EquationSystem<AcVariableType, AcEquationType> equationSystem = vectorized
                ? new AcVectorizedEquationSystemCreator(network).create()
                : new AcEquationSystemCreator(network).create();
        AcStateVectorUtil.initStateVector(network, equationSystem, new UniformValueVoltageInitializer());
        LfBranch line78 = network.getBranchById("L7-8-1");
        LfBus bus8 = line78.getBus2();
        LfBranch line12 = network.getBranchById("L1-2-1");
        CountingMatrixFactory matrixFactory = new CountingMatrixFactory(factory(factoryName).get());

        try (JacobianMatrix<AcVariableType, AcEquationType> j = new JacobianMatrix<>(equationSystem, matrixFactory)) {
            assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
            matrixFactory.assertCounts(1, 0, 0);
            Matrix baseMatrix = j.getMatrix();
            int baseSize = equationSystem.getIndex().getColumnCount();

            for (int k = 0; k < 3; k++) {
                // bus loss: a new structure, fully decomposed
                line78.setDisabled(true);
                bus8.setDisabled(true);
                assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
                assertEquals(baseSize - 2, equationSystem.getIndex().getColumnCount());
                assertNotSame(baseMatrix, j.getMatrix());
                matrixFactory.assertCounts(2 + k, 2 * k, k);

                // restoration and outage of a meshed line: back to the base structure, reused
                line78.setDisabled(false);
                bus8.setDisabled(false);
                line12.setDisabled(true);
                assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
                assertSame(baseMatrix, j.getMatrix());
                matrixFactory.assertCounts(2 + k, 2 * k + 1, k);

                // a Newton-Raphson iteration on the same structure
                j.onStateUpdate();
                assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
                matrixFactory.assertCounts(2 + k, 2 * k + 1, k + 1);

                // the line is back: values and zeros change
                line12.setDisabled(false);
                assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
                matrixFactory.assertCounts(2 + k, 2 * k + 2, k + 1);
            }
            // the LU decompositions of the bus loss structures have been released, not the reference one
            assertEquals(3, matrixFactory.getCloses());
        }
        assertEquals(4, matrixFactory.getCloses());
    }

    /**
     * Two structures with the same dimension and the same number of non zero elements but different patterns: no reuse.
     */
    @ParameterizedTest
    @ValueSource(strings = {"dense", "sparse"})
    void testSameSizeDifferentPattern(String factoryName) {
        LfNetwork network = Networks.load(EurostagTutorialExample1Factory.create(), new FirstSlackBusSelector()).getFirst();
        EquationSystem<AcVariableType, AcEquationType> equationSystem = new EquationSystem<>(AcEquationType.class, network);
        Variable<AcVariableType> v0 = equationSystem.getVariable(0, AcVariableType.BUS_V);
        Variable<AcVariableType> v1 = equationSystem.getVariable(1, AcVariableType.BUS_V);
        // structure A: columns {v0, v1} and {v1}
        var a0 = equationSystem.createEquation(0, AcEquationType.BUS_TARGET_V).addTerm(v0.createTerm()).addTerm(v1.createTerm());
        var a1 = equationSystem.createEquation(1, AcEquationType.BUS_TARGET_V).addTerm(v1.<AcEquationType>createTerm().multiply(2));
        // structure B: columns {v0} and {v0, v1}
        var b0 = equationSystem.createEquation(0, AcEquationType.BUS_TARGET_Q).addTerm(v0.<AcEquationType>createTerm().multiply(3));
        var b1 = equationSystem.createEquation(1, AcEquationType.BUS_TARGET_Q).addTerm(v0.createTerm()).addTerm(v1.<AcEquationType>createTerm().multiply(4));
        b0.setActive(false);
        b1.setActive(false);
        CountingMatrixFactory matrixFactory = new CountingMatrixFactory(factory(factoryName).get());

        try (JacobianMatrix<AcVariableType, AcEquationType> j = new JacobianMatrix<>(equationSystem, matrixFactory)) {
            assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
            matrixFactory.assertCounts(1, 0, 0);
            Matrix matrixA = j.getMatrix();
            a0.setActive(false);
            a1.setActive(false);
            b0.setActive(true);
            b1.setActive(true);
            assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
            matrixFactory.assertCounts(2, 0, 0);
            assertNotSame(matrixA, j.getMatrix());
            a0.setActive(true);
            a1.setActive(true);
            b0.setActive(false);
            b1.setActive(false);
            assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
            matrixFactory.assertCounts(2, 1, 0);
            assertSame(matrixA, j.getMatrix());
        }
    }

    /**
     * A failed update of the reference LU decomposition when switching back to it (singular matrix) is thrown, and the
     * next update goes through the same path again: update without pivot reuse, never with pivot reuse or a full
     * decomposition.
     */
    @ParameterizedTest
    @ValueSource(strings = {"dense", "sparse"})
    void testFailedUpdateRecovery(String factoryName) {
        LfNetwork network = Networks.load(EurostagTutorialExample1Factory.create(), new FirstSlackBusSelector()).getFirst();
        EquationSystem<AcVariableType, AcEquationType> equationSystem = new EquationSystem<>(AcEquationType.class, network);
        Variable<AcVariableType> v0 = equationSystem.getVariable(0, AcVariableType.BUS_V);
        Variable<AcVariableType> v1 = equationSystem.getVariable(1, AcVariableType.BUS_V);
        // v0 - v0 = 0 when the second term is active: singular matrix with the same structure
        SingleEquationTerm<AcVariableType, AcEquationType> cancellingTerm = v0.<AcEquationType>createTerm().minus();
        equationSystem.createEquation(0, AcEquationType.BUS_TARGET_V).addTerm(v0.createTerm()).addTerm(cancellingTerm);
        cancellingTerm.setActive(false);
        var other = equationSystem.createEquation(1, AcEquationType.BUS_TARGET_V).addTerm(v1.createTerm());
        other.setActive(false);
        CountingMatrixFactory matrixFactory = new CountingMatrixFactory(factory(factoryName).get());

        try (JacobianMatrix<AcVariableType, AcEquationType> j = new JacobianMatrix<>(equationSystem, matrixFactory)) {
            j.solve(new double[] {2});
            matrixFactory.assertCounts(1, 0, 0);
            other.setActive(true);
            j.solve(new double[] {2, 3});
            matrixFactory.assertCounts(2, 0, 0);

            // back to the reference structure with singular values: KLU fails at the update, dense LU at the solve
            boolean failsAtUpdate = "sparse".equals(factoryName);
            other.setActive(false);
            cancellingTerm.setActive(true);
            assertThrows(MatrixException.class, () -> j.solve(new double[] {2}));
            matrixFactory.assertCounts(2, 1, 0);
            assertThrows(MatrixException.class, () -> j.solve(new double[] {2}));
            matrixFactory.assertCounts(2, failsAtUpdate ? 2 : 1, 0);

            // non singular values again
            cancellingTerm.setActive(false);
            double[] x = {2};
            j.solve(x);
            assertEquals(2, x[0], 0);
            matrixFactory.assertCounts(2, failsAtUpdate ? 3 : 2, 0);
        }
    }

    /**
     * The reference structure is the first one built, unless the current one is explicitly chosen.
     */
    @ParameterizedTest
    @ValueSource(strings = {"dense", "sparse"})
    void testUseCurrentStructureAsReference(String factoryName) {
        LfNetwork network = Networks.load(IeeeCdfNetworkFactory.create14(), new FirstSlackBusSelector()).getFirst();
        EquationSystem<AcVariableType, AcEquationType> equationSystem = new AcEquationSystemCreator(network).create();
        AcStateVectorUtil.initStateVector(network, equationSystem, new UniformValueVoltageInitializer());
        LfBranch line78 = network.getBranchById("L7-8-1");
        LfBus bus8 = line78.getBus2();
        CountingMatrixFactory matrixFactory = new CountingMatrixFactory(factory(factoryName).get());

        try (JacobianMatrix<AcVariableType, AcEquationType> j = new JacobianMatrix<>(equationSystem, matrixFactory)) {
            j.useCurrentStructureAsReference(); // nothing built yet: no effect
            assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
            matrixFactory.assertCounts(1, 0, 0);

            // the bus loss structure becomes the reference, the base one is released
            line78.setDisabled(true);
            bus8.setDisabled(true);
            assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
            Matrix busLossMatrix = j.getMatrix();
            j.useCurrentStructureAsReference();
            assertEquals(1, matrixFactory.getCloses());
            j.useCurrentStructureAsReference(); // already the reference: no effect
            assertEquals(1, matrixFactory.getCloses());
            matrixFactory.assertCounts(2, 0, 0);

            line78.setDisabled(false);
            bus8.setDisabled(false);
            assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
            matrixFactory.assertCounts(3, 0, 0);
            line78.setDisabled(true);
            bus8.setDisabled(true);
            assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
            matrixFactory.assertCounts(3, 1, 0);
            assertSame(busLossMatrix, j.getMatrix());

            // chosen while the structure is invalid, identical to the reference one: reused at the next update
            line78.setDisabled(false);
            bus8.setDisabled(false);
            assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
            matrixFactory.assertCounts(4, 1, 0);
            line78.setDisabled(true);
            bus8.setDisabled(true);
            j.useCurrentStructureAsReference();
            assertSame(busLossMatrix, j.getMatrix());
            matrixFactory.assertCounts(4, 2, 0);
            assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
            matrixFactory.assertCounts(4, 2, 0);

            // chosen while the structure is invalid, different from the reference one: built and decomposed at the
            // next solve, which releases the previous reference
            line78.setDisabled(false);
            bus8.setDisabled(false);
            int closes = matrixFactory.getCloses();
            j.useCurrentStructureAsReference();
            assertEquals(closes, matrixFactory.getCloses());
            matrixFactory.assertCounts(4, 2, 0);
            assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
            matrixFactory.assertCounts(5, 2, 0);
            assertEquals(closes + 1, matrixFactory.getCloses());
            Matrix baseMatrix = j.getMatrix();
            line78.setDisabled(true);
            bus8.setDisabled(true);
            assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
            line78.setDisabled(false);
            bus8.setDisabled(false);
            assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
            matrixFactory.assertCounts(6, 3, 0);
            assertSame(baseMatrix, j.getMatrix());
        }
        assertEquals(matrixFactory.getDecompositions(), matrixFactory.getCloses());
    }

    /**
     * The reference structure can be chosen right after a restoration of the network state, while the structure is
     * invalid and the state vector has not been resized for the restored structure yet (solvers resize it at the start
     * of their next run): the derivatives must not be evaluated before the next update, and the structure built at
     * that update becomes the reference one.
     */
    @ParameterizedTest
    @ValueSource(strings = {"dense", "sparse"})
    void testUseCurrentStructureAsReferenceBeforeStateVectorResize(String factoryName) {
        LfNetwork network = Networks.load(IeeeCdfNetworkFactory.create14(), new FirstSlackBusSelector()).getFirst();
        EquationSystem<AcVariableType, AcEquationType> equationSystem = new AcEquationSystemCreator(network).create();
        AcStateVectorUtil.initStateVector(network, equationSystem, new UniformValueVoltageInitializer());
        LfBranch line78 = network.getBranchById("L7-8-1");
        LfBus bus8 = line78.getBus2();
        CountingMatrixFactory matrixFactory = new CountingMatrixFactory(factory(factoryName).get());

        try (JacobianMatrix<AcVariableType, AcEquationType> j = new JacobianMatrix<>(equationSystem, matrixFactory)) {
            assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
            int baseSize = equationSystem.getIndex().getColumnCount();
            line78.setDisabled(true);
            bus8.setDisabled(true);
            AcStateVectorUtil.initStateVector(network, equationSystem, new UniformValueVoltageInitializer());
            assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
            matrixFactory.assertCounts(2, 0, 0);

            // restoration: the structure grows back to the base one, identical to the reference one
            line78.setDisabled(false);
            bus8.setDisabled(false);
            assertEquals(baseSize - 2, equationSystem.getStateVector().get().length);
            int closes = matrixFactory.getCloses();
            j.useCurrentStructureAsReference();
            matrixFactory.assertCounts(2, 0, 0);
            assertEquals(closes, matrixFactory.getCloses());
            AcStateVectorUtil.initStateVector(network, equationSystem, new UniformValueVoltageInitializer());
            assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
            matrixFactory.assertCounts(2, 1, 0);
            Matrix baseMatrix = j.getMatrix();

            // bus loss chosen as reference before the state vector is resized: the base reference is released at the
            // next update only
            line78.setDisabled(true);
            bus8.setDisabled(true);
            closes = matrixFactory.getCloses();
            j.useCurrentStructureAsReference();
            assertEquals(closes, matrixFactory.getCloses());
            AcStateVectorUtil.initStateVector(network, equationSystem, new UniformValueVoltageInitializer());
            assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
            matrixFactory.assertCounts(3, 1, 0);
            assertEquals(closes + 1, matrixFactory.getCloses());
            Matrix busLossMatrix = j.getMatrix();

            // the base structure is not reused anymore, the bus loss one is
            line78.setDisabled(false);
            bus8.setDisabled(false);
            AcStateVectorUtil.initStateVector(network, equationSystem, new UniformValueVoltageInitializer());
            assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
            matrixFactory.assertCounts(4, 1, 0);
            assertNotSame(baseMatrix, j.getMatrix());
            line78.setDisabled(true);
            bus8.setDisabled(true);
            AcStateVectorUtil.initStateVector(network, equationSystem, new UniformValueVoltageInitializer());
            assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
            matrixFactory.assertCounts(4, 2, 0);
            assertSame(busLossMatrix, j.getMatrix());
        }
        assertEquals(matrixFactory.getDecompositions(), matrixFactory.getCloses());
    }

    /**
     * A subclass building its own matrix (like the fast decoupled Jacobian matrices) does not record its structure:
     * nothing is reused nor retained.
     */
    @ParameterizedTest
    @ValueSource(strings = {"dense", "sparse"})
    void testSubclassBuildingItsOwnMatrix(String factoryName) {
        LfNetwork network = Networks.load(EurostagTutorialExample1Factory.create(), new FirstSlackBusSelector()).getFirst();
        EquationSystem<AcVariableType, AcEquationType> equationSystem = new EquationSystem<>(AcEquationType.class, network);
        equationSystem.createEquation(0, AcEquationType.BUS_TARGET_V).addTerm(equationSystem.getVariable(0, AcVariableType.BUS_V).createTerm());
        var other = equationSystem.createEquation(1, AcEquationType.BUS_TARGET_V)
                .addTerm(equationSystem.getVariable(1, AcVariableType.BUS_V).createTerm());
        other.setActive(false);
        CountingMatrixFactory matrixFactory = new CountingMatrixFactory(factory(factoryName).get());

        try (JacobianMatrix<AcVariableType, AcEquationType> j = new JacobianMatrix<>(equationSystem, matrixFactory) {
            @Override
            protected void initDer() {
                int n = equationSystem.getIndex().getColumnCount();
                matrix = matrixFactory.create(n, n, n);
                for (SingleEquation<AcVariableType, AcEquationType> eq : equationSystem.getIndex().getSortedSingleEquationsToSolve()) {
                    eq.der((variable, value, matrixElementIndex) -> matrix.addAndGetIndex(variable.getRow(), eq.getColumn(), value));
                }
            }
        }) {
            j.solve(new double[] {1});
            j.useCurrentStructureAsReference();
            other.setActive(true);
            j.solve(new double[] {1, 1});
            other.setActive(false);
            j.solve(new double[] {1});
            matrixFactory.assertCounts(3, 0, 0);
            assertEquals(2, matrixFactory.getCloses());
        }
        assertEquals(3, matrixFactory.getCloses());
    }
}
