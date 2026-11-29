/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.equations;

import com.powsybl.iidm.network.test.EurostagTutorialExample1Factory;
import com.powsybl.math.matrix.DenseMatrix;
import com.powsybl.math.matrix.DenseMatrixFactory;
import com.powsybl.math.matrix.LUDecomposition;
import com.powsybl.math.matrix.MatrixException;
import com.powsybl.math.matrix.MatrixFactory;
import com.powsybl.math.matrix.SparseMatrixFactory;
import com.powsybl.openloadflow.ac.equations.AcEquationType;
import com.powsybl.openloadflow.ac.equations.AcVariableType;
import com.powsybl.openloadflow.network.FirstSlackBusSelector;
import com.powsybl.openloadflow.network.LfNetwork;
import com.powsybl.openloadflow.network.impl.Networks;
import com.powsybl.openloadflow.util.lu.CountingBlockLuMatrixFactory;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;

import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * A preserved Jacobian structure restored (the same equations and variables as the reference structure, after a
 * structure that lost some) keeps the pairing of the reference structure, whatever the activity of its terms, so that
 * it does not depend on the structures that preceded it: the same change of values and zeros (a term deactivated, as a
 * branch outage does) gets the same pairing and bitwise the same solutions whether it follows the reference structure
 * directly or a structure that lost a variable (a bus-losing contingency).
 * <p>
 * Three voltage variables, each its own block, the equation of bus 0 paired with v0 and the equations of buses 1 and 2
 * with (v1, v2), or (v2, v1) when crossed (a solver layout that is not the identity, so that solvers other than the
 * block LU solver get one too):
 * <pre>
 *     V target of bus 0:          v0
 *     Q balance of bus 1:         v0 + v1 + v2
 *     Q balance of bus 2:              v1 + 2 v2
 * </pre>
 * Deactivating the term of the variable paired with bus 1 in its balance removes the active entry of that pair: a
 * pairing computed again from the active terms would differ (bus 1 with the other variable).
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class JacobianMatrixRestoreOrderIndependenceTest {

    private EquationSystem<AcVariableType, AcEquationType> equationSystem;

    private Variable<AcVariableType> v0;
    private Variable<AcVariableType> v2;
    private Equation<AcVariableType, AcEquationType> target0;
    private Equation<AcVariableType, AcEquationType> q2;
    private EquationTerm<AcVariableType, AcEquationType> q1v0;
    private EquationTerm<AcVariableType, AcEquationType> q1Paired; // term of the variable paired with bus 1, in its balance
    private EquationTerm<AcVariableType, AcEquationType> q1Other; // term of the other variable, lost with bus 2

    private static final class TestJacobianMatrix extends JacobianMatrix<AcVariableType, AcEquationType> {

        private TestJacobianMatrix(EquationSystem<AcVariableType, AcEquationType> equationSystem, MatrixFactory matrixFactory) {
            super(equationSystem, matrixFactory, true, true, true);
        }

        @Override
        protected AcVariableType getPairedVariableType(AcEquationType equationType) {
            return switch (equationType) {
                case BUS_TARGET_V, BUS_TARGET_Q -> AcVariableType.BUS_V;
                default -> null;
            };
        }
    }

    private void createSystem(boolean crossed) {
        LfNetwork network = Networks.load(EurostagTutorialExample1Factory.create(), new FirstSlackBusSelector()).getFirst();
        equationSystem = new EquationSystem<>(AcEquationType.class, network);
        v0 = equationSystem.getVariable(0, AcVariableType.BUS_V);
        Variable<AcVariableType> v1 = equationSystem.getVariable(1, AcVariableType.BUS_V);
        v2 = equationSystem.getVariable(2, AcVariableType.BUS_V);
        target0 = equationSystem.createEquation(0, AcEquationType.BUS_TARGET_V).addTerm(v0.createTerm());
        q1v0 = v0.createTerm();
        EquationTerm<AcVariableType, AcEquationType> q1v1 = v1.createTerm();
        EquationTerm<AcVariableType, AcEquationType> q1v2 = v2.createTerm();
        equationSystem.createEquation(1, AcEquationType.BUS_TARGET_Q).addTerm(q1v0).addTerm(q1v1).addTerm(q1v2);
        q2 = equationSystem.createEquation(2, AcEquationType.BUS_TARGET_Q).addTerm(v1.createTerm()).addTerm(v2.<AcEquationType>createTerm().multiply(2));
        q1Paired = crossed ? q1v2 : q1v1;
        q1Other = crossed ? q1v1 : q1v2;
        int[] pairedBus = crossed ? new int[] {0, 2, 1} : new int[] {0, 1, 2};
        equationSystem.setVariablePairing(context -> {
            for (AcEquationType type : new AcEquationType[] {AcEquationType.BUS_TARGET_V, AcEquationType.BUS_TARGET_Q}) {
                for (int bus = 0; bus < 3; bus++) {
                    context.pair(type, bus, AcVariableType.BUS_V, pairedBus[bus]);
                }
            }
        });
        equationSystem.getStateVector().set(new double[] {1, 1, 1});
    }

    /** Dense model matrix of the current structure (columns are equations, rows variables), from the derivatives. */
    private DenseMatrix denseModelMatrix() {
        int n = equationSystem.getIndex().getColumnCount();
        DenseMatrix a = new DenseMatrix(n, n);
        for (SingleEquation<AcVariableType, AcEquationType> eq : equationSystem.getIndex().getSortedSingleEquationsToSolve()) {
            eq.der((variable, value, matrixElementIndex) -> {
                a.add(variable.getRow(), eq.getColumn(), value);
                return matrixElementIndex;
            });
        }
        return a;
    }

    /** Solution of {@code J^T x = b} for a fixed right-hand side, checked against a dense LU of the same matrix. */
    private double[] solve(JacobianMatrix<AcVariableType, AcEquationType> j) {
        int n = equationSystem.getIndex().getColumnCount();
        double[] x = new double[n];
        for (int i = 0; i < n; i++) {
            x[i] = 1 + i;
        }
        double[] expected = x.clone();
        j.solveTransposed(x);
        try (LUDecomposition dense = denseModelMatrix().decomposeLU()) {
            dense.solveTransposed(expected);
        }
        assertArrayEquals(expected, x, 1e-14);
        return x;
    }

    /** The model matrix given by the Jacobian matrix, checked against the one built from the derivatives. */
    private static void assertModelMatrix(DenseMatrix expected, JacobianMatrix<AcVariableType, AcEquationType> j) {
        DenseMatrix actual = j.getMatrix().toDense();
        assertEquals(expected.getRowCount(), actual.getRowCount());
        assertEquals(expected.getColumnCount(), actual.getColumnCount());
        for (int column = 0; column < expected.getColumnCount(); column++) {
            for (int row = 0; row < expected.getRowCount(); row++) {
                assertEquals(expected.get(row, column), actual.get(row, column), 0.0);
            }
        }
    }

    /** Loses v2 with bus 2 (equation and terms deactivated), then restores them. */
    private void loseBus2(JacobianMatrix<AcVariableType, AcEquationType> j) {
        q2.setActive(false);
        q1Other.setActive(false);
        solve(j);
        assertNull(j.getLayoutMismatch()); // mapped onto the reference structure
        q2.setActive(true);
        q1Other.setActive(true);
    }

    static Stream<Arguments> factories() {
        return Stream.of(
                Arguments.of("block LU", (Supplier<MatrixFactory>) CountingBlockLuMatrixFactory::new, false),
                Arguments.of("block LU, crossed", (Supplier<MatrixFactory>) CountingBlockLuMatrixFactory::new, true),
                Arguments.of("dense, crossed", (Supplier<MatrixFactory>) DenseMatrixFactory::new, true),
                Arguments.of("KLU, crossed", (Supplier<MatrixFactory>) SparseMatrixFactory::new, true));
    }

    private static void assertAnalyses(MatrixFactory factory, int expected) {
        if (factory instanceof CountingBlockLuMatrixFactory counting) {
            assertEquals(expected, counting.getAnalyses());
        }
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("factories")
    void testSameChangeAfterTheReferenceOrAfterABusLoss(String name, Supplier<MatrixFactory> factorySupplier, boolean crossed) {
        // after the reference structure: a change of values and zeros, the pairing of the reference is kept (a zero on
        // the pair of bus 1, which the solver handles)
        createSystem(crossed);
        MatrixFactory afterReference = factorySupplier.get();
        double[] xAfterReference;
        int[] columnPositions;
        int[] rowPositions;
        try (var j = new TestJacobianMatrix(equationSystem, afterReference)) {
            j.useCurrentStructureAsReference();
            solve(j);
            q1Paired.setActive(false);
            xAfterReference = solve(j);
            assertNull(j.getLayoutMismatch());
            JacobianSolverLayout layout = j.getSolverLayout();
            assertNotNull(layout);
            columnPositions = layout.getColumnPositions().clone();
            rowPositions = layout.getRowPositions().clone();
            assertAnalyses(afterReference, 1);
        }

        // after a structure that lost v2: the same items come back with the term inactive, and the structure restored
        // keeps the pairing and solver layout of the reference structure
        createSystem(crossed);
        MatrixFactory afterBusLoss = factorySupplier.get();
        double[] xAfterBusLoss;
        try (var j = new TestJacobianMatrix(equationSystem, afterBusLoss)) {
            j.useCurrentStructureAsReference();
            solve(j);
            JacobianSolverLayout referenceLayout = j.getSolverLayout();
            loseBus2(j);
            q1Paired.setActive(false);
            xAfterBusLoss = solve(j);
            assertEquals(JacobianMatrix.LayoutMismatch.SAME_ITEMS_AS_PAIRED_REFERENCE, j.getLayoutMismatch());
            assertSame(referenceLayout, j.getSolverLayout());
            assertArrayEquals(columnPositions, referenceLayout.getColumnPositions());
            assertArrayEquals(rowPositions, referenceLayout.getRowPositions());
            assertAnalyses(afterBusLoss, 1); // no new matrix, no full decomposition
        }
        // the same matrix in the same layout, factorized from the same reference: the same solutions, bitwise
        assertArrayEquals(xAfterReference, xAfterBusLoss);
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("factories")
    void testUpdatesAndModelMatrixAfterRestore(String name, Supplier<MatrixFactory> factorySupplier, boolean crossed) {
        createSystem(crossed);
        try (var j = new TestJacobianMatrix(equationSystem, factorySupplier.get())) {
            j.useCurrentStructureAsReference();
            solve(j);
            loseBus2(j);
            q1Paired.setActive(false);
            solve(j); // restored without recording entries
            // a change of values and zeros updates the values of the restored structure
            q1Paired.setActive(true);
            solve(j);
            // the model matrix, not built, is built on demand with the current values, then kept up to date
            assertModelMatrix(denseModelMatrix(), j);
            q1Paired.setActive(false);
            solve(j);
            assertModelMatrix(denseModelMatrix(), j);
        }
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("factories")
    void testModelMatrixOfTheReferenceRestored(String name, Supplier<MatrixFactory> factorySupplier, boolean crossed) {
        createSystem(crossed);
        try (var j = new TestJacobianMatrix(equationSystem, factorySupplier.get())) {
            j.useCurrentStructureAsReference();
            solve(j);
            assertModelMatrix(denseModelMatrix(), j); // the model matrix of the reference structure built
            loseBus2(j);
            q1Paired.setActive(false);
            solve(j);
            assertEquals(JacobianMatrix.LayoutMismatch.SAME_ITEMS_AS_PAIRED_REFERENCE, j.getLayoutMismatch());
            assertModelMatrix(denseModelMatrix(), j); // refilled with the values of the structure restored
        }
    }

    /**
     * A structure restored with a singular matrix (every term of the balance of bus 1 deactivated) fails as the
     * factorization of a change of values and zeros does, and the next update restores and factorizes it again.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("factories")
    void testSingularRestoredMatrix(String name, Supplier<MatrixFactory> factorySupplier, boolean crossed) {
        createSystem(crossed);
        try (var j = new TestJacobianMatrix(equationSystem, factorySupplier.get())) {
            j.useCurrentStructureAsReference();
            solve(j);
            loseBus2(j);
            q1v0.setActive(false);
            q1Paired.setActive(false);
            q1Other.setActive(false);
            assertThrows(MatrixException.class, () -> solve(j));
            assertEquals(JacobianMatrix.LayoutMismatch.SAME_ITEMS_AS_PAIRED_REFERENCE, j.getLayoutMismatch());
            q1v0.setActive(true);
            q1Paired.setActive(true);
            q1Other.setActive(true);
            solve(j);
            assertModelMatrix(denseModelMatrix(), j);
        }
    }

    /**
     * The same equations and variables as the reference structure, with one more derivative: of the balance of bus 2
     * with respect to v0 (after the last entry of the reference structure), or of the voltage target of bus 0 with
     * respect to v2 (an entry of the reference structure in another place: a different element at the same entry
     * number). Fewer entries with the same items cannot happen: deactivated terms keep their entries.
     */
    @ParameterizedTest(name = "extra derivative of bus {0}")
    @ValueSource(ints = {2, 0})
    void testSameItemsWithAnotherEntry(int bus) {
        createSystem(false);
        CountingBlockLuMatrixFactory factory = new CountingBlockLuMatrixFactory();
        try (var j = new TestJacobianMatrix(equationSystem, factory)) {
            j.useCurrentStructureAsReference();
            solve(j);
            JacobianSolverLayout referenceLayout = j.getSolverLayout();
            assertModelMatrix(denseModelMatrix(), j); // the model matrix of the reference structure built: also checked below
            q2.setActive(false);
            q1Other.setActive(false);
            solve(j);
            // the same equations and variables come back with one more derivative: not the reference structure, built
            // and decomposed as a new one
            EquationTerm<AcVariableType, AcEquationType> extra = bus == 2 ? v0.createTerm() : v2.<AcEquationType>createTerm().multiply(0.5);
            (bus == 2 ? q2 : target0).addTerm(extra);
            q2.setActive(true);
            q1Other.setActive(true);
            solve(j);
            assertEquals(JacobianMatrix.LayoutMismatch.SAME_ITEMS_AS_PAIRED_REFERENCE, j.getLayoutMismatch());
            assertNotSame(referenceLayout, j.getSolverLayout());
            assertEquals(2, factory.getAnalyses());
            assertModelMatrix(denseModelMatrix(), j);
            // the reference structure is kept, its matrices partially filled by the failed check: refilled when used
            // again (bus 2 lost again, its extra derivative with it: mapped onto the reference structure, solved accurately)
            if (bus == 2) {
                q2.setActive(false);
                q1Other.setActive(false);
                solve(j);
                assertNull(j.getLayoutMismatch());
                assertEquals(2, factory.getAnalyses());
            }
        }
    }
}
