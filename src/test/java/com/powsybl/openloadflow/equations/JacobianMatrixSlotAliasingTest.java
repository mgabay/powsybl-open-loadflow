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
import com.powsybl.openloadflow.lu.LuCounters;
import com.powsybl.openloadflow.network.FirstSlackBusSelector;
import com.powsybl.openloadflow.network.LfNetwork;
import com.powsybl.openloadflow.network.impl.Networks;
import com.powsybl.openloadflow.test.CountingMatrixFactory;
import com.powsybl.openloadflow.util.lu.CountingBlockLuMatrixFactory;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Equations taking the place of others in the reference structure (C3) with a structured LU decomposition (block LU):
 * an equation absent from the reference structure takes the column (slot) of the reference equation paired with the
 * same variable when that equation has left the structure, and the structure is solved with the symbolic analysis of
 * the reference structure. Small handmade systems of three voltage variables, each one its own block, whose equations
 * are sums of the variables: the reference structure is
 * <pre>
 *     V target of bus 0:          v0
 *     Q balance of bus 1:         v0 + v1 + v2
 *     Q balance of bus 2:                   2 v2
 * </pre>
 * so that the factors couple v0 and v1, v1 and v2, but not v0 and v2.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class JacobianMatrixSlotAliasingTest {

    /**
     * Relative tolerance on solutions compared with a dense LU of the same 3x3 or 2x2 system (condition numbers below
     * 20): a few ulps.
     */
    private static final double TOLERANCE = 1e-14;

    private LfNetwork network;

    private EquationSystem<AcVariableType, AcEquationType> equationSystem;

    private Variable<AcVariableType> v0;
    private Variable<AcVariableType> v1;
    private Variable<AcVariableType> v2;

    private Equation<AcVariableType, AcEquationType> vTarget0;
    private Equation<AcVariableType, AcEquationType> q2;
    private EquationTerm<AcVariableType, AcEquationType> q1v0;
    private EquationTerm<AcVariableType, AcEquationType> q1v2;

    /**
     * Jacobian matrix pairing the voltage target, reactive power balance and reactive power distribution of a bus
     * with its voltage, as the AC Jacobian matrix does.
     */
    private static final class TestJacobianMatrix extends JacobianMatrix<AcVariableType, AcEquationType> {

        private TestJacobianMatrix(EquationSystem<AcVariableType, AcEquationType> equationSystem, MatrixFactory matrixFactory) {
            this(equationSystem, matrixFactory, true);
        }

        private TestJacobianMatrix(EquationSystem<AcVariableType, AcEquationType> equationSystem, MatrixFactory matrixFactory, boolean naturalPairing) {
            super(equationSystem, matrixFactory, true, naturalPairing, true);
        }

        @Override
        protected AcVariableType getPairedVariableType(AcEquationType equationType) {
            return switch (equationType) {
                case BUS_TARGET_V, BUS_TARGET_Q -> AcVariableType.BUS_V;
                default -> null;
            };
        }

        @Override
        protected AcVariableType getSlotVariableType(AcEquationType equationType) {
            return equationType == AcEquationType.DISTR_Q ? AcVariableType.BUS_V : getPairedVariableType(equationType);
        }
    }

    @BeforeEach
    void setUp() {
        network = Networks.load(EurostagTutorialExample1Factory.create(), new FirstSlackBusSelector()).getFirst();
        equationSystem = new EquationSystem<>(AcEquationType.class, network);
        v0 = equationSystem.getVariable(0, AcVariableType.BUS_V);
        v1 = equationSystem.getVariable(1, AcVariableType.BUS_V);
        v2 = equationSystem.getVariable(2, AcVariableType.BUS_V);
        vTarget0 = equationSystem.createEquation(0, AcEquationType.BUS_TARGET_V).addTerm(v0.createTerm());
        q1v0 = v0.createTerm();
        q1v2 = v2.createTerm();
        equationSystem.createEquation(1, AcEquationType.BUS_TARGET_Q).addTerm(q1v0).addTerm(v1.createTerm()).addTerm(q1v2);
        q2 = equationSystem.createEquation(2, AcEquationType.BUS_TARGET_Q).addTerm(v2.<AcEquationType>createTerm().multiply(2));
        // natural pairing: each equation with the voltage of its bus (each variable its own block)
        equationSystem.setVariablePairing(context -> {
            for (AcEquationType type : new AcEquationType[] {AcEquationType.BUS_TARGET_V, AcEquationType.BUS_TARGET_Q, AcEquationType.DISTR_Q}) {
                for (int bus = 0; bus < 3; bus++) {
                    context.pair(type, bus, AcVariableType.BUS_V, bus);
                }
            }
        });
        equationSystem.getStateVector().set(new double[] {1, 1, 1});
    }

    private Equation<AcVariableType, AcEquationType> createInactive(int bus, AcEquationType type, Variable<AcVariableType> variable, double coefficient,
                                                                    Variable<AcVariableType> other) {
        Equation<AcVariableType, AcEquationType> equation = equationSystem.createEquation(bus, type)
                .addTerm(variable.<AcEquationType>createTerm().multiply(coefficient));
        if (other != null) {
            equation.addTerm(other.createTerm());
        }
        equation.setActive(false);
        return equation;
    }

    /**
     * Dense model matrix of the current structure (columns are equations, rows variables), built from the derivatives
     * without changing the element indexes the equations keep for the Jacobian matrix under test.
     */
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

    /**
     * Solves with the Jacobian matrix under test and with a dense LU of the model matrix of the current structure, both
     * orientations, vector and matrix right-hand sides.
     */
    private void assertSolves(JacobianMatrix<AcVariableType, AcEquationType> j) {
        int n = equationSystem.getIndex().getColumnCount();
        try (LUDecomposition dense = denseModelMatrix().decomposeLU()) {
            for (boolean transposed : new boolean[] {false, true}) {
                double[] expected = new double[n];
                for (int i = 0; i < n; i++) {
                    expected[i] = 1 + 0.5 * i;
                }
                double[] actual = expected.clone();
                if (transposed) {
                    dense.solveTransposed(expected);
                    j.solveTransposed(actual);
                } else {
                    dense.solve(expected);
                    j.solve(actual);
                }
                assertArrayEquals(expected, actual, TOLERANCE * 10);
            }
            DenseMatrix b = new DenseMatrix(n, 2);
            for (int i = 0; i < n; i++) {
                b.set(i, 0, i + 1);
                b.set(i, 1, -1);
            }
            DenseMatrix expected = (DenseMatrix) b.copy(new DenseMatrixFactory());
            dense.solveTransposed(expected);
            j.solveTransposed(b);
            for (int i = 0; i < n; i++) {
                assertEquals(expected.get(i, 0), b.get(i, 0), TOLERANCE * 10);
                assertEquals(expected.get(i, 1), b.get(i, 1), TOLERANCE * 10);
            }
        }
    }

    /**
     * PV to PQ: the reactive power balance of bus 0 (3 v0 + v1) takes the column of its voltage target, its derivative
     * with respect to v1 being in the factors (coupling of v0 and v1): no new analysis. Back to PV: the reference
     * matrix is factorized again by the same decomposition. Then PV to PQ together with the loss of v2 (a dead column
     * and row paired by a unit pivot).
     */
    @Test
    void testEquationTakingTheSlotOfAnother() {
        var q0 = createInactive(0, AcEquationType.BUS_TARGET_Q, v0, 3, v1);
        CountingBlockLuMatrixFactory matrixFactory = new CountingBlockLuMatrixFactory();
        try (var j = new TestJacobianMatrix(equationSystem, matrixFactory)) {
            assertSolves(j);
            assertEquals(1, matrixFactory.getAnalyses());

            vTarget0.setActive(false);
            q0.setActive(true);
            assertSolves(j);
            assertNull(j.getLayoutMismatch());
            assertEquals(1, matrixFactory.getAnalyses());
            assertThrows(IllegalStateException.class, j::getMatrix); // mapped onto the reference structure

            // Newton iteration on the same structure: values updated in the matrix of the mapped structure
            equationSystem.getStateVector().set(new double[] {1.5, 0.5, 2});
            j.onStateUpdate();
            assertSolves(j);

            vTarget0.setActive(true);
            q0.setActive(false);
            assertSolves(j);
            assertEquals(1, matrixFactory.getAnalyses());

            vTarget0.setActive(false);
            q0.setActive(true);
            q2.setActive(false);
            q1v2.setActive(false);
            assertEquals(2, equationSystem.getIndex().getColumnCount());
            assertSolves(j);
            assertNull(j.getLayoutMismatch());
            assertEquals(1, matrixFactory.getAnalyses());

            // the current structure as the reference: kept as it is with a structured decomposition, no new analysis
            j.useCurrentStructureAsReference();
            assertSolves(j);
            assertEquals(1, matrixFactory.getAnalyses());
        }
    }

    /**
     * Reference factorization (design decision D52), requested before any decomposition (the first factorization is
     * the reference) then on a structure mapped with an equation in the slot of another. A change of values and zeros
     * (a term deactivated) is factorized relative to the reference. A mapped structure whose entries are outside the
     * matrix of the reference (the voltage target of bus 0 back, a reference matrix without its derivative with respect
     * to v1 for the equation of bus 0, is a subset; the base structure captured first is not) gets a matrix of its own,
     * factorized in full; one whose entries are in it (v2 lost) reuses it and is factorized relative to the reference.
     */
    @Test
    void testReferenceFactorization() {
        var q0 = createInactive(0, AcEquationType.BUS_TARGET_Q, v0, 3, v1);
        CountingBlockLuMatrixFactory matrixFactory = new CountingBlockLuMatrixFactory();
        try (var j = new TestJacobianMatrix(equationSystem, matrixFactory)) {
            j.useCurrentStructureAsReference(); // nothing built yet: the first factorization is the reference
            assertSolves(j);
            assertEquals(1, matrixFactory.sumCounters(LuCounters::getReferenceFactorizations));

            vTarget0.setActive(false);
            q0.setActive(true); // a derivative outside the matrix of the reference: a matrix of its own
            assertSolves(j);
            assertEquals(0, partialRequests(matrixFactory));
            vTarget0.setActive(true);
            q0.setActive(false); // the reference structure again
            assertSolves(j);
            assertEquals(1, partialRequests(matrixFactory));

            vTarget0.setActive(false);
            q0.setActive(true);
            assertSolves(j);
            j.useCurrentStructureAsReference();
            assertEquals(2, matrixFactory.sumCounters(LuCounters::getReferenceFactorizations));
            assertEquals(1, partialRequests(matrixFactory));

            q1v2.setActive(false); // values and zeros
            assertSolves(j);
            assertEquals(2, partialRequests(matrixFactory));
            q1v2.setActive(true);
            assertSolves(j);
            assertEquals(3, partialRequests(matrixFactory));

            q2.setActive(false);
            q1v2.setActive(false); // v2 lost: entries in the matrix of the reference, with a unit pivot
            assertSolves(j);
            assertEquals(4, partialRequests(matrixFactory));

            q2.setActive(true);
            q1v2.setActive(true); // the structure of the reference again
            assertSolves(j);
            assertEquals(5, partialRequests(matrixFactory));
            assertEquals(1, matrixFactory.getAnalyses());
        }
    }

    /**
     * The reference requested on singular values (the term of the reactive power balance of bus 2 deactivated: an empty
     * column): no reference, the next solve reports the singular matrix; once the term is back, the factorizations are
     * full ones (no reference to be relative to), until a reference is requested again.
     */
    @Test
    void testFailedReferenceFactorization() {
        var q2Term = q2.getTerms().getFirst();
        CountingBlockLuMatrixFactory matrixFactory = new CountingBlockLuMatrixFactory();
        try (var j = new TestJacobianMatrix(equationSystem, matrixFactory)) {
            assertSolves(j);
            q2Term.setActive(false);
            j.useCurrentStructureAsReference();
            assertEquals(0, matrixFactory.sumCounters(LuCounters::getReferenceFactorizations));
            double[] b = new double[3];
            assertThrows(MatrixException.class, () -> j.solveTransposed(b));
            q2Term.setActive(true);
            assertSolves(j);
            assertEquals(0, partialRequests(matrixFactory));
            j.useCurrentStructureAsReference();
            assertEquals(1, matrixFactory.sumCounters(LuCounters::getReferenceFactorizations));
        }
    }

    /**
     * The mapped structures whose entries are in the pattern of the remapped matrix of the reference factorization are
     * located in it directly: the same solutions, bitwise, as with the general path (entries recorded, sorted, then
     * located). A structure with a derivative outside that pattern goes through the general path in both cases, and one
     * whose equation in a slot has no pivot is rejected by both.
     */
    @Test
    void testRemapInsideReferencePatternIsTheGeneralPathBitwise() {
        List<double[]> direct = solveRemappedStructures(true);
        setUp();
        List<double[]> general = solveRemappedStructures(false);
        assertEquals(direct.size(), general.size());
        for (int k = 0; k < direct.size(); k++) {
            assertArrayEquals(direct.get(k), general.get(k), "structure " + k); // doubles compared by their bits
        }
    }

    private List<double[]> solveRemappedStructures(boolean remapInsideReferencePattern) {
        var q0 = createInactive(0, AcEquationType.BUS_TARGET_Q, v0, 3, v1);
        var distr0 = createInactive(0, AcEquationType.DISTR_Q, v0, 1, v2);
        List<double[]> solutions = new ArrayList<>();
        try (var j = new TestJacobianMatrix(equationSystem, new CountingBlockLuMatrixFactory())) {
            j.setRemapInsideReferencePattern(remapInsideReferencePattern);
            solutions.add(solve(j)); // the reference structure
            vTarget0.setActive(false);
            q0.setActive(true); // a matrix of its own (a derivative outside the reference matrix), then the reference
            solutions.add(solve(j));
            j.useCurrentStructureAsReference();
            q2.setActive(false);
            q1v2.setActive(false); // v2 lost: entries in the remapped matrix of the reference, with a unit pivot
            solutions.add(solve(j));
            assertNull(j.getLayoutMismatch());
            q2.setActive(true);
            q1v2.setActive(true);
            solutions.add(solve(j));
            equationSystem.getStateVector().set(new double[] {1.5, 0.5, 2});
            j.onStateUpdate();
            solutions.add(solve(j));
            q0.setActive(false);
            distr0.setActive(true); // in the slot of bus 0, a derivative with respect to v2 outside the remapped matrix
            solutions.add(solve(j));
            assertEquals(JacobianMatrix.LayoutMismatch.OUTSIDE_ANALYSIS, j.getLayoutMismatch());
            distr0.setActive(false);
            q0.setActive(true);
            solutions.add(solve(j));
            // in the slot of bus 0, entries in the remapped matrix but no derivative with respect to v0 (the pivot)
            equationSystem.removeEquation(0, AcEquationType.DISTR_Q);
            var distr0WithoutPivot = createInactive(0, AcEquationType.DISTR_Q, v1, 1, null);
            q0.setActive(false);
            distr0WithoutPivot.setActive(true);
            solutions.add(solve(j));
            assertEquals(JacobianMatrix.LayoutMismatch.OUTSIDE_ANALYSIS, j.getLayoutMismatch());
            if (remapInsideReferencePattern) {
                assertTrue(j.getRemapsInsideReferencePattern() > 0);
            } else {
                assertEquals(0, j.getRemapsInsideReferencePattern());
            }
        }
        return solutions;
    }

    /** Solutions of both orientations for a fixed right-hand side, checked against a dense LU. */
    private double[] solve(JacobianMatrix<AcVariableType, AcEquationType> j) {
        assertSolves(j);
        int n = equationSystem.getIndex().getColumnCount();
        double[] x = new double[2 * n];
        for (int i = 0; i < n; i++) {
            x[i] = 1 + 0.25 * i;
            x[n + i] = 2 - 0.5 * i;
        }
        double[] b = Arrays.copyOf(x, n);
        double[] c = Arrays.copyOfRange(x, n, 2 * n);
        j.solve(b);
        j.solveTransposed(c);
        System.arraycopy(b, 0, x, 0, n);
        System.arraycopy(c, 0, x, n, n);
        return x;
    }

    /**
     * Factorizations relative to the reference, partial or done in full by the solver (on such a small matrix, the
     * paths of any change carry most of the work).
     */
    private static long partialRequests(CountingBlockLuMatrixFactory matrixFactory) {
        return matrixFactory.sumCounters(LuCounters::getPartialFactorizations) + matrixFactory.sumCounters(LuCounters::getPartialRequestedFullPerformed);
    }

    /**
     * With KLU, an equation absent from the reference structure gives a new structure, decomposed from scratch, as
     * before C3.
     */
    @Test
    void testNoSlotWithKlu() {
        var q0 = createInactive(0, AcEquationType.BUS_TARGET_Q, v0, 3, v1);
        CountingMatrixFactory matrixFactory = new CountingMatrixFactory(new SparseMatrixFactory());
        try (var j = new TestJacobianMatrix(equationSystem, matrixFactory)) {
            assertSolves(j);
            vTarget0.setActive(false);
            q0.setActive(true);
            assertSolves(j);
            assertEquals(JacobianMatrix.LayoutMismatch.EQUATION_ADDED, j.getLayoutMismatch());
            assertEquals(2, matrixFactory.getDecompositions());
        }
    }

    /**
     * The reactive power balance of bus 0 depends on v2 (3 v0 + v2), which the factors do not couple with v0: a new
     * analysis.
     */
    @Test
    void testDerivativeOutsideTheAnalysis() {
        var q0 = createInactive(0, AcEquationType.BUS_TARGET_Q, v0, 3, v2);
        CountingBlockLuMatrixFactory matrixFactory = new CountingBlockLuMatrixFactory();
        try (var j = new TestJacobianMatrix(equationSystem, matrixFactory)) {
            assertSolves(j);
            vTarget0.setActive(false);
            q0.setActive(true);
            assertSolves(j);
            assertEquals(JacobianMatrix.LayoutMismatch.OUTSIDE_ANALYSIS, j.getLayoutMismatch());
            assertEquals(2, matrixFactory.getAnalyses());
        }
    }

    /**
     * The reactive power balance of bus 0 does not depend on v0 (v1 only): it cannot be the pivot of the slot, a new
     * analysis.
     */
    @Test
    void testNoDerivativeWithRespectToTheSlotVariable() {
        var q0 = createInactive(0, AcEquationType.BUS_TARGET_Q, v1, 1, null);
        CountingBlockLuMatrixFactory matrixFactory = new CountingBlockLuMatrixFactory();
        try (var j = new TestJacobianMatrix(equationSystem, matrixFactory)) {
            assertSolves(j);
            vTarget0.setActive(false);
            q0.setActive(true);
            assertSolves(j);
            assertEquals(JacobianMatrix.LayoutMismatch.OUTSIDE_ANALYSIS, j.getLayoutMismatch());
            assertEquals(2, matrixFactory.getAnalyses());
        }
    }

    /**
     * The reactive power balance and the reactive power distribution of bus 0 both claim the slot of its voltage
     * target: a new analysis.
     */
    @Test
    void testSlotConflict() {
        var q0 = createInactive(0, AcEquationType.BUS_TARGET_Q, v0, 1, null);
        var distr0 = createInactive(0, AcEquationType.DISTR_Q, v2, 2, v1);
        CountingBlockLuMatrixFactory matrixFactory = new CountingBlockLuMatrixFactory();
        try (var j = new TestJacobianMatrix(equationSystem, matrixFactory)) {
            assertSolves(j);
            vTarget0.setActive(false);
            q2.setActive(false);
            q0.setActive(true);
            distr0.setActive(true);
            assertSolves(j);
            assertEquals(JacobianMatrix.LayoutMismatch.SLOT_CONFLICT, j.getLayoutMismatch());
            assertEquals(2, matrixFactory.getAnalyses());
        }
    }

    /**
     * Without equation taking a slot, a mapped structure with a derivative outside the reference matrix but inside its
     * blocks: v0 lost (a dead column and row) and the reactive power balance of bus 2 created again with a
     * derivative with respect to v1 (the factors couple v1 and v2). No new analysis.
     */
    @Test
    void testDerivativeOutsideTheReferenceMatrix() {
        CountingBlockLuMatrixFactory matrixFactory = new CountingBlockLuMatrixFactory();
        try (var j = new TestJacobianMatrix(equationSystem, matrixFactory)) {
            assertSolves(j);
            vTarget0.setActive(false);
            q1v0.setActive(false);
            equationSystem.removeEquation(2, AcEquationType.BUS_TARGET_Q);
            equationSystem.createEquation(2, AcEquationType.BUS_TARGET_Q).addTerm(v1.createTerm()).addTerm(v2.<AcEquationType>createTerm().multiply(2));
            assertEquals(2, equationSystem.getIndex().getColumnCount());
            assertSolves(j);
            assertNull(j.getLayoutMismatch());
            assertEquals(1, matrixFactory.getAnalyses());
        }
    }

    /**
     * Without natural pairing, the matrix of the block LU decomposition has no block structure to map another pattern
     * onto: a new analysis.
     */
    @Test
    void testWithoutNaturalPairing() {
        var q0 = createInactive(0, AcEquationType.BUS_TARGET_Q, v0, 3, v1);
        CountingBlockLuMatrixFactory matrixFactory = new CountingBlockLuMatrixFactory();
        try (var j = new TestJacobianMatrix(equationSystem, matrixFactory, false)) {
            assertSolves(j);
            vTarget0.setActive(false);
            q0.setActive(true);
            assertSolves(j);
            assertEquals(JacobianMatrix.LayoutMismatch.ELEMENT_OUTSIDE_REFERENCE, j.getLayoutMismatch());
            assertEquals(2, matrixFactory.getAnalyses());
        }
    }

    /**
     * The voltage of bus 0 lost while its reactive power balance would take the column of its voltage target: a new
     * analysis.
     */
    @Test
    void testSlotVariableRemoved() {
        var q0 = createInactive(0, AcEquationType.BUS_TARGET_Q, v1, 1, null);
        CountingBlockLuMatrixFactory matrixFactory = new CountingBlockLuMatrixFactory();
        try (var j = new TestJacobianMatrix(equationSystem, matrixFactory)) {
            assertSolves(j);
            vTarget0.setActive(false);
            q1v0.setActive(false);
            q2.setActive(false);
            q0.setActive(true);
            assertEquals(2, equationSystem.getIndex().getColumnCount());
            assertSolves(j);
            assertEquals(JacobianMatrix.LayoutMismatch.SLOT_VARIABLE_REMOVED, j.getLayoutMismatch());
            assertEquals(2, matrixFactory.getAnalyses());
        }
    }

    /**
     * An equation whose type has no slot variable: a new analysis.
     */
    @Test
    void testNoSlot() {
        var p0 = createInactive(0, AcEquationType.BUS_TARGET_P, v0, 3, v1);
        CountingBlockLuMatrixFactory matrixFactory = new CountingBlockLuMatrixFactory();
        try (var j = new TestJacobianMatrix(equationSystem, matrixFactory)) {
            assertSolves(j);
            vTarget0.setActive(false);
            p0.setActive(true);
            assertSolves(j);
            assertEquals(JacobianMatrix.LayoutMismatch.EQUATION_ADDED, j.getLayoutMismatch());
            assertEquals(2, matrixFactory.getAnalyses());
        }
    }
}
