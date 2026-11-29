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
import com.powsybl.math.matrix.DenseMatrix;
import com.powsybl.math.matrix.DenseMatrixFactory;
import com.powsybl.math.matrix.MatrixException;
import com.powsybl.math.matrix.MatrixFactory;
import com.powsybl.math.matrix.SparseMatrixFactory;
import com.powsybl.openloadflow.network.ElementType;
import com.powsybl.openloadflow.network.FirstSlackBusSelector;
import com.powsybl.openloadflow.network.LfNetwork;
import com.powsybl.openloadflow.network.impl.Networks;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

import java.util.Arrays;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Structural pairing (rules S1 and S2 of {@link JacobianPairing}) of equation systems that are not the built-in AC
 * system: user-defined quantities, as in custom {@code EquationSystem<V, E>} or equations added by an
 * {@code EquationSystemPostProcessor}. Expected pairs are derived by hand from the rules on a small system whose
 * unknowns are solved by hand too.
 * <p>
 * Elements: bus 0, bus 1 and device 0 (a shunt-like element type).
 * Variables: X0, Y0, X1, Y1 (bus quantities) and Z0 (device quantity).
 * <pre>
 *   TARGET(0)   :  X0                        S1: single variable            -> X0
 *   TARGET(1)   :  X1                        S1: single variable            -> X1
 *   LAW(0)      :  2 Z0 + 0.5 X0 + 0.5 Y0    S2: only device variable Z0    -> Z0
 *   SUM(0)      :  X0 + 2 Y0 + Y1            S2: two own variables X0, Y0   -> unpaired
 *   SUM(1)      :  Y1 + X1 + Z0              S2: two own variables Y1, X1   -> unpaired
 * </pre>
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class JacobianCustomEquationSystemTest {

    enum CustomEquationType implements Quantity {
        TARGET("t_", ElementType.BUS),
        SUM("s_", ElementType.BUS),
        LAW("l_", ElementType.SHUNT_COMPENSATOR);

        private final String symbol;

        private final ElementType elementType;

        CustomEquationType(String symbol, ElementType elementType) {
            this.symbol = symbol;
            this.elementType = elementType;
        }

        @Override
        public String getSymbol() {
            return symbol;
        }

        @Override
        public ElementType getElementType() {
            return elementType;
        }
    }

    enum CustomVariableType implements Quantity {
        X("x_", ElementType.BUS),
        Y("y_", ElementType.BUS),
        Z("z_", ElementType.SHUNT_COMPENSATOR);

        private final String symbol;

        private final ElementType elementType;

        CustomVariableType(String symbol, ElementType elementType) {
            this.symbol = symbol;
            this.elementType = elementType;
        }

        @Override
        public String getSymbol() {
            return symbol;
        }

        @Override
        public ElementType getElementType() {
            return elementType;
        }
    }

    private static final double TOLERANCE = 1e-12;

    private EquationSystem<CustomVariableType, CustomEquationType> equationSystem;

    private static Stream<MatrixFactory> factories() {
        return Stream.of(new DenseMatrixFactory(), new SparseMatrixFactory());
    }

    @BeforeEach
    void setUp() {
        LfNetwork network = Networks.load(IeeeCdfNetworkFactory.create14(), new FirstSlackBusSelector()).get(0);
        equationSystem = new EquationSystem<>(CustomEquationType.class, network);
    }

    private SingleEquationTerm<CustomVariableType, CustomEquationType> term(CustomVariableType type, int elementNum, double coefficient) {
        return equationSystem.getVariable(elementNum, type).<CustomEquationType>createTerm().multiply(coefficient);
    }

    @SafeVarargs
    private void addEquation(CustomEquationType type, int elementNum, SingleEquationTerm<CustomVariableType, CustomEquationType>... terms) {
        var equation = equationSystem.createEquation(elementNum, type);
        for (var term : terms) {
            equation.addTerm(term);
        }
    }

    private void createSystem() {
        addEquation(CustomEquationType.TARGET, 0, term(CustomVariableType.X, 0, 1));
        addEquation(CustomEquationType.TARGET, 1, term(CustomVariableType.X, 1, 1));
        addEquation(CustomEquationType.LAW, 0, term(CustomVariableType.Z, 0, 2), term(CustomVariableType.X, 0, 0.5), term(CustomVariableType.Y, 0, 0.5));
        addEquation(CustomEquationType.SUM, 0, term(CustomVariableType.X, 0, 1), term(CustomVariableType.Y, 0, 2), term(CustomVariableType.Y, 1, 1));
        addEquation(CustomEquationType.SUM, 1, term(CustomVariableType.Y, 1, 1), term(CustomVariableType.X, 1, 1), term(CustomVariableType.Z, 0, 1));
    }

    private int column(CustomEquationType type, int elementNum) {
        return equationSystem.getEquation(elementNum, type).orElseThrow().getColumn();
    }

    private int row(CustomVariableType type, int elementNum) {
        return equationSystem.getVariable(elementNum, type).getRow();
    }

    /**
     * Solver positions of the columns (equations): a null layout is the identity.
     */
    private static int[] columnPositionsOrIdentity(JacobianSolverLayout layout, int n) {
        return layout != null ? layout.getColumnPositions() : identity(n);
    }

    /**
     * Solver positions of the rows (variables): the pair of a column position is the variable at the same position. A
     * null layout is the identity.
     */
    private static int[] rowPositionsOrIdentity(JacobianSolverLayout layout, int n) {
        return layout != null ? layout.getRowPositions() : identity(n);
    }

    private static int[] identity(int n) {
        int[] identity = new int[n];
        for (int i = 0; i < n; i++) {
            identity[i] = i;
        }
        return identity;
    }

    @ParameterizedTest
    @MethodSource("factories")
    void testStructuralPairsOfCustomEquations(MatrixFactory matrixFactory) {
        createSystem();
        try (var j = new JacobianMatrix<>(equationSystem, matrixFactory, true, true)) {
            JacobianSolverLayout layout = j.getSolverLayout();
            int[] columnPositions = columnPositionsOrIdentity(layout, 5);
            int[] rowPositions = rowPositionsOrIdentity(layout, 5);
            // S1 and S2 pairs
            assertEquals(rowPositions[row(CustomVariableType.X, 0)], columnPositions[column(CustomEquationType.TARGET, 0)]);
            assertEquals(rowPositions[row(CustomVariableType.X, 1)], columnPositions[column(CustomEquationType.TARGET, 1)]);
            assertEquals(rowPositions[row(CustomVariableType.Z, 0)], columnPositions[column(CustomEquationType.LAW, 0)]);
            // the sums have no own variable: the structural completion pairs them with the remaining variables, SUM(0)
            // with Y0 (Y1 would leave Y0 to SUM(1), which does not depend on it)
            assertEquals(rowPositions[row(CustomVariableType.Y, 0)], columnPositions[column(CustomEquationType.SUM, 0)]);
            assertEquals(rowPositions[row(CustomVariableType.Y, 1)], columnPositions[column(CustomEquationType.SUM, 1)]);
            if (layout != null) {
                assertEquals(5, layout.getPairCount());
            }
            JacobianLayoutInvariants.check(j, TOLERANCE);
        }
    }

    /**
     * Solution computed by hand: with X0 = 1 and X1 = 2 as right-hand sides of the targets, and
     * (rhs LAW, SUM0, SUM1) = (3, 4, 5): see the system in the class comment.
     * <pre>
     *   2 Z0 + 0.5 X0 + 0.5 Y0 = 3,  X0 + 2 Y0 + Y1 = 4,  Y1 + X1 + Z0 = 5
     *   X0 = 1, X1 = 2 => 2 Z0 + 0.5 Y0 = 2.5, 2 Y0 + Y1 = 3, Y1 + Z0 = 3
     *   => Y1 = 3 - Z0, 2 Y0 = Z0, Y0 = Z0 / 2, 2 Z0 + Z0 / 4 = 2.5 => Z0 = 10 / 9, Y0 = 5 / 9, Y1 = 17 / 9
     * </pre>
     */
    @ParameterizedTest
    @MethodSource("factories")
    void testSolutionOfCustomSystem(MatrixFactory matrixFactory) {
        createSystem();
        try (var j = new JacobianMatrix<>(equationSystem, matrixFactory, true, true)) {
            j.getMatrix(); // numbers the equations and variables
            double[] b = new double[5];
            b[column(CustomEquationType.TARGET, 0)] = 1;
            b[column(CustomEquationType.TARGET, 1)] = 2;
            b[column(CustomEquationType.LAW, 0)] = 3;
            b[column(CustomEquationType.SUM, 0)] = 4;
            b[column(CustomEquationType.SUM, 1)] = 5;
            // the equations are columns of the Jacobian: J^T x = b
            j.solveTransposed(b);
            assertEquals(1, b[row(CustomVariableType.X, 0)], TOLERANCE);
            assertEquals(2, b[row(CustomVariableType.X, 1)], TOLERANCE);
            assertEquals(10. / 9, b[row(CustomVariableType.Z, 0)], TOLERANCE);
            assertEquals(5. / 9, b[row(CustomVariableType.Y, 0)], TOLERANCE);
            assertEquals(17. / 9, b[row(CustomVariableType.Y, 1)], TOLERANCE);
        }
    }

    /**
     * The model pairing has priority over the structural rules S1 and S2, even when it takes the variable of a forced
     * pair; the structural completion then gives the forced equation its only variable back, moving the model pair: the
     * layout must stay a valid permutation and solve correctly.
     */
    @ParameterizedTest
    @MethodSource("factories")
    void testModelPairingStealingAForcedVariable(MatrixFactory matrixFactory) {
        createSystem();
        // LAW(0) -> X0 (it depends on X0): TARGET(0) then cannot get X0 through S1
        boolean[] modelPairAccepted = new boolean[1];
        equationSystem.setVariablePairing(context -> modelPairAccepted[0] = context.pair(CustomEquationType.LAW, 0, CustomVariableType.X, 0));
        try (var j = new JacobianMatrix<>(equationSystem, matrixFactory, true, true)) {
            JacobianSolverLayout layout = j.getSolverLayout();
            assertTrue(modelPairAccepted[0]);
            int[] columnPositions = columnPositionsOrIdentity(layout, 5);
            int[] rowPositions = rowPositionsOrIdentity(layout, 5);
            // TARGET(0) depends on X0 only: the completion gives it X0 back, and LAW(0) takes another of its variables
            assertEquals(rowPositions[row(CustomVariableType.X, 0)], columnPositions[column(CustomEquationType.TARGET, 0)]);
            assertNotEquals(rowPositions[row(CustomVariableType.X, 0)], columnPositions[column(CustomEquationType.LAW, 0)]);
            assertNotNull(layout);
            assertEquals(5, layout.getPairCount());
            assertTrue(Arrays.stream(layout.getCompletedColumns()).anyMatch(c -> c == column(CustomEquationType.TARGET, 0)));
            assertTrue(Arrays.stream(layout.getCompletedColumns()).anyMatch(c -> c == column(CustomEquationType.LAW, 0)));
            JacobianLayoutInvariants.check(j, TOLERANCE);
        }
    }

    /**
     * Deactivating an equation changes the structure: the pairing is recomputed, and the system (square again after
     * deactivating an equation and its own variable) still solves.
     */
    @ParameterizedTest
    @MethodSource("factories")
    void testStructureChangeRecomputesPairing(MatrixFactory matrixFactory) {
        createSystem();
        try (var j = new JacobianMatrix<>(equationSystem, matrixFactory, true, true)) {
            // fully paired (S1, S2 and the completion), in model order: identity layout
            assertNull(j.getSolverLayout());
            JacobianLayoutInvariants.check(j, TOLERANCE);

            // fix X0 differently: TARGET(0) off. The system is no longer square (5 variables, 4 equations)
            equationSystem.getEquation(0, CustomEquationType.TARGET).orElseThrow().setActive(false);
            assertNull(j.getSolverLayout(), "non square system: no layout");
            assertThrows(PowsyblException.class, () -> j.solveTransposed(new double[4]), "non square system cannot be solved");

            // back to a square system
            equationSystem.getEquation(0, CustomEquationType.TARGET).orElseThrow().setActive(true);
            assertNull(j.getSolverLayout());
            JacobianLayoutInvariants.check(j, TOLERANCE);
        }
    }

    /**
     * An entry that becomes numerically zero without a structure change is left to the solver. LAW(0) is paired
     * with Z0 through its term 2 Z0; deactivating that term leaves an explicit zero on the diagonal of the pair
     * while Z0 stays in SUM(1): the system stays non singular, and the solver must repair the pivot.
     */
    @ParameterizedTest
    @MethodSource("factories")
    void testPairedEntryDeactivatedByTerm(MatrixFactory matrixFactory) {
        createSystem();
        try (var j = new JacobianMatrix<>(equationSystem, matrixFactory, true, true)) {
            JacobianLayoutInvariants.check(j, TOLERANCE);
            var law = equationSystem.getEquation(0, CustomEquationType.LAW).orElseThrow();
            law.getTerms().stream().filter(t -> t.getVariables().get(0).getType() == CustomVariableType.Z).findFirst().orElseThrow().setActive(false);
            // zero diagonal at a paired position: the matrix of this system is still non singular
            DenseMatrix model = j.getMatrix().toDense();
            assertEquals(0, model.get(row(CustomVariableType.Z, 0), column(CustomEquationType.LAW, 0)), 0);
            JacobianLayoutInvariants.check(j, TOLERANCE);

            double[] b = new double[5];
            b[column(CustomEquationType.TARGET, 0)] = 1;
            b[column(CustomEquationType.TARGET, 1)] = 2;
            b[column(CustomEquationType.LAW, 0)] = 3;
            b[column(CustomEquationType.SUM, 0)] = 4;
            b[column(CustomEquationType.SUM, 1)] = 5;
            j.solveTransposed(b);
            // LAW: 0.5 X0 + 0.5 Y0 = 3 => Y0 = 5; SUM0: 1 + 10 + Y1 = 4 => Y1 = -7; SUM1: -7 + 2 + Z0 = 5 => Z0 = 10
            assertEquals(5, b[row(CustomVariableType.Y, 0)], 1e-10);
            assertEquals(-7, b[row(CustomVariableType.Y, 1)], 1e-10);
            assertEquals(10, b[row(CustomVariableType.Z, 0)], 1e-10);
        }
    }

    /**
     * A model pairing that declares the identity before any computation ({@link EquationVariablePairing#isIdentity}):
     * no pairing is computed and the LU gets the model matrix, filled directly. The pairing is only a hint, so the
     * solution is the same even though this system is not paired by its numbering. Value updates (term deactivation,
     * same structure) go directly to the elements of the model matrix.
     */
    @ParameterizedTest
    @MethodSource("factories")
    void testIdentityModelPairing(MatrixFactory matrixFactory) {
        createSystem();
        equationSystem.setVariablePairing(new EquationVariablePairing<>() {
            @Override
            public void pair(Context<CustomVariableType, CustomEquationType> context) {
                fail("no pairing must be computed for an identity pairing");
            }

            @Override
            public boolean isIdentity(EquationSystemIndex<CustomVariableType, CustomEquationType> index) {
                return true;
            }
        });
        try (var j = new JacobianMatrix<>(equationSystem, matrixFactory, true, true)) {
            assertNull(j.getSolverLayout());
            double[] b = new double[5];
            b[column(CustomEquationType.TARGET, 0)] = 1;
            b[column(CustomEquationType.TARGET, 1)] = 2;
            b[column(CustomEquationType.LAW, 0)] = 3;
            b[column(CustomEquationType.SUM, 0)] = 4;
            b[column(CustomEquationType.SUM, 1)] = 5;
            double[] x = b.clone();
            j.solveTransposed(x);
            // see testSolutionOfCustomSystem
            assertEquals(10. / 9, x[row(CustomVariableType.Z, 0)], TOLERANCE);
            assertEquals(5. / 9, x[row(CustomVariableType.Y, 0)], TOLERANCE);
            assertEquals(17. / 9, x[row(CustomVariableType.Y, 1)], TOLERANCE);

            var law = equationSystem.getEquation(0, CustomEquationType.LAW).orElseThrow();
            law.getTerms().stream().filter(t -> t.getVariables().get(0).getType() == CustomVariableType.Z).findFirst().orElseThrow().setActive(false);
            x = b.clone();
            j.solveTransposed(x);
            assertNull(j.getSolverLayout());
            // see testPairedEntryDeactivatedByTerm
            assertEquals(5, x[row(CustomVariableType.Y, 0)], 1e-10);
            assertEquals(-7, x[row(CustomVariableType.Y, 1)], 1e-10);
            assertEquals(10, x[row(CustomVariableType.Z, 0)], 1e-10);
            JacobianLayoutInvariants.check(j, TOLERANCE);
        }
    }

    /**
     * Singular systems are still reported by the LU decomposition: two proportional equations.
     */
    @ParameterizedTest
    @MethodSource("factories")
    void testSingularSystem(MatrixFactory matrixFactory) {
        // proportional equations: S2 pairs each with the variable of its bus, the matrix is numerically singular
        addEquation(CustomEquationType.TARGET, 0, term(CustomVariableType.X, 0, 1), term(CustomVariableType.X, 1, 1));
        addEquation(CustomEquationType.TARGET, 1, term(CustomVariableType.X, 0, 2), term(CustomVariableType.X, 1, 2));
        try (var j = new JacobianMatrix<>(equationSystem, matrixFactory, true, true)) {
            double[] b = {1, 2};
            assertThrows(MatrixException.class, () -> j.solveTransposed(b));
        }
    }

    /**
     * The layout is not rebuilt for a new right-hand side, nor shared between matrices: two Jacobian matrices on the
     * same equation system give the same solutions.
     */
    @ParameterizedTest
    @MethodSource("factories")
    void testTwoJacobianMatricesOnTheSameSystem(MatrixFactory matrixFactory) {
        createSystem();
        try (var j1 = new JacobianMatrix<>(equationSystem, matrixFactory, true, true);
             var j2 = new JacobianMatrix<>(equationSystem, new DenseMatrixFactory(), true, true)) {
            double[] b1 = {1, 2, 3, 4, 5};
            double[] b2 = b1.clone();
            j1.solveTransposed(b1);
            j2.solveTransposed(b2);
            for (int i = 0; i < 5; i++) {
                assertEquals(b2[i], b1[i], TOLERANCE);
            }
        }
    }
}
