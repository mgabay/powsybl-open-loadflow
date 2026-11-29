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
import com.powsybl.math.matrix.LUDecomposition;
import com.powsybl.math.matrix.MatrixFactory;
import com.powsybl.openloadflow.ac.equations.AcEquationType;
import com.powsybl.openloadflow.ac.equations.AcVariableType;
import com.powsybl.openloadflow.network.FirstSlackBusSelector;
import com.powsybl.openloadflow.network.LfNetwork;
import com.powsybl.openloadflow.network.impl.Networks;
import com.powsybl.openloadflow.util.lu.CountingBlockLuMatrixFactory;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Pins a known dependence of a preserved Jacobian structure on the structures that preceded it (not specific to a
 * solver): the same change of values and zeros (a term deactivated, as a branch outage does) keeps the pairing of the
 * reference structure when it follows the reference structure, but gets its pairing computed again, from the active
 * terms, when it follows a structure that lost a variable (a bus-losing contingency): the structure comes back with
 * the same equations and variables as the reference one, and the solver layout of the reference is only reused if
 * the pairing computed again is the same. Here it is not, so the second order costs a new matrix and a full
 * decomposition, and its solutions may differ from the first order's at rounding level.
 * <p>
 * Three voltage variables, each its own block, paired with the equation of their bus:
 * <pre>
 *     V target of bus 0:          v0
 *     Q balance of bus 1:         v0 + v1 + v2
 *     Q balance of bus 2:              v1 + 2 v2
 * </pre>
 * Deactivating the term of v1 in the balance of bus 1 removes the active entry of the pair (bus 1, v1): the pairing
 * computed again pairs bus 1 with v2 and bus 2 with v1.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class JacobianMatrixRestoreOrderDependenceTest {

    private EquationSystem<AcVariableType, AcEquationType> equationSystem;

    private Equation<AcVariableType, AcEquationType> q2;
    private EquationTerm<AcVariableType, AcEquationType> q1v1;
    private EquationTerm<AcVariableType, AcEquationType> q1v2;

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

    @BeforeEach
    void setUp() {
        LfNetwork network = Networks.load(EurostagTutorialExample1Factory.create(), new FirstSlackBusSelector()).getFirst();
        equationSystem = new EquationSystem<>(AcEquationType.class, network);
        Variable<AcVariableType> v0 = equationSystem.getVariable(0, AcVariableType.BUS_V);
        Variable<AcVariableType> v1 = equationSystem.getVariable(1, AcVariableType.BUS_V);
        Variable<AcVariableType> v2 = equationSystem.getVariable(2, AcVariableType.BUS_V);
        equationSystem.createEquation(0, AcEquationType.BUS_TARGET_V).addTerm(v0.createTerm());
        q1v1 = v1.createTerm();
        q1v2 = v2.createTerm();
        equationSystem.createEquation(1, AcEquationType.BUS_TARGET_Q).addTerm(v0.createTerm()).addTerm(q1v1).addTerm(q1v2);
        q2 = equationSystem.createEquation(2, AcEquationType.BUS_TARGET_Q).addTerm(v1.createTerm()).addTerm(v2.<AcEquationType>createTerm().multiply(2));
        equationSystem.setVariablePairing(context -> {
            for (AcEquationType type : new AcEquationType[] {AcEquationType.BUS_TARGET_V, AcEquationType.BUS_TARGET_Q}) {
                for (int bus = 0; bus < 3; bus++) {
                    context.pair(type, bus, AcVariableType.BUS_V, bus);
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

    @Test
    void testSameChangeAfterTheReferenceOrAfterABusLoss() {
        // after the reference structure: a change of values and zeros, the pairing of the reference is kept (a zero on
        // the pair of bus 1, which the solver handles)
        CountingBlockLuMatrixFactory afterReference = new CountingBlockLuMatrixFactory();
        double[] xAfterReference;
        try (var j = new TestJacobianMatrix(equationSystem, afterReference)) {
            j.useCurrentStructureAsReference();
            solve(j);
            q1v1.setActive(false);
            xAfterReference = solve(j);
            assertNull(j.getLayoutMismatch());
            assertEquals(1, afterReference.getAnalyses());
        }

        // after a structure that lost v2: the same items come back with the term inactive, the pairing is computed again
        setUp();
        CountingBlockLuMatrixFactory afterBusLoss = new CountingBlockLuMatrixFactory();
        double[] xAfterBusLoss;
        try (var j = new TestJacobianMatrix(equationSystem, afterBusLoss)) {
            j.useCurrentStructureAsReference();
            solve(j);
            q2.setActive(false);
            q1v2.setActive(false); // v2 lost
            solve(j);
            q2.setActive(true);
            q1v2.setActive(true);
            q1v1.setActive(false);
            xAfterBusLoss = solve(j);
            assertEquals(JacobianMatrix.LayoutMismatch.SAME_ITEMS_AS_PAIRED_REFERENCE, j.getLayoutMismatch());
            assertEquals(2, afterBusLoss.getAnalyses()); // another pairing: a new matrix and a full decomposition
        }
        // the same system, solved to the accuracy target either way
        assertArrayEquals(xAfterReference, xAfterBusLoss, 1e-14);
    }
}
