/**
 * Copyright (c) 2024, RTE (http://www.rte-france.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.adm;

import com.powsybl.math.matrix.DenseMatrix;
import com.powsybl.math.matrix.LUDecomposition;
import com.powsybl.math.matrix.Matrix;
import com.powsybl.math.matrix.MatrixFactory;
import com.powsybl.openloadflow.equations.EquationSystem;
import com.powsybl.openloadflow.equations.JacobianMatrix;
import com.powsybl.openloadflow.network.LfBus;
import org.apache.commons.math3.complex.Complex;

import java.util.Map;
import java.util.Objects;

/**
 * @author Geoffroy Jamgotchian <geoffroy.jamgotchian at rte-france.com>
 */
public class AdmittanceMatrix implements AutoCloseable {

    private final EquationSystem<AdmittanceVariableType, AdmittanceEquationType> equationSystem;

    private final Matrix matrix;

    /**
     * Matrix decomposed for the impedances: the admittance matrix, with one bus grounded per floating component (see
     * {@link AdmittanceEquationSystem#groundFloatingComponents()}).
     */
    private final Matrix solvedMatrix;

    /** Buses of the floating components. */
    private final Map<LfBus, AdmittanceEquationSystem.FloatingBus> floatingBuses;

    private LUDecomposition lu;

    private DenseMatrix e; // impedance extractor

    public AdmittanceMatrix(EquationSystem<AdmittanceVariableType, AdmittanceEquationType> equationSystem, Matrix matrix) {
        this(equationSystem, matrix, matrix, Map.of());
    }

    private AdmittanceMatrix(EquationSystem<AdmittanceVariableType, AdmittanceEquationType> equationSystem, Matrix matrix, Matrix solvedMatrix,
                             Map<LfBus, AdmittanceEquationSystem.FloatingBus> floatingBuses) {
        this.equationSystem = Objects.requireNonNull(equationSystem);
        this.matrix = Objects.requireNonNull(matrix);
        this.solvedMatrix = Objects.requireNonNull(solvedMatrix);
        this.floatingBuses = Objects.requireNonNull(floatingBuses);
    }

    /**
     * Creates the admittance matrix of the system and, if the system has floating components (exactly singular
     * admittance matrix), grounds one bus of each of them in the system (see
     * {@link AdmittanceEquationSystem#groundFloatingComponents()}) for the impedance computations: the equations of the
     * ground buses are changed, so a system is given to this method once.
     */
    public static AdmittanceMatrix create(AdmittanceEquationSystem ySystem, MatrixFactory matrixFactory) {
        Objects.requireNonNull(matrixFactory);
        Matrix matrix = createMatrix(ySystem, matrixFactory);
        Map<LfBus, AdmittanceEquationSystem.FloatingBus> floatingBuses = ySystem.groundFloatingComponents();
        Matrix solvedMatrix = floatingBuses.isEmpty() ? matrix : createMatrix(ySystem, matrixFactory);
        return new AdmittanceMatrix(ySystem.getEquationSystem(), matrix, solvedMatrix, floatingBuses);
    }

    private static Matrix createMatrix(AdmittanceEquationSystem ySystem, MatrixFactory matrixFactory) {
        // the admittance matrix is only read through getMatrix() (it is not decomposed through the Jacobian matrix):
        // no natural pairing, whose solver layout would be computed for nothing
        try (var j = new JacobianMatrix<>(ySystem.getEquationSystem(), matrixFactory, true, false)) {
            j.checkSquare();
            return j.getMatrix();
        }
    }

    public Matrix getMatrix() {
        return matrix;
    }

    /**
     * Get equivalent impedance between 2 buses: the series impedance of the pi-equivalent of the network reduced to
     * these 2 buses (Kron reduction), {@code (z11 z22 - z12 z21) / z12} with {@code Z} the inverse of the admittance
     * matrix. In a floating component (singular admittance matrix), it is computed from the inverse of the admittance
     * matrix with one bus g of the component grounded (its rows and columns removed), see {@link #getFloatingZ}.
     */
    public Complex getZ(LfBus bus1, LfBus bus2) {
        Objects.requireNonNull(bus1);
        Objects.requireNonNull(bus2);
        var i1xEq = equationSystem.getEquation(bus1.getNum(), AdmittanceEquationType.BUS_ADM_IX).orElseThrow();
        var i1yEq = equationSystem.getEquation(bus1.getNum(), AdmittanceEquationType.BUS_ADM_IY).orElseThrow();
        var i2xEq = equationSystem.getEquation(bus2.getNum(), AdmittanceEquationType.BUS_ADM_IX).orElseThrow();
        var i2yEq = equationSystem.getEquation(bus2.getNum(), AdmittanceEquationType.BUS_ADM_IY).orElseThrow();
        if (e == null) {
            e = new DenseMatrix(matrix.getRowCount(), 4);
        }
        e.reset();
        e.set(i1xEq.getColumn(), 0, 1.0);
        e.set(i1yEq.getColumn(), 1, 1.0);
        e.set(i2xEq.getColumn(), 2, 1.0);
        e.set(i2yEq.getColumn(), 3, 1.0);
        if (lu == null) {
            lu = solvedMatrix.decomposeLU();
        }
        lu.solveTransposed(e);
        double z12x = e.get(i1xEq.getColumn(), 2);
        double z12y = e.get(i1yEq.getColumn(), 2);
        double z21x = e.get(i2xEq.getColumn(), 0);
        double z21y = e.get(i2yEq.getColumn(), 0);
        double z11x = e.get(i1xEq.getColumn(), 0);
        double z11y = e.get(i1yEq.getColumn(), 0);
        double z22x = e.get(i2xEq.getColumn(), 2);
        double z22y = e.get(i2yEq.getColumn(), 2);
        Complex z12 = new Complex(z12x, z12y);
        Complex z21 = new Complex(z21x, z21y);
        Complex z11 = new Complex(z11x, z11y);
        Complex z22 = new Complex(z22x, z22y);
        AdmittanceEquationSystem.FloatingBus floating1 = floatingBuses.get(bus1);
        AdmittanceEquationSystem.FloatingBus floating2 = floatingBuses.get(bus2);
        if (floating1 != null && floating2 != null && floating1.ground() == floating2.ground()) {
            return getFloatingZ(bus1, bus2, floating1, floating2, z11, z12, z21, z22);
        }
        // z = (z11 * z22 - z12 * z21) / z12
        // Divide before substract to reduce numerical errors
        return z11.multiply(z22.divide(z12)).subtract(z12.multiply(z21).divide(z12));
    }

    /**
     * Series impedance between 2 buses of a floating component, from the entries {@code zij} of the inverse {@code Zg}
     * of its admittance matrix with the bus g grounded, and from the entries {@code v} and {@code u} of the right and
     * left null vectors of the admittance matrix (equal when it is symmetric).
     * <ul>
     *     <li>If neither bus is g: the admittance matrix reduced onto {1, 2, g} has the null vectors (v1, v2, vg) and
     *     (u1, u2, ug), and its block on {1, 2} is {@code M = inverse of [z11 z12; z21 z22]}; eliminating g gives the
     *     matrix reduced onto {1, 2}, {@code Yred = M - (M v) (u^T M) / (u^T M v)} (vg and ug cancel), and
     *     {@code z = -1 / Yred12}.</li>
     *     <li>If bus 2 is g: the reduced matrix on {1, g} has {@code Yred11 = 1 / z11} (grounding g) and
     *     {@code Yred11 v1 + Yred12 vg = 0}, so {@code z = vg z11 / v1}; if bus 1 is g, {@code ug Yred12 + u2 Yred22 = 0}
     *     gives {@code z = ug z22 / u2}.</li>
     * </ul>
     * With nominal ratios and no phase shift (u = v = 1), the first case is {@code z11 + z22 - z12 - z21}. As that
     * formula, it cancels: its relative accuracy is about the rounding unit times the ratio of the impedances to the
     * ground bus to the result, i.e. degrades when the ground bus is electrically far from the pair (the absolute
     * accuracy, relative to the impedances of the component, is kept).
     */
    static Complex getFloatingZ(LfBus bus1, LfBus bus2, AdmittanceEquationSystem.FloatingBus floating1, AdmittanceEquationSystem.FloatingBus floating2,
                                Complex z11, Complex z12, Complex z21, Complex z22) {
        LfBus ground = floating1.ground();
        Complex v1 = floating1.rightNullVector();
        Complex v2 = floating2.rightNullVector();
        Complex u1 = floating1.leftNullVector();
        Complex u2 = floating2.leftNullVector();
        if (bus2 == ground) {
            return v2.multiply(z11).divide(v1);
        }
        if (bus1 == ground) {
            return u1.multiply(z22).divide(u2);
        }
        Complex det = z11.multiply(z22).subtract(z12.multiply(z21));
        Complex m11 = z22.divide(det);
        Complex m12 = z12.negate().divide(det);
        Complex m21 = z21.negate().divide(det);
        Complex m22 = z11.divide(det);
        Complex mv1 = m11.multiply(v1).add(m12.multiply(v2)); // (M v)1
        Complex mv2 = m21.multiply(v1).add(m22.multiply(v2)); // (M v)2
        Complex um2 = u1.multiply(m12).add(u2.multiply(m22)); // (u^T M)2
        Complex umv = u1.multiply(mv1).add(u2.multiply(mv2));
        Complex yred12 = m12.subtract(mv1.multiply(um2).divide(umv));
        return yred12.reciprocal().negate();
    }

    @Override
    public void close() {
        if (lu != null) {
            lu.close();
        }
    }
}
