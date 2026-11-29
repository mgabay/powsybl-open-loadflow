/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.lu;

/**
 * Numeric state of a factorization, shared by {@link LuFactorization} and its {@link NumericKernel}: factor values,
 * scale factors, work vector and the indicators of the last factorization. Arrays are allocated once, at creation.
 * <p>
 * Storage (decision D5 of the design), with {@code s} the kernel block size and blocks stored column-major:
 * <ul>
 *     <li>{@code lx}: the strict lower blocks of {@code L}, at {@code s * s * q} for position {@code q} of
 *     {@link Symbolic#lBlockRow};</li>
 *     <li>{@code ux}: the strict upper blocks of {@code D U} (unnormalized: the rows of {@code D U}), at the same
 *     positions, {@code U(k, j)} being at the position of {@code L(j, k)};</li>
 *     <li>{@code d}: the factorized diagonal blocks, {@code s * s} values per block (kernel specific).</li>
 * </ul>
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
final class Factors {

    /** Kernel status: success. */
    static final int OK = 0;

    /** Kernel status: a non-finite value reached the factors. */
    static final int NON_FINITE = 1;

    /** Kernel status: a pivot was below the perturbation threshold and perturbation is disabled. */
    static final int TINY_PIVOT = 2;

    final Symbolic symbolic;

    final int s;

    final double[] lx;

    final double[] ux;

    final double[] d;

    /** In-block pivot row of each 2x2 diagonal block (0 or 1); unused by the scalar kernel. */
    final int[] dPiv;

    /** Power-of-2 row scale factor of each slot (1 for padding). */
    final double[] rowScale;

    /** Power-of-2 column scale factor of each slot (1 for padding). */
    final double[] colScale;

    /** Largest scaled magnitude of each column of the matrix (slot numbering), at the last scaling. */
    final double[] colMaxScaled;

    /**
     * Whether {@link #rowScale}, {@link #colScale} and {@link #colMaxScaled} hold those of the reference factorization of
     * the owning {@link LuFactorization}, so that using the reference scaling needs no copy. Cleared by every write
     * that may change them, set by the copies from or to the reference.
     */
    boolean referenceScaled;

    /** Largest scaled magnitude of each column of {@code U} (slot numbering), diagonal block included. */
    final double[] colMaxU;

    /** Largest scaled magnitude of the strict lower blocks of each block column of {@code L} (0 if none). */
    final double[] colMaxL;

    /** Smallest scaled pivot magnitude of each diagonal block, before any perturbation. */
    final double[] colMinPivot;

    /** Dense work vector of the left-looking kernel, all zero between factorizations. */
    final double[] work;

    /**
     * Perturbed pivots of the last factorization as entry modifications {@code M = A + delta e_row e_col^T} (slot
     * numbering), recorded up to {@link LowRankCorrection#MAX_RANK}.
     */
    final LowRankCorrection perturbations;

    // indicators of the last factorization, scaled (over all block columns, also after a partial factorization)

    double minPivot;

    double maxL;

    int swaps;

    int perturbed;

    /** Block of the failure when the kernel status is not {@link #OK}. */
    int failedBlock;

    Factors(Symbolic symbolic, int s) {
        this.symbolic = symbolic;
        this.s = s;
        int ss = s * s;
        int nb = symbolic.blockCount;
        lx = new double[ss * symbolic.factorBlockCount()];
        ux = new double[ss * symbolic.factorBlockCount()];
        d = new double[ss * nb];
        dPiv = new int[nb];
        rowScale = new double[s * nb];
        colScale = new double[s * nb];
        colMaxScaled = new double[s * nb];
        colMaxU = new double[s * nb];
        colMaxL = new double[nb];
        colMinPivot = new double[nb];
        work = new double[ss * nb];
        perturbations = new LowRankCorrection(s * nb);
    }

    /**
     * Records a perturbed pivot: the pivot entry (row and column slots) changed by {@code delta}. Only the first
     * {@link LowRankCorrection#MAX_RANK} are kept; {@link #perturbed} counts them all.
     */
    void recordPerturbation(int rowSlot, int colSlot, double delta) {
        if (perturbed < LowRankCorrection.MAX_RANK) {
            perturbations.add(rowSlot, colSlot, delta);
        }
    }

    /**
     * Returns the reciprocal pivot growth {@code min_k colmax(A_s)_k / colmax(U_s)_k} over the columns (KLU's
     * definition, on the scaled matrix, with the unnormalized blocks of {@code D U}); 1 for an empty matrix. The column
     * maxima of the matrix are those of the last scaling pass: when scale factors are reused, columns that grew since
     * make the indicator smaller (it fires more), columns that shrank make it larger.
     */
    double reciprocalPivotGrowth() {
        double rgrowth = 1;
        for (int k = 0; k < colMaxU.length; k++) {
            double ratio = colMaxScaled[k] / colMaxU[k];
            if (ratio < rgrowth) {
                rgrowth = ratio;
            }
        }
        return rgrowth;
    }
}
