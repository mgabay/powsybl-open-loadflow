/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.lu;

/**
 * Numeric kernel of a kernel block size (decision D16 of the design): numeric factorization and triangular solves on
 * internally numbered vectors. Solves are composed of four triangular primitives, each on all blocks or on a set of
 * blocks (sparse right-hand sides and selected outputs, decision D31). {@code U} is stored unnormalized (the rows of
 * {@code D U}), so the diagonal blocks are applied inside the {@code D U} solves rather than by a separate primitive.
 * Panel solves handle several right-hand sides at once (decision D30). Kernels work on primitive arrays only, so that
 * another implementation (e.g. a SIMD or native backend) could be added without touching the analysis or the API, and
 * pass the same tests.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
interface NumericKernel {

    /**
     * Factorizes the values in {@code factors}, using its scale factors, and sets its indicators: the per-column ones
     * of the processed block columns, and the global ones over the processed block columns.
     *
     * @param factors the numeric state, whose work vector is all zero on entry
     * @param map the entry map of the values
     * @param values caller values in entry order
     * @param perturbationThreshold scaled pivot magnitude below which a pivot is perturbed (or reported)
     * @param perturbation whether tiny pivots are perturbed rather than reported
     * @param blocks the block columns to compute, increasing, or null for all (a partial factorization, decision D25:
     *               the other block columns must hold the factors of their final values, and the set must be closed
     *               towards the roots of the elimination tree, as a union of paths, so that every block column reads
     *               up-to-date factors)
     * @param count the number of block columns of {@code blocks} (ignored if null)
     * @return {@link Factors#OK}, {@link Factors#NON_FINITE} or {@link Factors#TINY_PIVOT}; on failure the work
     *         vector may be left non-zero and the factors are meaningless
     */
    int factorize(Factors factors, EntryMap map, double[] values, double perturbationThreshold, boolean perturbation, int[] blocks, int count);

    /**
     * Recomputes the largest scaled magnitude of the strict lower blocks of block column {@code k} of {@code L}
     * ({@link Factors#colMaxL}) from the stored factors and the current row scale factors, bitwise as the
     * factorization computes it. A partial factorization calls it for the columns left out whose rows were rescaled.
     */
    void refreshMaxL(Factors factors, int k);

    /**
     * Solves {@code L z = y} in place on a set of blocks (split solve primitive, decision D42 of the design).
     *
     * @param y the vector in slot numbering
     * @param blocks the blocks to process, increasing, or null for all blocks; the blocks left out must hold zeros in
     *               {@code y} and must not be reached by the others (any union of elimination tree paths ending at the
     *               roots is closed in this sense)
     * @param count the number of blocks of {@code blocks} (ignored if null)
     */
    void forwardL(Factors factors, double[] y, int[] blocks, int count);

    /**
     * Solves {@code (D U) z = y} in place on a set of blocks, processed in decreasing order: each block only reads the
     * solution of blocks above it in the elimination tree, so a set closed towards the roots (union of tree paths)
     * gives the exact values of a full solve on its blocks.
     *
     * @param blocks the blocks, increasing, or null for all blocks
     * @param count the number of blocks of {@code blocks} (ignored if null)
     */
    void backwardDU(Factors factors, double[] y, int[] blocks, int count);

    /**
     * Solves {@code (D U)^T z = y} in place on a set of blocks, with the same conditions as
     * {@link #forwardL(Factors, double[], int[], int)}.
     */
    void forwardDUT(Factors factors, double[] y, int[] blocks, int count);

    /**
     * Solves {@code L^T z = y} in place on a set of blocks, with the same conditions as
     * {@link #backwardDU(Factors, double[], int[], int)}.
     */
    void backwardLT(Factors factors, double[] y, int[] blocks, int count);

    /**
     * Solves {@code L (D U) y = y} in place, {@code y} in slot numbering.
     */
    default void solve(Factors factors, double[] y) {
        forwardL(factors, y, null, 0);
        backwardDU(factors, y, null, 0);
    }

    /**
     * Solves {@code (L (D U))^T y = y} in place, {@code y} in slot numbering.
     */
    default void solveTransposed(Factors factors, double[] y) {
        forwardDUT(factors, y, null, 0);
        backwardLT(factors, y, null, 0);
    }

    /**
     * Solves {@code L (D U) Z = Z} in place for a panel of {@code w} right-hand sides interleaved by slot: entry
     * {@code r} of slot {@code i} at {@code z[i * w + r]}. The factors of each block are loaded once for the panel,
     * and each right-hand side goes through the operations of {@link #solve(Factors, double[])} in the same order,
     * so that the results are bitwise those of single solves.
     */
    void solvePanel(Factors factors, double[] z, int w);

    /**
     * Solves {@code (L (D U))^T Z = Z} in place for an interleaved panel, as {@link #solvePanel(Factors, double[], int)}.
     */
    void solvePanelTransposed(Factors factors, double[] z, int w);
}
