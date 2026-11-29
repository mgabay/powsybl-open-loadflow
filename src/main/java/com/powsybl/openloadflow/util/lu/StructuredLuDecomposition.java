/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.util.lu;

import com.powsybl.math.matrix.LUDecomposition;
import com.powsybl.math.matrix.Matrix;
import com.powsybl.openloadflow.lu.LuCounters;

/**
 * LU decomposition with operations that use the structure of the matrix beyond the {@link LUDecomposition} contract,
 * implemented by the block LU decomposition (design decision D50). The Jacobian matrix of Open Load Flow uses them when
 * its decomposition implements this interface; other decompositions keep the plain contract.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
public interface StructuredLuDecomposition extends LUDecomposition {

    /**
     * Makes the decomposition factorize another matrix of the same order from now on, without a new symbolic analysis,
     * if its pattern fits in the one analysed: every entry inside the block pattern of the factors (e.g. the reactive
     * power balance of a bus taking the place of its voltage target, whose derivatives are in the blocks of the active
     * power balance of the same bus). The next {@link #update(boolean)} factorizes its values; solves are not available
     * until then. The matrix the decomposition was created for can be given back at any time.
     *
     * @param matrix the matrix, created by the same factory with the same block structure
     * @return true if the decomposition now factorizes this matrix, false if its pattern does not fit (the decomposition
     * is then unchanged)
     */
    boolean useMatrix(Matrix matrix);

    /**
     * Factorizes the current values of the current matrix, and keeps this factorization as the reference of the next
     * ones: from now on, {@link #update(boolean) update(false)} of this matrix (values and zeros changed, e.g. by a
     * contingency) recomputes only the parts of the factors that depend on changed values (design decision D52). Meant
     * for the base state of a security or sensitivity analysis, from which every contingency starts.
     *
     * @throws com.powsybl.math.matrix.MatrixException as {@link #update(boolean)}; there is then no reference
     */
    void factorizeReference();

    /**
     * Solves for several right-hand sides at once, stored column-major in an array (the right-hand side of column
     * {@code k} at indexes {@code k * n} to {@code k * n + n - 1}, {@code n} being the order of the matrix), replaced by
     * the solutions: the same results as {@link #solve(com.powsybl.math.matrix.DenseMatrix)} and
     * {@link #solveTransposed(com.powsybl.math.matrix.DenseMatrix)}, without copy.
     *
     * @param columns the right-hand sides
     * @param columnCount the number of right-hand sides
     * @param transposed whether to solve with the transposed matrix
     * @throws com.powsybl.math.matrix.MatrixException if there is no valid factorization or the array is too short
     */
    void solve(double[] columns, int columnCount, boolean transposed);

    /**
     * Solves for several sparse right-hand sides and returns selected entries of the solutions only (design decision
     * D55): only the parts of the factors on the paths from the non-zeros and from the requested entries are used, the
     * other entries of the solutions are not computed. The requested entries are bitwise those of a dense solve.
     *
     * @param rhsStart start of each right-hand side in {@code rhsIndex} and {@code rhsValue}, {@code rhsColumns + 1}
     *                 values
     * @param rhsIndex indices of the non-zeros (duplicates summed), in the numbering of the matrix
     * @param rhsValue values of the non-zeros
     * @param rhsColumns number of right-hand sides
     * @param outIndex indices of the requested entries of each solution
     * @param outCount number of requested entries
     * @param out receives entry {@code outIndex[k]} of solution {@code r} at {@code out[r * outCount + k]}
     * @param transposed whether to solve with the transposed matrix
     * @throws com.powsybl.math.matrix.MatrixException if there is no valid factorization or an argument is invalid
     */
    void solveSparse(int[] rhsStart, int[] rhsIndex, double[] rhsValue, int rhsColumns, int[] outIndex, int outCount, double[] out,
                     boolean transposed);

    /**
     * Returns the operation counters of the decomposition (factorizations by kind, solves, refinements).
     */
    LuCounters getCounters();
}
