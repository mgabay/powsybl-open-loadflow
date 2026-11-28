/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.equations;

import com.powsybl.math.matrix.DenseMatrix;
import com.powsybl.math.matrix.LUDecomposition;
import com.powsybl.math.matrix.MatrixException;
import com.powsybl.math.matrix.SparseMatrix;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Black-box invariants of the solver layout of a {@link JacobianMatrix},
 * checkable on any equation system and any structure:
 * <ul>
 *     <li>the column and row positions are permutations (bijection);</li>
 *     <li>the solver matrix is exactly the model matrix permuted by the positions;</li>
 *     <li>paired items come first, ordered by variable row, unpaired columns and rows follow in model order;</li>
 *     <li>on a sparse solver matrix, rows are strictly sorted in each column and every paired position has a
 *     structural diagonal entry;</li>
 *     <li>solves of the Jacobian matrix (both orientations, {@code double[]} and {@link DenseMatrix} with several
 *     right-hand sides) have a small residual on the <em>model</em> matrix.</li>
 * </ul>
 * Solutions are checked through the residual of the model matrix, not through a second solver, so that the check is
 * independent of the layout and of the pivoting of the LU decomposition.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
public final class JacobianLayoutInvariants {

    private JacobianLayoutInvariants() {
    }

    /**
     * @return true if the Jacobian matrix gives its LU decomposition a permuted copy of the model matrix, false if it
     * gives the model matrix itself (identity layout)
     */
    public static boolean hasSolverLayout(JacobianMatrix<?, ?> j) {
        return j.getSolverLayout() != null;
    }

    /**
     * @param j the Jacobian matrix, whose model matrix must be non singular
     * @param residualTolerance bound of the normwise relative residual
     *                          {@code ||b - op(A) x||_inf / (||A||_inf ||x||_inf + ||b||_inf)} of each solve
     * @return the pair count of the layout, or -1 if there is no layout
     */
    public static int check(JacobianMatrix<?, ?> j, double residualTolerance) {
        return check(j, residualTolerance, true);
    }

    /**
     * @param checkSolves false to skip the solves, e.g. for a model matrix that may be singular. The solves are
     *                    also skipped when the model matrix has non finite values or a dense LU finds it singular (no reference solution).
     */
    public static int check(JacobianMatrix<?, ?> j, double residualTolerance, boolean checkSolves) {
        DenseMatrix a = j.getMatrix().toDense();
        int n = a.getRowCount();
        JacobianSolverLayout layout = j.getSolverLayout();
        int pairCount = -1;
        if (layout != null) {
            pairCount = layout.getPairCount();
            assertTrue(pairCount >= 1 && pairCount <= n, "pair count " + pairCount);
            int[] columnPositions = layout.getColumnPositions();
            int[] rowPositions = layout.getRowPositions();
            if (rowPositions == null) {
                rowPositions = new int[n];
                for (int i = 0; i < n; i++) {
                    rowPositions[i] = i;
                }
            }
            assertEquals(n, columnPositions.length);
            assertEquals(n, rowPositions.length);
            assertPermutation(columnPositions);
            assertPermutation(rowPositions);

            // paired positions first; paired rows keep the model order; unpaired columns and rows keep the model order
            int lastPairedRowPosition = -1;
            int lastUnpairedRowPosition = -1;
            for (int row = 0; row < n; row++) {
                if (rowPositions[row] < pairCount) {
                    assertTrue(rowPositions[row] > lastPairedRowPosition, "paired rows not in variable order at row " + row);
                    lastPairedRowPosition = rowPositions[row];
                } else {
                    assertTrue(rowPositions[row] > lastUnpairedRowPosition, "unpaired rows not in model order at row " + row);
                    lastUnpairedRowPosition = rowPositions[row];
                }
            }
            int lastUnpairedColumnPosition = pairCount - 1;
            for (int column = 0; column < n; column++) {
                if (columnPositions[column] >= pairCount) {
                    assertTrue(columnPositions[column] > lastUnpairedColumnPosition, "unpaired columns not in model order at column " + column);
                    lastUnpairedColumnPosition = columnPositions[column];
                }
            }

            DenseMatrix s = layout.getSolverMatrix().toDense();
            for (int c = 0; c < n; c++) {
                for (int i = 0; i < n; i++) {
                    assertEquals(a.get(i, c), s.get(rowPositions[i], columnPositions[c]), 0, "solver matrix entry of model (" + i + ", " + c + ")");
                }
            }
            if (layout.getSolverMatrix() instanceof SparseMatrix sparse) {
                assertSparseStructure(sparse, pairCount);
            }
        }
        if (checkSolves && isNonSingular(a)) {
            double residual = maxResidual(j, a);
            assertTrue(residual <= residualTolerance, "relative residual " + residual);
        }
        return pairCount;
    }

    private static boolean isNonSingular(DenseMatrix a) {
        for (int c = 0; c < a.getColumnCount(); c++) {
            for (int i = 0; i < a.getRowCount(); i++) {
                if (!Double.isFinite(a.get(i, c))) {
                    return false; // values not initialized (e.g. DC states at a uniform start): nothing to solve
                }
            }
        }
        try (LUDecomposition lu = a.decomposeLU()) {
            lu.solve(new double[a.getRowCount()]);
            return true;
        } catch (MatrixException e) {
            return false;
        }
    }

    private static void assertPermutation(int[] positions) {
        boolean[] seen = new boolean[positions.length];
        for (int position : positions) {
            assertTrue(position >= 0 && position < positions.length, "position out of range " + position);
            assertFalse(seen[position], "position used twice " + position);
            seen[position] = true;
        }
    }

    private static void assertSparseStructure(SparseMatrix s, int pairCount) {
        int[] columnStart = s.getColumnStart();
        int[] rowIndices = s.getRowIndices();
        for (int column = 0; column < s.getColumnCount(); column++) {
            boolean hasDiagonal = false;
            for (int i = columnStart[column]; i < columnStart[column + 1]; i++) {
                if (i > columnStart[column]) {
                    assertTrue(rowIndices[i] > rowIndices[i - 1], "rows not strictly sorted in column " + column);
                }
                hasDiagonal |= rowIndices[i] == column;
            }
            if (column < pairCount) {
                assertTrue(hasDiagonal, "no diagonal entry at paired position " + column);
            }
        }
    }

    /**
     * Largest normwise relative residual {@code ||b - op(A) x||_inf / (||A||_inf ||x||_inf + ||b||_inf)} on the model
     * matrix over solves of both orientations, with one and several right-hand sides.
     */
    public static double maxResidual(JacobianMatrix<?, ?> j) {
        return maxResidual(j, j.getMatrix().toDense());
    }

    private static double maxResidual(JacobianMatrix<?, ?> j, DenseMatrix a) {
        double maxResidual = 0;
        int n = a.getRowCount();
        double normA = 0;
        for (int i = 0; i < n; i++) {
            double rowSum = 0;
            for (int c = 0; c < n; c++) {
                rowSum += Math.abs(a.get(i, c));
            }
            normA = Math.max(normA, rowSum);
        }
        // the infinity norm of A^T is the one-norm of A: use the larger of both
        double normAt = 0;
        for (int c = 0; c < n; c++) {
            double columnSum = 0;
            for (int i = 0; i < n; i++) {
                columnSum += Math.abs(a.get(i, c));
            }
            normAt = Math.max(normAt, columnSum);
        }
        for (boolean transposed : new boolean[] {false, true}) {
            double normOp = transposed ? normAt : normA;
            double[] b = randomVector(n, 5);
            double[] x = b.clone();
            if (transposed) {
                j.solveTransposed(x);
            } else {
                j.solve(x);
            }
            maxResidual = Math.max(maxResidual, residual(a, transposed, x, b, normOp));

            int k = 4;
            DenseMatrix bMatrix = new DenseMatrix(n, k);
            for (int col = 0; col < k; col++) {
                double[] v = randomVector(n, 100 + col);
                for (int i = 0; i < n; i++) {
                    bMatrix.set(i, col, v[i]);
                }
            }
            DenseMatrix xMatrix = new DenseMatrix(n, k);
            for (int col = 0; col < k; col++) {
                for (int i = 0; i < n; i++) {
                    xMatrix.set(i, col, bMatrix.get(i, col));
                }
            }
            if (transposed) {
                j.solveTransposed(xMatrix);
            } else {
                j.solve(xMatrix);
            }
            for (int col = 0; col < k; col++) {
                double[] bc = new double[n];
                double[] xc = new double[n];
                for (int i = 0; i < n; i++) {
                    bc[i] = bMatrix.get(i, col);
                    xc[i] = xMatrix.get(i, col);
                }
                maxResidual = Math.max(maxResidual, residual(a, transposed, xc, bc, normOp));
            }
        }
        return maxResidual;
    }

    private static double residual(DenseMatrix a, boolean transposed, double[] x, double[] b, double normOp) {
        int n = x.length;
        double residual = 0;
        double normX = 0;
        double normB = 0;
        for (int i = 0; i < n; i++) {
            double r = b[i];
            for (int c = 0; c < n; c++) {
                r -= (transposed ? a.get(c, i) : a.get(i, c)) * x[c];
            }
            residual = Math.max(residual, Math.abs(r));
            normX = Math.max(normX, Math.abs(x[i]));
            normB = Math.max(normB, Math.abs(b[i]));
        }
        return residual / (normOp * normX + normB);
    }

    private static double[] randomVector(int n, long seed) {
        Random random = new Random(seed);
        double[] b = new double[n];
        for (int i = 0; i < n; i++) {
            b[i] = random.nextDouble() - 0.5;
        }
        return b;
    }
}
