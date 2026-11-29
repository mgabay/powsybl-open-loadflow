/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.util.lu;

import com.powsybl.math.matrix.DenseMatrix;
import com.powsybl.math.matrix.LUDecomposition;
import com.powsybl.math.matrix.MatrixException;
import com.powsybl.openloadflow.lu.BlockStructure;
import com.powsybl.openloadflow.lu.CscPattern;
import com.powsybl.openloadflow.lu.FactorizationReport;
import com.powsybl.openloadflow.lu.LuAnalysis;
import com.powsybl.openloadflow.lu.LuException;
import com.powsybl.openloadflow.lu.LuFactorization;
import com.powsybl.openloadflow.lu.SingularMatrixException;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.Arrays;
import java.util.Objects;

/**
 * LU decomposition of a {@link BlockLuMatrix} with the block LU solver of {@link com.powsybl.openloadflow.lu}: the
 * generic adapter (decision D39 of the solver design), which only sees the matrix as it is filled.
 * <p>
 * Pairing of the columns (equations) with rows (static pivots):
 * <ul>
 *     <li>when every column has a structural diagonal entry, the diagonal: this is the case of the matrices Open Load
 *     Flow builds with its natural equation/variable pairing (each equation paired on the diagonal with the variable it
 *     determines, e.g. the active power balance of a bus with its voltage angle), and of the DC and admittance systems,
 *     whose numbering already pairs them;</li>
 *     <li>otherwise, a maximum product matching of the values given to {@link BlockLuMatrix#decomposeLU()}.</li>
 * </ul>
 * Paired columns with the same couplings (e.g. the two equations of an AC bus) are then grouped into 2x2 blocks
 * ({@link com.powsybl.openloadflow.lu.LuOptions#supervariables()}), inside which pivots are chosen from the values at
 * every factorization. A numerically poor pairing is caught by the accuracy control of the solver (refinement, then a
 * threshold-pivoting fallback), at a cost but without loss of accuracy. The pairing is kept by later updates, except
 * when a factorization is reported singular: the matrix is then analysed again with a matching of its current values
 * (see {@link #factorize(boolean)}).
 * <p>
 * {@link #update(boolean)} always computes a new numeric factorization: the solver keeps no pivot sequence from one
 * factorization to the next, so incremental updates have no meaning (and no accuracy risk).
 * <p>
 * Failures are reported as {@link MatrixException}, as with the native sparse LU decomposition, so that Newton-Raphson
 * reports a solver failure: a structurally singular pattern, a numerically singular matrix (estimated condition number
 * above {@link com.powsybl.openloadflow.lu.LuOptions#singularConditionThreshold()}), or a non-finite value.
 * <p>
 * Not thread-safe, like the matrix itself.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
final class BlockLuDecomposition implements LUDecomposition {

    private static final Logger LOGGER = LoggerFactory.getLogger(BlockLuDecomposition.class);

    private final BlockLuMatrix matrix;

    private final CscPattern pattern;

    private final int valueCount;

    private boolean diagonalPairing;

    private LuAnalysis analysis;

    private LuFactorization factorization;

    /** Whether the accuracy miss of the current factorization has been logged. */
    private boolean accuracyMissLogged;

    /** Column-major copy of the right-hand sides of a {@link DenseMatrix}, grown on demand. */
    private double[] denseBuffer = new double[0];

    BlockLuDecomposition(BlockLuMatrix matrix) {
        this.matrix = Objects.requireNonNull(matrix);
        if (matrix.getRowCount() != matrix.getColumnCount()) {
            throw new MatrixException("matrix is not square");
        }
        long start = System.nanoTime();
        pattern = matrix.toPattern();
        valueCount = pattern.nonZeroCount();
        diagonalPairing = hasFullDiagonal(pattern);
        try {
            if (diagonalPairing) {
                int[] identity = new int[pattern.size()];
                Arrays.setAll(identity, k -> k);
                analysis = LuAnalysis.analyze(pattern, BlockStructure.of(identity, identity), matrix.getOptions());
            } else {
                analysis = LuAnalysis.analyze(pattern, BlockStructure.none(pattern.size()), matrix.getOptions(), matrix.getValues());
            }
        } catch (LuException e) {
            throw toMatrixException(e);
        }
        factorization = analysis.newFactorization();
        try {
            // a matching of these very values gives the same verdict again: no second analysis then
            factorize(diagonalPairing);
        } catch (MatrixException e) {
            factorization.close();
            throw e;
        }
        if (LOGGER.isDebugEnabled()) {
            LOGGER.debug("Block LU decomposition of a matrix of order {} with {} entries ({} pairing, kernel blocks {}x{}, {} blocks, {} factor blocks) done in {} us",
                    pattern.size(), valueCount, diagonalPairing ? "diagonal" : "weighted matching", analysis.kernelBlockSize(),
                    analysis.kernelBlockSize(), analysis.blockCount(), analysis.factorBlockCount(), (System.nanoTime() - start) / 1000);
        }
    }

    private static MatrixException toMatrixException(LuException e) {
        MatrixException exception = new MatrixException(e.getMessage());
        exception.initCause(e);
        return exception;
    }

    private static boolean hasFullDiagonal(CscPattern pattern) {
        for (int j = 0; j < pattern.size(); j++) {
            boolean found = false;
            for (int e = pattern.columnStart(j); e < pattern.columnStart(j + 1) && !found; e++) {
                found = pattern.rowIndex(e) == j;
            }
            if (!found) {
                return false;
            }
        }
        return true;
    }

    /**
     * Factorizes the current values.
     * <p>
     * The pairing of the analysis (the diagonal, or a matching of the values of an earlier factorization) is static: the
     * values of the matrix may since have moved away from it, up to exact zeros on its pivots (e.g. the entries of a
     * structure mapped by Open Load Flow onto a reference structure, whose removed equations get unit entries off the
     * pivots of a matching). The solver perturbs such pivots, and its singularity verdict then relies on a correction
     * computed from factors with a large growth, which can wrongly report a regular matrix singular. So a singular
     * verdict is checked with a new analysis, whose pairing is a maximum product matching of the current values (the
     * pairing of the analysis of a matrix given without structural diagonal), and the new analysis is kept if it
     * succeeds. Truly singular matrices cost this second analysis.
     *
     * @param reanalyzeIfSingular whether to check a singular verdict with a new analysis (false when the pairing of the
     *                            analysis is already a matching of the current values)
     */
    private void factorize(boolean reanalyzeIfSingular) {
        accuracyMissLogged = false;
        double[] values = matrix.getValues();
        try {
            factorization.factorize(analysis.entryMap(), values);
        } catch (SingularMatrixException e) {
            if (!reanalyzeIfSingular) {
                throw toMatrixException(e);
            }
            reanalyze(values, e);
        } catch (LuException e) {
            throw toMatrixException(e);
        }
        if (LOGGER.isDebugEnabled()) {
            FactorizationReport report = factorization.report();
            if (report.refinementArmed()) {
                LOGGER.debug("Block LU factorization armed refinement: smallest scaled pivot {}, largest scaled L entry {}, reciprocal pivot growth {}, {} perturbed pivots",
                        report.minScaledPivot(), report.maxScaledL(), report.reciprocalPivotGrowth(), report.perturbedPivots());
            }
        }
    }

    private void reanalyze(double[] values, SingularMatrixException verdict) {
        LuAnalysis newAnalysis;
        LuFactorization newFactorization = null;
        try {
            newAnalysis = LuAnalysis.analyze(pattern, BlockStructure.none(pattern.size()), matrix.getOptions(), values);
            newFactorization = newAnalysis.newFactorization();
            newFactorization.factorize(newAnalysis.entryMap(), values);
        } catch (LuException e) {
            if (newFactorization != null) {
                newFactorization.close();
            }
            throw toMatrixException(e);
        }
        LOGGER.debug("Block LU factorization of a matrix of order {} singular with the pairing of its analysis ({}), regular with a matching of its values",
                pattern.size(), verdict.getMessage());
        factorization.close();
        analysis = newAnalysis;
        factorization = newFactorization;
        diagonalPairing = false;
    }

    /**
     * {@inheritDoc}
     * <p>
     * Computes a new numeric factorization of the current values, whatever {@code allowIncrementalUpdate} (with a new
     * analysis if the pairing of the current one gives a singular verdict).
     *
     * @throws MatrixException if entries have been added to the matrix since the decomposition, or if the matrix is
     *                         numerically singular or has a non-finite value
     */
    @Override
    public void update(boolean allowIncrementalUpdate) {
        if (matrix.getValueCount() != valueCount) {
            throw new MatrixException("Elements have been added to the sparse matrix since initial decomposition");
        }
        factorize(true);
    }

    @Override
    public void solve(double[] b) {
        solve(b, false);
    }

    @Override
    public void solveTransposed(double[] b) {
        solve(b, true);
    }

    private void solve(double[] b, boolean transposed) {
        Objects.requireNonNull(b);
        checkLength(b.length);
        // solves do not throw solver exceptions: failures are detected by the factorization
        if (transposed) {
            factorization.solveTransposed(b);
        } else {
            factorization.solve(b);
        }
        checkAccuracy();
    }

    @Override
    public void solve(DenseMatrix b) {
        solve(b, false);
    }

    @Override
    public void solveTransposed(DenseMatrix b) {
        solve(b, true);
    }

    private void solve(DenseMatrix b, boolean transposed) {
        Objects.requireNonNull(b);
        int n = analysis.size();
        checkLength(b.getRowCount());
        int columns = b.getColumnCount();
        int length = n * columns;
        if (denseBuffer.length < length) {
            denseBuffer = new double[length];
        }
        // the buffer of a DenseMatrix is not accessible: values are copied through its accessors, column-major as it
        // stores them
        for (int j = 0; j < columns; j++) {
            for (int i = 0; i < n; i++) {
                denseBuffer[j * n + i] = b.get(i, j);
            }
        }
        factorization.solve(denseBuffer, columns, LuFactorization.RhsLayout.COLUMN_MAJOR, transposed);
        checkAccuracy();
        for (int j = 0; j < columns; j++) {
            for (int i = 0; i < n; i++) {
                b.set(i, j, denseBuffer[j * n + i]);
            }
        }
    }

    private void checkLength(int length) {
        if (length != analysis.size()) {
            throw new MatrixException("Right-hand side of size " + length + " for a matrix of order " + analysis.size());
        }
    }

    private void checkAccuracy() {
        // only checked (refined) solves can miss the target: the solution is returned anyway, as other decompositions
        // do, but the miss is logged (once per factorization) since results may be inaccurate
        if (factorization.accuracyTargetMissed() && !accuracyMissLogged) {
            accuracyMissLogged = true;
            LOGGER.warn("Block LU solve missed the accuracy target: backward error {}", factorization.lastBackwardError());
        }
    }

    /**
     * Returns whether the columns are paired with the diagonal (tests).
     */
    boolean isDiagonalPairing() {
        return diagonalPairing;
    }

    /**
     * Returns the factorization (tests).
     */
    LuFactorization getFactorization() {
        return factorization;
    }

    @Override
    public void close() {
        factorization.close();
    }
}
