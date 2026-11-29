/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.util.lu;

import com.powsybl.math.matrix.DenseMatrix;
import com.powsybl.math.matrix.Matrix;
import com.powsybl.math.matrix.MatrixException;
import com.powsybl.openloadflow.lu.BlockStructure;
import com.powsybl.openloadflow.lu.CscPattern;
import com.powsybl.openloadflow.lu.EntryMap;
import com.powsybl.openloadflow.lu.FactorizationReport;
import com.powsybl.openloadflow.lu.LuAnalysis;
import com.powsybl.openloadflow.lu.LuCounters;
import com.powsybl.openloadflow.lu.LuException;
import com.powsybl.openloadflow.lu.LuFactorization;
import com.powsybl.openloadflow.lu.PatternOutsideAnalysisException;
import com.powsybl.openloadflow.lu.StructurallySingularException;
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
 *     <li>when the matrix comes with its pairing and blocks ({@link BlockLuMatrixFactory#create(int[], int[], double[],
 *     com.powsybl.openloadflow.lu.BlockStructure)}, e.g. the solver layout of an Open Load Flow Jacobian with the
 *     blocks of its model), those, the solver completing the pairing of unpaired columns from the pattern (or, when no
 *     completion exists, the maximum product matching below);</li>
 *     <li>otherwise, when every column has a diagonal entry that is not small relative to its column at the
 *     decomposition, the diagonal: this is the case of the matrices Open Load Flow builds with its natural
 *     equation/variable pairing without giving blocks (each equation paired on the diagonal with the variable it
 *     determines, e.g. the active power balance of a bus with its voltage angle), and of the DC and admittance systems,
 *     whose numbering already pairs them;</li>
 *     <li>otherwise, a maximum product matching of the values given to {@link BlockLuMatrix#decomposeLU()}, kept for
 *     all later updates.</li>
 * </ul>
 * Without given blocks, paired columns with the same couplings (e.g. the two equations of an AC bus) are then grouped
 * into 2x2 blocks ({@link com.powsybl.openloadflow.lu.LuOptions#supervariables()}). Inside blocks, pivots are chosen
 * from the values at every factorization. A numerically poor pairing is caught by the accuracy control of the solver (refinement, then a
 * threshold-pivoting fallback), at a cost but without loss of accuracy.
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
final class BlockLuDecomposition implements StructuredLuDecomposition {

    private static final Logger LOGGER = LoggerFactory.getLogger(BlockLuDecomposition.class);

    /**
     * Relative magnitude below which a diagonal entry is not taken as a static pivot by the diagonal pairing, as the
     * default pivot tolerance of KLU (1e-3).
     */
    private static final double DIAGONAL_PIVOT_TOLERANCE = 1e-3;

    /** The matrix analysed. */
    private final BlockLuMatrix matrix;

    /** The matrix factorized: the one analysed, or another one mapped onto its analysis (see {@link #useMatrix}). */
    private BlockLuMatrix currentMatrix;

    /** Entry map of {@link #currentMatrix} and its number of entries. */
    private EntryMap currentMap;

    private int valueCount;

    /** Number of entries of the matrix analysed, at the analysis. */
    private final int analysedValueCount;

    /** Matrix of the reference factorization, its entry map and number of entries, or null. */
    private BlockLuMatrix referenceMatrix;
    private EntryMap referenceMap;
    private int referenceValueCount;

    private final boolean diagonalPairing;

    private final LuAnalysis analysis;

    private final LuFactorization factorization;

    /** Whether the last factorization succeeded (solves need it), and whether the decomposition is closed. */
    private boolean factorized;
    private boolean closed;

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
        CscPattern pattern = matrix.toPattern();
        valueCount = pattern.nonZeroCount();
        analysedValueCount = valueCount;
        BlockStructure blocks = matrix.getBlockStructure();
        diagonalPairing = blocks == null && hasUsableDiagonal(pattern, matrix.getValues());
        LuAnalysis givenBlocksAnalysis = blocks != null ? analyzeWithGivenBlocks(pattern, blocks) : null;
        try {
            if (givenBlocksAnalysis != null) {
                analysis = givenBlocksAnalysis;
            } else if (diagonalPairing) {
                int[] identity = new int[pattern.size()];
                Arrays.setAll(identity, k -> k);
                analysis = LuAnalysis.analyze(pattern, BlockStructure.of(identity, identity), matrix.getOptions());
            } else {
                analysis = LuAnalysis.analyze(pattern, BlockStructure.none(pattern.size()), matrix.getOptions(), matrix.getValues());
            }
        } catch (LuException e) {
            throw toMatrixException(e);
        }
        currentMatrix = matrix;
        currentMap = analysis.entryMap();
        factorization = analysis.newFactorization();
        try {
            factorize();
        } catch (MatrixException e) {
            factorization.close();
            throw e;
        }
        if (LOGGER.isDebugEnabled()) {
            LOGGER.debug("Block LU decomposition of a matrix of order {} with {} entries ({} pairing, kernel blocks {}x{}, {} blocks, {} factor blocks) done in {} us",
                    pattern.size(), valueCount, givenBlocksAnalysis != null ? "given" : diagonalPairing ? "diagonal" : "weighted matching", analysis.kernelBlockSize(),
                    analysis.kernelBlockSize(), analysis.blockCount(), analysis.factorBlockCount(), (System.nanoTime() - start) / 1000);
        }
    }

    /**
     * Analysis with the pairing and blocks known by the creator of the matrix (model blocks), without grouping of its
     * own. The solver completes a partial pairing from the pattern, keeping the given pairs; when no completion
     * exists although the pattern has a perfect matching (a partial pairing that blocks it), the generic path of the
     * adapter pairs the whole matrix from its values instead.
     *
     * @return the analysis, or null if the given pairing cannot be completed
     */
    private LuAnalysis analyzeWithGivenBlocks(CscPattern pattern, BlockStructure blocks) {
        try {
            return LuAnalysis.analyze(pattern, blocks, matrix.getOptions().toBuilder().supervariables(false).build());
        } catch (StructurallySingularException e) {
            LOGGER.debug("Given pairing of a matrix of order {} cannot be completed ({}): paired from its values", pattern.size(), e.getMessage());
            return null;
        }
    }

    private static MatrixException toMatrixException(LuException e) {
        MatrixException exception = new MatrixException(e.getMessage());
        exception.initCause(e);
        return exception;
    }

    /**
     * Whether pairing each column with the diagonal suits the values at the decomposition: every diagonal entry is
     * present and its value (summed over duplicates) not small relative to the largest magnitude of the individual
     * entries of its column. A structural diagonal with explicit zeros or tiny values (e.g. a Jacobian numbered by
     * model, whose diagonal couples arbitrary equations and variables) would give static pivots perturbed at every
     * factorization; the weighted matching pairs on the values instead. A NaN diagonal also fails the check (the factorization reports it).
     */
    private static boolean hasUsableDiagonal(CscPattern pattern, double[] values) {
        for (int j = 0; j < pattern.size(); j++) {
            boolean found = false;
            double diagonal = 0;
            double max = 0;
            for (int e = pattern.columnStart(j); e < pattern.columnStart(j + 1); e++) {
                max = Math.max(max, Math.abs(values[e]));
                if (pattern.rowIndex(e) == j) {
                    found = true;
                    diagonal += values[e];
                }
            }
            if (!found || !(Math.abs(diagonal) > DIAGONAL_PIVOT_TOLERANCE * max)) {
                return false;
            }
        }
        return true;
    }

    /**
     * Kind of numeric factorization of the current values.
     */
    private enum FactorizationMode {
        FULL,
        REFACTORIZATION, // depending only on the values and the reference factorization, if any
        PARTIAL, // relative to the reference factorization, when there is one for the current matrix
        REFERENCE, // full, kept as the reference
    }

    private void factorize() {
        factorize(FactorizationMode.FULL);
    }

    private void factorize(FactorizationMode mode) {
        accuracyMissLogged = false;
        factorized = false;
        try {
            switch (mode) {
                case FULL -> factorization.factorize(currentMap, currentMatrix.getValues());
                case REFACTORIZATION -> factorization.refactorize(currentMap, currentMatrix.getValues());
                case PARTIAL -> factorization.factorizePartial(currentMap, currentMatrix.getValues(), null, 0);
                case REFERENCE -> {
                    referenceMatrix = null;
                    factorization.factorizeReference(currentMap, currentMatrix.getValues());
                    referenceMatrix = currentMatrix;
                    referenceMap = currentMap;
                    referenceValueCount = valueCount;
                }
            }
        } catch (LuException e) {
            throw toMatrixException(e);
        }
        factorized = true;
        if (LOGGER.isDebugEnabled()) {
            FactorizationReport report = factorization.report();
            if (report.refinementArmed()) {
                LOGGER.debug("Block LU factorization armed refinement: smallest scaled pivot {}, largest scaled L entry {}, reciprocal pivot growth {}, {} perturbed pivots",
                        report.minScaledPivot(), report.maxScaledL(), report.reciprocalPivotGrowth(), report.perturbedPivots());
            }
        }
    }

    /**
     * {@inheritDoc}
     * <p>
     * Computes a new numeric factorization of the current values, the solver keeping no pivot sequence from one
     * factorization to the next:
     * <ul>
     *     <li>if {@code allowIncrementalUpdate} (values changed: Newton-Raphson iterations, or a contingency that does
     *     not change the zeros, e.g. the loss of a generator), a factorization depending only on the values and on the
     *     reference factorization of the current matrix if any ({@link #factorizeReference()}): partial relative to it
     *     if the values differ from it on few blocks, else full (see {@link com.powsybl.openloadflow.lu.LuFactorization#refactorize});
     *     without reference, a full one reusing the scale factors of the previous factorization;</li>
     *     <li>otherwise (values and zeros changed, e.g. a contingency), a partial one relative to the reference
     *     factorization if there is one for the current matrix, else a full one with fresh scale factors.</li>
     * </ul>
     *
     * @throws MatrixException if entries have been added to the matrix since the decomposition, if the matrix is
     *                         numerically singular or has a non-finite value, or if the decomposition is closed
     */
    @Override
    public void update(boolean allowIncrementalUpdate) {
        checkOpen();
        if (currentMatrix.getValueCount() != valueCount) {
            throw new MatrixException("Elements have been added to the sparse matrix since initial decomposition");
        }
        if (allowIncrementalUpdate) {
            factorize(FactorizationMode.REFACTORIZATION);
        } else if (factorization.hasReference(currentMap)) {
            factorize(FactorizationMode.PARTIAL);
        } else {
            // a change of values and zeros (e.g. a contingency) does not depend on the factorizations before it: fresh
            // scale factors (decision 16 of the solver design), as a partial factorization or a reference has
            factorization.resetScaling();
            factorize(FactorizationMode.FULL);
        }
    }

    /**
     * {@inheritDoc}
     * <p>
     * Fresh scale factors, so that the reference depends only on its values. The partial factorizations relative to
     * it are the full factorizations with its scale factors on the unchanged rows and columns (decision D25 of the
     * solver design), of values within {@link com.powsybl.openloadflow.lu.LuOptions#partialChangeTolerance()} of the
     * given ones: their results depend only on the reference and the new values, not on the factorizations in
     * between.
     */
    @Override
    public void factorizeReference() {
        checkOpen();
        if (currentMatrix.getValueCount() != valueCount) {
            throw new MatrixException("Elements have been added to the sparse matrix since initial decomposition");
        }
        factorize(FactorizationMode.REFERENCE);
    }

    @Override
    public LuCounters getCounters() {
        return factorization.counters();
    }

    /**
     * {@inheritDoc}
     * <p>
     * The entries of the matrix are mapped onto the block pattern of the analysis ({@link LuAnalysis#mapEntries}), a
     * pass over the entries: no ordering, no symbolic factorization. The scale factors are computed again at the next
     * factorization (they depend on the pattern).
     *
     * @throws MatrixException if the decomposition is closed, or the matrix is not a block LU matrix of the same order
     */
    @Override
    public boolean useMatrix(Matrix newMatrix) {
        checkOpen();
        Objects.requireNonNull(newMatrix);
        if (newMatrix == currentMatrix) {
            return true;
        }
        if (!(newMatrix instanceof BlockLuMatrix blockLuMatrix) || newMatrix.getRowCount() != analysis.size()
                || newMatrix.getColumnCount() != analysis.size()) {
            throw new MatrixException("Not a block LU matrix of order " + analysis.size());
        }
        EntryMap map;
        int count;
        if (blockLuMatrix == referenceMatrix) {
            // the same map as the reference factorization: partial factorizations relative to it stay possible
            map = referenceMap;
            count = referenceValueCount;
        } else if (blockLuMatrix == matrix) {
            map = analysis.entryMap();
            count = analysedValueCount;
        } else {
            count = blockLuMatrix.getValueCount();
            try {
                map = analysis.mapEntries(blockLuMatrix.toPattern());
            } catch (PatternOutsideAnalysisException e) {
                return false;
            }
        }
        currentMatrix = blockLuMatrix;
        currentMap = map;
        valueCount = count;
        factorized = false; // the factors are those of the previous matrix
        return true;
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
        checkUsable();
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
        checkUsable();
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

    @Override
    public void solve(double[] columns, int columnCount, boolean transposed) {
        Objects.requireNonNull(columns);
        checkUsable();
        if (columnCount < 0 || columns.length < (long) columnCount * analysis.size()) {
            throw new MatrixException("Right-hand side array of length " + columns.length + " for " + columnCount
                    + " columns of order " + analysis.size());
        }
        if (columnCount > 0) {
            factorization.solve(columns, columnCount, LuFactorization.RhsLayout.COLUMN_MAJOR, transposed);
            checkAccuracy();
        }
    }

    @Override
    public void solveSparse(int[] rhsStart, int[] rhsIndex, double[] rhsValue, int rhsColumns, int[] outIndex, int outCount, double[] out,
                            boolean transposed) {
        checkUsable();
        try {
            factorization.solveSparse(rhsStart, rhsIndex, rhsValue, rhsColumns, outIndex, outCount, out, transposed);
        } catch (IllegalArgumentException e) {
            MatrixException exception = new MatrixException(e.getMessage());
            exception.initCause(e);
            throw exception;
        }
        checkAccuracy();
    }

    /**
     * Failures are reported as {@link MatrixException}, as by the other decompositions of powsybl-core, rather than by
     * the solver's {@link IllegalStateException}: after a failed update the decomposition has no valid factorization
     * until the next successful one, and after {@link #close()} it cannot be used.
     */
    private void checkUsable() {
        checkOpen();
        if (!factorized) {
            throw new MatrixException("No valid LU decomposition: the last update failed");
        }
    }

    private void checkOpen() {
        if (closed) {
            throw new MatrixException("LU decomposition closed");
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
        closed = true;
        factorization.close();
    }
}
