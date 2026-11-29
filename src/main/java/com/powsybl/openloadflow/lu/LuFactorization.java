/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.lu;

import java.util.Arrays;
import java.util.Objects;

/**
 * Numeric factorization {@code P A Q = L (D U)} of the matrices of a {@link LuAnalysis}, and solves with it.
 * <p>
 * Lifecycle: {@link #factorize} with new values as often as needed (each call is a complete numeric factorization:
 * pivots inside the diagonal blocks are chosen again from the values, so there is no stale pivot sequence), solves in
 * between, then {@link #close()}. The factors are those of the values at factorization time: later changes of the
 * caller's value array do not affect them. Solving before the first successful factorization, after a failed one or
 * after closing throws {@link IllegalStateException}.
 * <p>
 * Accuracy control (decisions D19-D24 of the design, see the package documentation):
 * <ul>
 *     <li>the factorization arms iterative refinement when a pivot was perturbed or when its growth indicators exceed
 *     their thresholds ({@link LuOptions#maxLThreshold()}, {@link LuOptions#rgrowthThreshold()}); solves with an armed
 *     factorization (or every solve with {@link LuOptions.AccuracyPolicy#STRICT}) check their componentwise backward
 *     error on the original matrix and refine until it reaches {@value #REFINEMENT_TARGET}, stops decreasing by a factor
 *     2, or the step budget is spent;</li>
 *     <li>a pivot whose scaled magnitude is below {@link LuOptions#perturbationThreshold()} is perturbed (static
 *     pivoting), and the perturbation is corrected exactly in every solve by the Sherman-Morrison-Woodbury formula
 *     ({@link LowRankCorrection}, up to {@value LowRankCorrection#MAX_RANK} perturbed pivots; beyond, refinement corrects
 *     them and the matrix is reported singular if the refinement of the singularity check does not converge);</li>
 *     <li>when a pivot was perturbed or the smallest scaled pivot is below {@link LuOptions#singularPivotThreshold()},
 *     the 1-norm condition number of the scaled matrix is estimated with these corrected solves, and the matrix is
 *     reported singular above {@link LuOptions#singularConditionThreshold()}, or when the correction itself is
 *     singular.</li>
 * </ul>
 * Workspaces are allocated at creation or at first use: in steady state, factorizations and solves allocate nothing.
 * <p>
 * Not thread-safe: use one instance per thread (instances of the same analysis are independent).
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
public final class LuFactorization implements AutoCloseable {

    /**
     * Layout of several right-hand sides of length {@code n} in one array.
     */
    public enum RhsLayout {
        /** Right-hand side {@code c} at {@code c * n .. c * n + n - 1}. */
        COLUMN_MAJOR,
        /** Entry {@code i} of the {@code columns} right-hand sides at {@code i * columns .. i * columns + columns - 1}. */
        INTERLEAVED
    }

    /** Backward error at which refinement stops: 4 machine epsilons, the attainable accuracy of a double residual. */
    static final double REFINEMENT_TARGET = 4 * 0x1.0p-52;

    /**
     * Backward error above which a refined solve is counted as a refinement failure: the accuracy requirement on
     * every solve (requirement R41), 100 times above what static pivoting reached unrefined on real data.
     */
    static final double REFINEMENT_FAILURE = 1e-12;

    /** Iteration cap of the equilibration of the condition estimate (linear convergence, a few passes in practice). */
    private static final int MAX_EQUILIBRATION_ITERATIONS = 50;

    private final LuAnalysis analysis;

    private final LuOptions options;

    private final NumericKernel kernel;

    private final Factors factors;

    private final LuCounters counters = new LuCounters();

    /** Solve vector in slot numbering. */
    private final double[] y;

    // scaling workspaces in caller numbering
    private final double[] colMax;
    private final long[] rowMaxBits;
    private final double[] rowScale;
    private final double[] colScale;

    /** Solves with the scaled matrix {@code R A C} for the condition estimate, created once. */
    private final ConditionEstimator.Solver scaledSolver = this::solveScaled;

    /** Solves with the factorized (perturbed) matrix in slot numbering, for the perturbation correction, created once. */
    private final LowRankCorrection.Solver kernelSolver = this::solveKernel;

    /** Whether solves apply the Sherman-Morrison-Woodbury correction of the perturbed pivots. */
    private boolean correctionActive;

    // refinement state and workspaces, allocated at first use
    private double[] snapshot;
    private boolean snapshotValid;
    private double[] rhs;
    private double[] residual;
    private double[] denominator;
    private double[] rowAbsSum;
    private double[] candidate;
    private double[] correction;
    private double[] estimatorX;
    private double[] estimatorZ;
    private double[] estimatorSign;
    private double[] estimatorRowScale;
    private double[] estimatorColScale;

    // sparse solve workspaces, allocated at first use: slot vector (all zero between solves), block marks and lists
    private double[] sparseY;
    private int[] blockMark;
    private int markStamp;
    private int[] forwardBlocks;
    private int[] backwardBlocks;
    private double[] sparseDense;

    // multiple right-hand side workspaces, allocated at first use: interleaved panel and one column
    private double[] panel;
    private double[] column;

    private boolean scaled;

    /** Entry map of the last scaling, and of the last factorization (whose values refinement and diagnostics use). */
    private EntryMap scaledMap;
    private EntryMap currentMap;

    private boolean factorized;

    private boolean closed;

    private boolean refinementArmed;

    private double conditionEstimate;

    private long lastFactorizationNanos;

    private double lastBackwardError = Double.NaN;

    private int lastRefinementSteps;

    LuFactorization(LuAnalysis analysis) {
        this.analysis = analysis;
        this.options = analysis.options;
        this.kernel = analysis.s == 2 ? new Block2Kernel() : new Block1Kernel();
        this.factors = new Factors(analysis.symbolic, analysis.s);
        this.y = new double[analysis.s * analysis.blockCount];
        this.colMax = new double[analysis.n];
        this.rowMaxBits = new long[analysis.n];
        this.rowScale = new double[analysis.n];
        this.colScale = new double[analysis.n];
    }

    /**
     * Computes the numeric factorization of new values.
     *
     * @param map the entry map of the analysis, or of another pattern mapped by {@link LuAnalysis#mapEntries(CscPattern)}
     * @param values values of the caller pattern in entry order; read during the call (and copied if refinement or a
     *               singularity check needs them), never kept or modified
     * @throws SingularMatrixException if the matrix is numerically singular: estimated condition number above
     *                                 {@link LuOptions#singularConditionThreshold()}, or a tiny pivot while perturbation
     *                                 is disabled
     * @throws NonFiniteValueException if a value is not finite or the elimination overflows
     * @throws IllegalArgumentException if the map belongs to another analysis or the value array is too short
     * @throws IllegalStateException if the factorization is closed
     */
    public void factorize(EntryMap map, double[] values) {
        checkOpen();
        Objects.requireNonNull(map);
        Objects.requireNonNull(values);
        if (map.owner != analysis.symbolic) {
            throw new IllegalArgumentException("Entry map of another analysis");
        }
        int nnz = map.pattern.nonZeroCount();
        if (values.length < nnz) {
            throw new IllegalArgumentException("Value array too short: " + values.length + " < " + nnz);
        }
        long start = System.nanoTime();
        factorized = false;
        snapshotValid = false;
        conditionEstimate = Double.NaN;
        if (!scaled || options.rescaleEveryFactorization() || map != scaledMap) {
            // scale factors depend on the pattern: recomputed after an entry map change (decision D18)
            computeScaling(map.pattern, values);
            scaled = true;
            scaledMap = map;
        }
        currentMap = map;
        int status = kernel.factorize(factors, map, values, options.perturbationThreshold(), options.perturbation());
        if (status != Factors.OK) {
            fail(start);
            if (status == Factors.TINY_PIVOT) {
                throw new SingularMatrixException("Singular matrix: pivot of block " + factors.failedBlock
                        + " below the threshold " + options.perturbationThreshold() + " (scaled) with perturbation disabled");
            }
            throw new NonFiniteValueException("Non-finite value in the factorization"
                    + (factors.failedBlock >= 0 ? " at the pivot of block " + factors.failedBlock : ""));
        }
        // perturbed pivots (static pivoting): correct them exactly, so that solves, the condition estimate and the
        // singularity verdict are those of the matrix rather than of its perturbed factors (beyond the rank cap, the
        // perturbed factors are used as they are, and refinement corrects what it can)
        correctionActive = false;
        if (factors.perturbed > 0 && factors.perturbed <= LowRankCorrection.MAX_RANK) {
            if (!factors.perturbations.prepare(kernelSolver)) {
                fail(start);
                throw new SingularMatrixException("Singular matrix: the correction of the " + factors.perturbed
                        + " perturbed pivots is singular (smallest scaled pivot " + factors.minPivot + ")");
            }
            correctionActive = true;
        }
        boolean check = factors.perturbed > 0 || factors.minPivot < options.singularPivotThreshold();
        refinementArmed = check
                || factors.maxL > options.maxLThreshold()
                || factors.reciprocalPivotGrowth() < options.rgrowthThreshold();
        if (refinementArmed || options.accuracyPolicy() == LuOptions.AccuracyPolicy.STRICT) {
            // refinement computes residuals with the values of this factorization, whatever the caller does later
            if (snapshot == null || snapshot.length < nnz) {
                snapshot = new double[nnz]; // first use, or a mapped pattern with more entries
            }
            System.arraycopy(values, 0, snapshot, 0, nnz);
            snapshotValid = true;
        }
        if (check) {
            // tiny or perturbed pivot: singular, or a bad static pivot of a regular matrix that refinement corrects
            // (requirement R46); the backward error cannot tell them apart, the condition number can
            // the estimate's refined solves are the only ones between the two reads of the failure counter
            long failuresBefore = counters.refinementFailures;
            conditionEstimate = estimateCondition(snapshot);
            if (factors.perturbed > LowRankCorrection.MAX_RANK && counters.refinementFailures > failuresBefore) {
                // beyond the correction's rank, the solves are those of the perturbed matrix: the estimate then
                // measures it rather than the matrix, and only the refinement of the estimate's solves can show that
                // the perturbations cannot be corrected (exactly singular matrices); without a robust fallback
                // factorization, report the matrix singular rather than return inaccurate solves (requirement R47).
                // Limit: a regular matrix with more than 8 bad static pivots whose refinement converges more slowly
                // than its budget is reported singular too, until the threshold-pivoting fallback exists. Otherwise
                // (no or correctable perturbations) the condition estimate decides.
                fail(start);
                throw new SingularMatrixException("Singular matrix: " + factors.perturbed + " perturbed pivots (more than "
                        + LowRankCorrection.MAX_RANK + " corrected) and refinement does not converge (smallest scaled pivot "
                        + factors.minPivot + ")");
            }
            if (!(conditionEstimate <= options.singularConditionThreshold())) {
                fail(start);
                throw new SingularMatrixException("Singular matrix: estimated condition number " + conditionEstimate
                        + " of the scaled matrix above " + options.singularConditionThreshold() + " (smallest scaled pivot "
                        + factors.minPivot + ", " + factors.perturbed + " perturbed pivots)");
            }
        }
        factorized = true;
        lastBackwardError = Double.NaN;
        lastRefinementSteps = 0;
        lastFactorizationNanos = System.nanoTime() - start;
        counters.factorizationNanos += lastFactorizationNanos;
        counters.factorizations++;
        if (refinementArmed) {
            counters.armedFactorizations++;
        }
        if (factors.perturbed > 0) {
            counters.perturbedFactorizations++;
        }
    }

    private void fail(long start) {
        // the kernel may have stopped early: clear its work vector, and recompute the scale factors next time
        Arrays.fill(factors.work, 0);
        scaled = false;
        snapshotValid = false;
        counters.failedFactorizations++;
        lastFactorizationNanos = System.nanoTime() - start;
        counters.factorizationNanos += lastFactorizationNanos;
    }

    /**
     * Power-of-2 row then column max-norm scale factors (decision D18 of the design): {@code r_i} brings the largest
     * magnitude of row {@code i} into {@code [1, 2)}, then {@code c_j} does the same for the columns of {@code R A}.
     * Multiplying by a power of 2 is exact, so the scaled magnitudes used for pivot choices and indicators are exactly
     * those of the equilibrated matrix. Zero or non-finite rows and columns get a factor 1.
     */
    private void computeScaling(CscPattern pattern, double[] values) {
        int n = pattern.n;
        int[] colStart = pattern.colStart;
        int[] rowIndex = pattern.rowIndex;
        // maxima of magnitudes taken on their raw bits, whose long order is the order of non-negative doubles: no
        // unpredictable branch, no latency chain of Math.max on doubles (half the time of the pass on RTE 6515). A NaN
        // gives a non-finite maximum (factor 1), and the factorization reports it.
        Arrays.fill(rowMaxBits, 0);
        for (int e = 0; e < colStart[n]; e++) {
            int i = rowIndex[e];
            rowMaxBits[i] = Math.max(rowMaxBits[i], Double.doubleToRawLongBits(Math.abs(values[e])));
        }
        for (int i = 0; i < n; i++) {
            rowScale[i] = powerOfTwoScale(Double.longBitsToDouble(rowMaxBits[i]));
        }
        for (int j = 0; j < n; j++) {
            long maxBits = 0;
            for (int e = colStart[j]; e < colStart[j + 1]; e++) {
                maxBits = Math.max(maxBits, Double.doubleToRawLongBits(Math.abs(values[e]) * rowScale[rowIndex[e]]));
            }
            double max = Double.longBitsToDouble(maxBits);
            colScale[j] = powerOfTwoScale(max);
            colMax[j] = max * colScale[j];
        }
        int[] columnOfSlot = analysis.columnOfSlot;
        int[] rowOfSlot = analysis.rowOfSlot;
        for (int slot = 0; slot < columnOfSlot.length; slot++) {
            int c = columnOfSlot[slot];
            if (c >= 0) {
                factors.rowScale[slot] = rowScale[rowOfSlot[slot]];
                factors.colScale[slot] = colScale[c];
                factors.colMaxScaled[slot] = colMax[c];
            } else {
                // padded unknown: unit diagonal
                factors.rowScale[slot] = 1;
                factors.colScale[slot] = 1;
                factors.colMaxScaled[slot] = 1;
            }
        }
    }

    static double powerOfTwoScale(double max) {
        if (!(max > 0) || !Double.isFinite(max)) {
            return 1;
        }
        // 2^-e built from its bits (biased exponent 1023 - e) rather than by Math.scalb, which is not an intrinsic and
        // made the scaling pass as slow as a factorization; e = 1023 would give a subnormal result
        int e = Math.getExponent(max);
        return e < Double.MAX_EXPONENT ? Double.longBitsToDouble((long) (Double.MAX_EXPONENT - e) << 52) : Math.scalb(1.0, -e);
    }

    /**
     * Solves {@code A x = b} in place, with refinement when the factorization armed it or the accuracy policy is
     * {@link LuOptions.AccuracyPolicy#STRICT}.
     *
     * @param b the right-hand side on entry, the solution on exit; at least {@code n} values (extra values untouched).
     *          Non-finite values give non-finite solutions, without exception.
     * @throws IllegalStateException if there is no valid factorization
     */
    public void solve(double[] b) {
        solve(b, false);
    }

    /**
     * Solves {@code A^T x = b} in place, with refinement as {@link #solve(double[])}.
     *
     * @param b the right-hand side on entry, the solution on exit; at least {@code n} values (extra values untouched)
     * @throws IllegalStateException if there is no valid factorization
     */
    public void solveTransposed(double[] b) {
        solve(b, true);
    }

    private void solve(double[] b, boolean transposed) {
        checkFactorized();
        Objects.requireNonNull(b);
        if (b.length < analysis.n) {
            throw new IllegalArgumentException("Vector too short: " + b.length + " < " + analysis.n);
        }
        long start = System.nanoTime();
        LuOptions.AccuracyPolicy policy = options.accuracyPolicy();
        if (policy == LuOptions.AccuracyPolicy.STRICT || policy == LuOptions.AccuracyPolicy.TRIGGERED && refinementArmed) {
            solveRefined(b, transposed);
        } else {
            solveUnrefined(b, transposed);
            lastBackwardError = Double.NaN;
            lastRefinementSteps = 0;
        }
        counters.solves++;
        if (transposed) {
            counters.transposedSolves++;
        }
        counters.solveNanos += System.nanoTime() - start;
    }

    /** Triangular solves only, through the slot permutation. */
    private void solveUnrefined(double[] b, boolean transposed) {
        // A x = b: equations are rows (b indexed by rows), unknowns are columns; A^T x = b: the opposite
        int[] in = transposed ? analysis.columnOfSlot : analysis.rowOfSlot;
        int[] out = transposed ? analysis.rowOfSlot : analysis.columnOfSlot;
        for (int slot = 0; slot < y.length; slot++) {
            int i = in[slot];
            y[slot] = i >= 0 ? b[i] : 0;
        }
        solveKernel(y, transposed);
        if (correctionActive) {
            factors.perturbations.apply(y, transposed);
        }
        for (int slot = 0; slot < y.length; slot++) {
            int i = out[slot];
            if (i >= 0) {
                b[i] = y[slot];
            }
        }
    }

    private void solveKernel(double[] v, boolean transposed) {
        if (transposed) {
            kernel.solveTransposed(factors, v);
        } else {
            kernel.solve(factors, v);
        }
    }

    /**
     * Solves {@code A X = B} (or {@code A^T X = B}) in place for several dense right-hand sides (decision D30 of the
     * design). They are solved by panels of {@link LuOptions#panelWidth()} columns gathered into an interleaved
     * workspace, so that the factors are read once per panel; each column goes through the operations of
     * {@link #solve(double[])} in the same order, so the results are bitwise those of single solves (also when the
     * factorization armed refinement, or with perturbed pivots, where the columns are solved one by one).
     *
     * @param b the right-hand sides on entry, the solutions on exit, at least {@code columns * n} values
     * @param columns number of right-hand sides
     * @param layout layout of {@code b}
     * @param transposed whether to solve with {@code A^T}
     * @throws IllegalStateException if there is no valid factorization
     * @throws IllegalArgumentException if the array is too short or {@code columns} negative
     */
    public void solve(double[] b, int columns, RhsLayout layout, boolean transposed) {
        checkFactorized();
        Objects.requireNonNull(b);
        Objects.requireNonNull(layout);
        int n = analysis.n;
        if (columns < 0 || b.length < (long) columns * n) {
            throw new IllegalArgumentException("Invalid number of right-hand sides " + columns + " for an array of " + b.length);
        }
        if (columns == 0) {
            return;
        }
        LuOptions.AccuracyPolicy policy = options.accuracyPolicy();
        boolean oneByOne = policy == LuOptions.AccuracyPolicy.STRICT || policy == LuOptions.AccuracyPolicy.TRIGGERED && refinementArmed
                || correctionActive;
        if (oneByOne) {
            // refinement and the perturbation correction work on single vectors
            if (column == null) {
                column = new double[n];
            }
            for (int c = 0; c < columns; c++) {
                gatherColumn(b, columns, layout, c, n);
                solve(column, transposed);
                scatterColumn(b, columns, layout, c, n);
            }
            return;
        }
        long start = System.nanoTime();
        int width = options.panelWidth();
        int slots = y.length;
        if (panel == null) {
            panel = new double[slots * width];
        }
        // caller indices visited in increasing order: sequential reads and writes of b, one slot of the panel each
        int[] slotOfIn = transposed ? analysis.slotOfColumn : analysis.slotOfRow;
        int[] slotOfOut = transposed ? analysis.slotOfRow : analysis.slotOfColumn;
        boolean columnMajor = layout == RhsLayout.COLUMN_MAJOR;
        for (int c0 = 0; c0 < columns; c0 += width) {
            int w = Math.min(width, columns - c0);
            if (analysis.paddingCount() > 0) {
                // padded unknowns: zero right-hand side
                for (int slot = 0; slot < slots; slot++) {
                    if (analysis.columnOfSlot[slot] < 0) {
                        Arrays.fill(panel, slot * w, slot * w + w, 0);
                    }
                }
            }
            for (int i = 0; i < n; i++) {
                int o = slotOfIn[i] * w;
                if (columnMajor) {
                    for (int r = 0; r < w; r++) {
                        panel[o + r] = b[(c0 + r) * n + i];
                    }
                } else {
                    System.arraycopy(b, i * columns + c0, panel, o, w);
                }
            }
            if (transposed) {
                kernel.solvePanelTransposed(factors, panel, w);
            } else {
                kernel.solvePanel(factors, panel, w);
            }
            for (int i = 0; i < n; i++) {
                int o = slotOfOut[i] * w;
                if (columnMajor) {
                    for (int r = 0; r < w; r++) {
                        b[(c0 + r) * n + i] = panel[o + r];
                    }
                } else {
                    System.arraycopy(panel, o, b, i * columns + c0, w);
                }
            }
        }
        lastBackwardError = Double.NaN;
        lastRefinementSteps = 0;
        counters.solves += columns;
        if (transposed) {
            counters.transposedSolves += columns;
        }
        counters.solveNanos += System.nanoTime() - start;
    }

    private static int index(RhsLayout layout, int i, int c, int columns, int n) {
        return layout == RhsLayout.COLUMN_MAJOR ? c * n + i : i * columns + c;
    }

    private void gatherColumn(double[] b, int columns, RhsLayout layout, int c, int n) {
        for (int i = 0; i < n; i++) {
            column[i] = b[index(layout, i, c, columns, n)];
        }
    }

    private void scatterColumn(double[] b, int columns, RhsLayout layout, int c, int n) {
        for (int i = 0; i < n; i++) {
            b[index(layout, i, c, columns, n)] = column[i];
        }
    }

    /**
     * Solves {@code A x = b} (or {@code A^T x = b}) for a sparse right-hand side and returns selected entries of the
     * solution only (decisions D31 and D43 of the design: the primary path of sensitivity analysis).
     * <p>
     * The forward solve runs on the blocks reached by the right-hand side, the union of the elimination tree paths from
     * its blocks to the roots, and the backward solve on the union of the paths from the requested blocks: the other
     * entries of the solution are not computed. Each computed entry goes through the same operations, in the same
     * order, as in a dense solve, so the outputs are bitwise equal to the corresponding entries of
     * {@link #solve(double[])} (up to the sign of exact zeros). When the factorization armed refinement (or with the
     * {@link LuOptions.AccuracyPolicy#STRICT} policy), or when perturbed pivots are corrected, the solve is done densely
     * through {@link #solve(double[])} or {@link #solveTransposed(double[])} (refinement needs the full residual) and
     * the outputs extracted from it.
     *
     * @param rhsIndex indices of the non-zeros of {@code b} (rows of {@code A} for {@code A x = b}, columns for
     *                 {@code A^T x = b}); duplicates are summed
     * @param rhsValue values of the non-zeros
     * @param rhsCount number of non-zeros
     * @param outIndex indices of the requested entries of {@code x} (columns of {@code A} for {@code A x = b}, rows for
     *                 {@code A^T x = b}), in any order, duplicates allowed
     * @param outCount number of requested entries
     * @param out receives {@code x[outIndex[k]]} at {@code out[k]}
     * @param transposed whether to solve {@code A^T x = b}
     * @throws IllegalStateException if there is no valid factorization
     * @throws IllegalArgumentException if an index is out of range or an array too short
     */
    public void solveSparse(int[] rhsIndex, double[] rhsValue, int rhsCount, int[] outIndex, int outCount, double[] out, boolean transposed) {
        checkFactorized();
        checkSparseArguments(rhsIndex, rhsValue, 0, rhsCount, outIndex, outCount, out, outCount);
        solveSparseColumn(rhsIndex, rhsValue, 0, rhsCount, outIndex, outCount, out, 0, transposed);
    }

    /**
     * Batched {@link #solveSparse(int[], double[], int, int[], int, double[], boolean)}: several sparse right-hand
     * sides given column by column (compressed columns), the same requested entries for all.
     *
     * @param rhsStart start of each right-hand side in {@code rhsIndex} and {@code rhsValue}, {@code rhsColumns + 1}
     *                 values, non-decreasing
     * @param rhsColumns number of right-hand sides
     * @param out receives {@code x_r[outIndex[k]]} at {@code out[r * outCount + k]} for right-hand side {@code r}
     * @throws IllegalStateException if there is no valid factorization
     * @throws IllegalArgumentException if an index is out of range or an array too short
     */
    public void solveSparse(int[] rhsStart, int[] rhsIndex, double[] rhsValue, int rhsColumns, int[] outIndex, int outCount, double[] out,
                            boolean transposed) {
        checkFactorized();
        Objects.requireNonNull(rhsStart);
        if (rhsColumns < 0 || rhsStart.length < rhsColumns + 1) {
            throw new IllegalArgumentException("Invalid number of right-hand sides: " + rhsColumns);
        }
        for (int r = 0; r < rhsColumns; r++) {
            if (rhsStart[r] < 0 || rhsStart[r + 1] < rhsStart[r]) {
                throw new IllegalArgumentException("Right-hand side starts decrease at " + r);
            }
        }
        int start = rhsColumns > 0 ? rhsStart[0] : 0;
        int end = rhsColumns > 0 ? rhsStart[rhsColumns] : 0;
        checkSparseArguments(rhsIndex, rhsValue, start, end, outIndex, outCount, out, (long) rhsColumns * outCount);
        for (int r = 0; r < rhsColumns; r++) {
            solveSparseColumn(rhsIndex, rhsValue, rhsStart[r], rhsStart[r + 1], outIndex, outCount, out, r * outCount, transposed);
        }
    }

    private void checkSparseArguments(int[] rhsIndex, double[] rhsValue, int rhsFrom, int rhsTo, int[] outIndex, int outCount, double[] out,
                                      long outSize) {
        Objects.requireNonNull(rhsIndex);
        Objects.requireNonNull(rhsValue);
        Objects.requireNonNull(outIndex);
        Objects.requireNonNull(out);
        int n = analysis.n;
        if (rhsFrom < 0 || rhsTo < rhsFrom || rhsIndex.length < rhsTo || rhsValue.length < rhsTo) {
            throw new IllegalArgumentException("Right-hand side arrays too short or negative count");
        }
        if (outCount < 0 || outIndex.length < outCount || out.length < outSize) {
            throw new IllegalArgumentException("Output arrays too short or negative count");
        }
        for (int q = rhsFrom; q < rhsTo; q++) {
            if (rhsIndex[q] < 0 || rhsIndex[q] >= n) {
                throw new IllegalArgumentException("Right-hand side index out of range: " + rhsIndex[q]);
            }
        }
        for (int k = 0; k < outCount; k++) {
            if (outIndex[k] < 0 || outIndex[k] >= n) {
                throw new IllegalArgumentException("Output index out of range: " + outIndex[k]);
            }
        }
    }

    private void solveSparseColumn(int[] rhsIndex, double[] rhsValue, int rhsFrom, int rhsTo, int[] outIndex, int outCount, double[] out,
                                   int outOffset, boolean transposed) {
        int n = analysis.n;
        LuOptions.AccuracyPolicy policy = options.accuracyPolicy();
        if (policy == LuOptions.AccuracyPolicy.STRICT || policy == LuOptions.AccuracyPolicy.TRIGGERED && refinementArmed || correctionActive) {
            // refinement and the perturbation correction work on full vectors: dense solve, then extraction
            if (sparseDense == null) {
                sparseDense = new double[n];
            }
            Arrays.fill(sparseDense, 0);
            for (int q = rhsFrom; q < rhsTo; q++) {
                sparseDense[rhsIndex[q]] += rhsValue[q];
            }
            solve(sparseDense, transposed);
            for (int k = 0; k < outCount; k++) {
                out[outOffset + k] = sparseDense[outIndex[k]];
            }
            counters.sparseSolves++;
            return;
        }
        long start = System.nanoTime();
        ensureSparseWorkspaces();
        int[] inSlot = transposed ? analysis.slotOfColumn : analysis.slotOfRow;
        int[] outSlot = transposed ? analysis.slotOfRow : analysis.slotOfColumn;
        for (int q = rhsFrom; q < rhsTo; q++) {
            sparseY[inSlot[rhsIndex[q]]] += rhsValue[q];
        }
        int forwardCount = treePaths(rhsIndex, rhsFrom, rhsTo, inSlot, forwardBlocks);
        int backwardCount = treePaths(outIndex, 0, outCount, outSlot, backwardBlocks);
        if (transposed) {
            kernel.forwardDUT(factors, sparseY, forwardBlocks, forwardCount);
            kernel.backwardLT(factors, sparseY, backwardBlocks, backwardCount);
        } else {
            kernel.forwardL(factors, sparseY, forwardBlocks, forwardCount);
            kernel.backwardDU(factors, sparseY, backwardBlocks, backwardCount);
        }
        for (int k = 0; k < outCount; k++) {
            out[outOffset + k] = sparseY[outSlot[outIndex[k]]];
        }
        // back to an all-zero vector: only the blocks of both path unions were written
        int s = analysis.s;
        clearBlocks(forwardBlocks, forwardCount, s);
        clearBlocks(backwardBlocks, backwardCount, s);
        lastBackwardError = Double.NaN;
        lastRefinementSteps = 0;
        counters.solves++;
        counters.sparseSolves++;
        if (transposed) {
            counters.transposedSolves++;
        }
        counters.solveNanos += System.nanoTime() - start;
    }

    private void clearBlocks(int[] blocks, int count, int s) {
        for (int t = 0; t < count; t++) {
            int o = s * blocks[t];
            for (int i = 0; i < s; i++) {
                sparseY[o + i] = 0;
            }
        }
    }

    private void ensureSparseWorkspaces() {
        if (sparseY == null) {
            int nb = analysis.blockCount;
            sparseY = new double[analysis.s * nb];
            blockMark = new int[nb];
            forwardBlocks = new int[nb];
            backwardBlocks = new int[nb];
        }
    }

    /**
     * Writes into {@code blocks}, increasing, the union of the elimination tree paths from the blocks of the given
     * caller indices to the roots, and returns its size. With a symmetric block pattern, this is the reach of the
     * indices in both triangles: no depth-first search is needed.
     */
    private int treePaths(int[] index, int from, int to, int[] slotOf, int[] blocks) {
        if (++markStamp == Integer.MAX_VALUE) {
            Arrays.fill(blockMark, 0);
            markStamp = 1;
        }
        int[] parent = analysis.symbolic.parent;
        int shift = analysis.s - 1; // block of a slot: slot >> shift (s is 1 or 2)
        int count = 0;
        int min = Integer.MAX_VALUE;
        for (int q = from; q < to; q++) {
            int b = slotOf[index[q]] >> shift;
            min = Math.min(min, b);
            for (int k = b; k != -1 && blockMark[k] != markStamp; k = parent[k]) {
                blockMark[k] = markStamp;
                blocks[count++] = k;
            }
        }
        if (count <= 64) {
            // insertion sort of a short union
            for (int i = 1; i < count; i++) {
                int v = blocks[i];
                int j = i - 1;
                while (j >= 0 && blocks[j] > v) {
                    blocks[j + 1] = blocks[j];
                    j--;
                }
                blocks[j + 1] = v;
            }
        } else {
            // long union: scan the marks above its smallest block (no allocation, unlike a library sort)
            count = 0;
            for (int k = min; k < blockMark.length; k++) {
                if (blockMark[k] == markStamp) {
                    blocks[count++] = k;
                }
            }
        }
        return count;
    }

    /** Pattern of the values of the last factorization (that of the analysis before the first one). */
    private CscPattern currentPattern() {
        return currentMap != null ? currentMap.pattern : analysis.entryMap.pattern;
    }

    private void ensureRefinementWorkspaces() {
        if (rhs == null) {
            int n = analysis.n;
            rhs = new double[n];
            residual = new double[n];
            denominator = new double[n];
            rowAbsSum = new double[n];
            candidate = new double[n];
            correction = new double[n];
        }
    }

    /**
     * Fixed-precision iterative refinement (decision D24 of the design): {@code x += solve(b - A x)} while the
     * componentwise backward error on the original matrix decreases by at least a factor 2, until it reaches
     * {@link #REFINEMENT_TARGET} or the step budget is spent. A step that does not decrease it is discarded.
     */
    private void solveRefined(double[] x, boolean transposed) {
        ensureRefinementWorkspaces();
        int n = analysis.n;
        System.arraycopy(x, 0, rhs, 0, n);
        solveUnrefined(x, transposed);
        double berr = backwardError(snapshot, x, rhs, transposed, residual);
        int budget = factors.perturbed > 0 ? options.refinementMaxStepsPerturbed() : options.refinementMaxSteps();
        int steps = 0;
        while (berr > REFINEMENT_TARGET && steps < budget) {
            System.arraycopy(residual, 0, correction, 0, n);
            solveUnrefined(correction, transposed);
            for (int i = 0; i < n; i++) {
                candidate[i] = x[i] + correction[i];
            }
            double candidateBerr = backwardError(snapshot, candidate, rhs, transposed, residual);
            steps++;
            if (!(candidateBerr < berr)) {
                break;
            }
            System.arraycopy(candidate, 0, x, 0, n);
            boolean stagnating = candidateBerr > berr / 2;
            berr = candidateBerr;
            if (stagnating) {
                break;
            }
        }
        lastBackwardError = berr;
        lastRefinementSteps = steps;
        counters.refinedSolves++;
        counters.refinementSteps += steps;
        if (!(berr <= REFINEMENT_FAILURE)) {
            counters.refinementFailures++;
        }
    }

    /**
     * Componentwise backward error of {@code x} for {@code op(A) x = b} (requirement R40), also leaving the residual
     * {@code b - op(A) x} in {@code r}: {@code max_i |r_i| / (|A| |x| + |b|)_i}, where rows whose denominator is
     * below {@code 1000 n eps} times their normwise one {@code ||A_i||_inf ||x||_inf + |b_i|} use the latter instead
     * (Arioli, Demmel and Duff, 1989: e.g. a voltage target row with {@code x_i = b_i = 0} would otherwise give a
     * meaningless ratio). Plain double arithmetic: resolves backward errors down to about 1e-16.
     */
    private double backwardError(double[] values, double[] x, double[] b, boolean transposed, double[] r) {
        CscPattern pattern = currentPattern();
        int n = pattern.n;
        int[] colStart = pattern.colStart;
        int[] rowIndex = pattern.rowIndex;
        if (transposed) {
            for (int j = 0; j < n; j++) {
                double s = b[j];
                double den = 0;
                double sum = 0;
                for (int e = colStart[j]; e < colStart[j + 1]; e++) {
                    double a = values[e];
                    double xi = x[rowIndex[e]];
                    s -= a * xi;
                    den += Math.abs(a) * Math.abs(xi);
                    sum += Math.abs(a);
                }
                r[j] = s;
                denominator[j] = den;
                rowAbsSum[j] = sum;
            }
        } else {
            System.arraycopy(b, 0, r, 0, n);
            Arrays.fill(denominator, 0);
            Arrays.fill(rowAbsSum, 0);
            for (int j = 0; j < n; j++) {
                double xj = x[j];
                double absXj = Math.abs(xj);
                for (int e = colStart[j]; e < colStart[j + 1]; e++) {
                    int i = rowIndex[e];
                    double a = values[e];
                    r[i] -= a * xj;
                    denominator[i] += Math.abs(a) * absXj;
                    rowAbsSum[i] += Math.abs(a);
                }
            }
        }
        double xNorm = 0;
        for (int i = 0; i < n; i++) {
            xNorm = Math.max(xNorm, Math.abs(x[i]));
        }
        double factor = 1000 * n * 0x1.0p-52;
        double berr = 0;
        for (int i = 0; i < n; i++) {
            double ri = Math.abs(r[i]);
            if (ri != 0 || Double.isNaN(r[i])) {
                double den = denominator[i] + Math.abs(b[i]);
                double rowNormwise = rowAbsSum[i] * xNorm + Math.abs(b[i]);
                if (den < factor * rowNormwise) {
                    den = rowNormwise;
                }
                double ratio = ri / den;
                berr = ratio > berr || Double.isNaN(ratio) ? ratio : berr;
            }
        }
        return berr;
    }

    /**
     * Returns the componentwise backward error of a solution (requirement R40), computed in double precision.
     *
     * @param values values in entry order of the pattern of the last factorization (the analysed pattern before any)
     * @param x the solution
     * @param b the right-hand side
     * @param transposed whether {@code x} solves {@code A^T x = b} rather than {@code A x = b}
     * @throws IllegalArgumentException if an array is too short
     */
    public double backwardError(double[] values, double[] x, double[] b, boolean transposed) {
        checkOpen();
        int n = analysis.n;
        if (values.length < currentPattern().nonZeroCount() || x.length < n || b.length < n) {
            throw new IllegalArgumentException("Array too short");
        }
        ensureRefinementWorkspaces();
        return backwardError(values, x, b, transposed, residual);
    }

    /**
     * Returns an estimate of the 1-norm condition number of the equilibrated matrix {@code R A C} (requirement R19):
     * Hager-Higham estimate of {@code ||(R A C)^-1||_1}, from 2 to 6 pairs of solves (refined when the factorization
     * armed refinement), times {@code ||R A C||_1}. A lower bound, usually within a factor 3. Costs a few solves;
     * allocates only at the first call.
     * <p>
     * The condition number depends on the row and column scaling while singularity does not: a regular matrix with
     * rows and columns scaled over many orders of magnitude has a large condition number unless the scaling is undone,
     * and max-norm equilibration does not always undo it (random regular matrices with factors 1e-8..1e8 kept condition
     * numbers up to 8e14 after it). {@code R} and {@code C} start from the power-of-2 factors of the factorization and
     * are refined by iterated 1-norm equilibration (D. Ruiz, "A scaling algorithm to equilibrate both rows and columns
     * norms in matrices", RAL-TR-2001-034, 2001: each pass divides every row and column by the square root of its
     * 1-norm). For fully indecomposable matrices it converges to the doubly stochastic scaling of {@code |A|}, which is
     * unique (Sinkhorn and Knopp, 1967), so that the estimate does not depend on how the caller scaled its matrix.
     * Jacobians with voltage target rows (a single entry) are not fully indecomposable, but the iteration still reaches
     * the 10% criterion in 16 to 24 passes on the RTE 1888 and 6515 matrices, and random matrices scaled by factors
     * over 16 orders of magnitude get estimates of at most 3.5e7.
     *
     * @param values values of the last factorization, in entry order of its pattern
     * @throws IllegalStateException if there is no valid factorization
     * @throws IllegalArgumentException if the value array is too short
     */
    public double conditionEstimate(double[] values) {
        checkFactorized();
        if (values.length < currentPattern().nonZeroCount()) {
            throw new IllegalArgumentException("Value array too short");
        }
        // the estimate's internal solves must not replace the diagnostics of the caller's last solve
        double berr = lastBackwardError;
        int steps = lastRefinementSteps;
        double estimate = estimateCondition(values);
        lastBackwardError = berr;
        lastRefinementSteps = steps;
        return estimate;
    }

    private double estimateCondition(double[] values) {
        ensureRefinementWorkspaces();
        int n = analysis.n;
        if (estimatorX == null) {
            estimatorX = new double[n];
            estimatorZ = new double[n];
            estimatorSign = new double[n];
            estimatorRowScale = new double[n];
            estimatorColScale = new double[n];
        }
        counters.conditionEstimates++;
        equilibrate(values);
        CscPattern pattern = currentPattern();
        double norm = 0;
        for (int j = 0; j < n; j++) {
            double sum = 0;
            for (int e = pattern.colStart[j]; e < pattern.colStart[j + 1]; e++) {
                sum += Math.abs(values[e]) * estimatorRowScale[pattern.rowIndex[e]];
            }
            norm = Math.max(norm, sum * estimatorColScale[j]);
        }
        return norm * ConditionEstimator.inverseNorm1(n, scaledSolver, estimatorX, estimatorZ, estimatorSign);
    }

    /**
     * Iterated 1-norm equilibration (Ruiz): passes dividing every row and every column by the square root of its
     * current 1-norm, computed from the same scaled matrix, until all 1-norms are within 10% of 1 or the iteration cap.
     */
    private void equilibrate(double[] values) {
        CscPattern pattern = currentPattern();
        int n = pattern.n;
        System.arraycopy(rowScale, 0, estimatorRowScale, 0, n);
        System.arraycopy(colScale, 0, estimatorColScale, 0, n);
        double[] rowNorms = residual; // workspaces free during the estimate's setup
        double[] colNorms = denominator;
        for (int iteration = 0; iteration < MAX_EQUILIBRATION_ITERATIONS; iteration++) {
            Arrays.fill(rowNorms, 0, n, 0.0);
            for (int j = 0; j < n; j++) {
                double sum = 0;
                for (int e = pattern.colStart[j]; e < pattern.colStart[j + 1]; e++) {
                    int i = pattern.rowIndex[e];
                    double a = Math.abs(values[e]) * estimatorRowScale[i] * estimatorColScale[j];
                    sum += a;
                    rowNorms[i] += a;
                }
                colNorms[j] = sum;
            }
            boolean converged = true;
            for (int k = 0; k < n; k++) {
                converged &= isNearOne(rowNorms[k]) && isNearOne(colNorms[k]);
            }
            if (converged) {
                break;
            }
            for (int k = 0; k < n; k++) {
                if (rowNorms[k] > 0 && Double.isFinite(rowNorms[k])) {
                    estimatorRowScale[k] /= Math.sqrt(rowNorms[k]);
                }
                if (colNorms[k] > 0 && Double.isFinite(colNorms[k])) {
                    estimatorColScale[k] /= Math.sqrt(colNorms[k]);
                }
            }
        }
    }

    /** Whether a 1-norm is within 10% of 1 (or zero: an empty row or column cannot be equilibrated). */
    private static boolean isNearOne(double norm) {
        return norm == 0 || Math.abs(norm - 1) <= 0.1;
    }

    /**
     * {@code v <- (R A C)^-1 v = C^-1 A^-1 R^-1 v}, or {@code v <- (R A C)^-T v = R^-1 A^-T C^-1 v}, with the scale
     * factors of the condition estimate, through refined solves when refinement is armed.
     */
    private void solveScaled(double[] v, boolean transposed) {
        int n = analysis.n;
        double[] before = transposed ? estimatorColScale : estimatorRowScale;
        double[] after = transposed ? estimatorRowScale : estimatorColScale;
        for (int i = 0; i < n; i++) {
            v[i] /= before[i];
        }
        if (refinementArmed && snapshotValid) {
            solveRefined(v, transposed);
        } else {
            solveUnrefined(v, transposed);
        }
        for (int i = 0; i < n; i++) {
            v[i] /= after[i];
        }
    }

    /**
     * Returns the componentwise backward error of the last solve when it was checked (refined solves), NaN otherwise.
     */
    public double lastBackwardError() {
        return lastBackwardError;
    }

    /**
     * Returns the number of refinement steps of the last solve (0 when it was not refined).
     */
    public int lastRefinementSteps() {
        return lastRefinementSteps;
    }

    /**
     * Returns the indicators of the last successful factorization.
     *
     * @throws IllegalStateException if there is no valid factorization
     */
    public FactorizationReport report() {
        checkFactorized();
        return new FactorizationReport(factors.minPivot, factors.maxL, factors.reciprocalPivotGrowth(), factors.swaps,
                factors.perturbed, refinementArmed, conditionEstimate, lastFactorizationNanos);
    }

    /**
     * Returns the live cumulative counters of this factorization.
     */
    public LuCounters counters() {
        return counters;
    }

    /**
     * Returns the analysis this factorization belongs to.
     */
    public LuAnalysis analysis() {
        return analysis;
    }

    /**
     * Releases the factorization: any later use except {@link #close()} throws {@link IllegalStateException}.
     */
    @Override
    public void close() {
        closed = true;
        factorized = false;
    }

    private void checkOpen() {
        if (closed) {
            throw new IllegalStateException("Factorization closed");
        }
    }

    private void checkFactorized() {
        checkOpen();
        if (!factorized) {
            throw new IllegalStateException("No valid factorization: factorize first");
        }
    }
}
