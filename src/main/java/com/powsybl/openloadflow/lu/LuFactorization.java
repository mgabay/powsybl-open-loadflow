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
 * Workspaces are allocated at creation: factorizations and solves allocate nothing.
 * <p>
 * Not thread-safe: use one instance per thread (instances of the same analysis are independent).
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
public final class LuFactorization implements AutoCloseable {

    private final LuAnalysis analysis;

    private final LuOptions options;

    private final NumericKernel kernel;

    private final Factors factors;

    private final LuCounters counters = new LuCounters();

    /** Solve vector in slot numbering. */
    private final double[] y;

    // scaling workspaces in caller numbering
    private final double[] rowMax;
    private final double[] rowScale;
    private final double[] colScale;

    private boolean scaled;

    private boolean factorized;

    private boolean closed;

    private boolean refinementArmed;

    private long lastFactorizationNanos;

    LuFactorization(LuAnalysis analysis) {
        this.analysis = analysis;
        this.options = analysis.options;
        if (analysis.s != 1) {
            throw new UnsupportedOperationException("The 2x2 block kernel is not available yet: use LuOptions.KernelSelection.SCALAR");
        }
        this.kernel = new Block1Kernel();
        this.factors = new Factors(analysis.symbolic, analysis.s);
        this.y = new double[analysis.s * analysis.blockCount];
        this.rowMax = new double[analysis.n];
        this.rowScale = new double[analysis.n];
        this.colScale = new double[analysis.n];
    }

    /**
     * Computes the numeric factorization of new values.
     *
     * @param map the entry map of the analysis
     * @param values values of the caller pattern in entry order; read during the call, never kept or modified
     * @throws SingularMatrixException if a pivot is tiny while perturbation is disabled
     * @throws NonFiniteValueException if a value is not finite or the elimination overflows
     * @throws IllegalArgumentException if the map is not the one of the analysis or the value array is too short
     * @throws IllegalStateException if the factorization is closed
     */
    public void factorize(EntryMap map, double[] values) {
        checkOpen();
        Objects.requireNonNull(map);
        Objects.requireNonNull(values);
        if (map != analysis.entryMap) {
            throw new IllegalArgumentException("Entry map of another analysis");
        }
        if (values.length < map.pattern.nonZeroCount()) {
            throw new IllegalArgumentException("Value array too short: " + values.length + " < " + map.pattern.nonZeroCount());
        }
        long start = System.nanoTime();
        factorized = false;
        if (!scaled || options.rescaleEveryFactorization()) {
            computeScaling(map.pattern, values);
            scaled = true;
        }
        int status = kernel.factorize(factors, map, values, options.perturbationThreshold(), options.perturbation());
        lastFactorizationNanos = System.nanoTime() - start;
        counters.factorizationNanos += lastFactorizationNanos;
        if (status != Factors.OK) {
            fail();
            if (status == Factors.TINY_PIVOT) {
                throw new SingularMatrixException("Singular matrix: pivot of block " + factors.failedBlock
                        + " below the threshold " + options.perturbationThreshold() + " (scaled) with perturbation disabled");
            }
            throw new NonFiniteValueException("Non-finite value in the factorization"
                    + (factors.failedBlock >= 0 ? " at the pivot of block " + factors.failedBlock : ""));
        }
        refinementArmed = factors.perturbed > 0
                || factors.maxL > options.maxLThreshold()
                || factors.reciprocalPivotGrowth() < options.rgrowthThreshold();
        factorized = true;
        counters.factorizations++;
        if (refinementArmed) {
            counters.armedFactorizations++;
        }
        if (factors.perturbed > 0) {
            counters.perturbedFactorizations++;
        }
    }

    private void fail() {
        // the kernel stopped early: clear its work vector, and recompute the scale factors next time
        Arrays.fill(factors.work, 0);
        scaled = false;
        counters.failedFactorizations++;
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
        Arrays.fill(rowMax, 0);
        for (int e = 0; e < colStart[n]; e++) {
            double a = Math.abs(values[e]);
            if (a > rowMax[rowIndex[e]]) {
                rowMax[rowIndex[e]] = a;
            }
        }
        for (int i = 0; i < n; i++) {
            rowScale[i] = powerOfTwoScale(rowMax[i]);
        }
        for (int j = 0; j < n; j++) {
            double max = 0;
            for (int e = colStart[j]; e < colStart[j + 1]; e++) {
                double a = Math.abs(values[e]) * rowScale[rowIndex[e]];
                if (a > max) {
                    max = a;
                }
            }
            colScale[j] = powerOfTwoScale(max);
            rowMax[j] = max * colScale[j]; // reused for the scaled column maxima
        }
        int[] columnOfSlot = analysis.columnOfSlot;
        int[] rowOfSlot = analysis.rowOfSlot;
        for (int slot = 0; slot < columnOfSlot.length; slot++) {
            int c = columnOfSlot[slot];
            if (c >= 0) {
                factors.rowScale[slot] = rowScale[rowOfSlot[slot]];
                factors.colScale[slot] = colScale[c];
                factors.colMaxScaled[slot] = rowMax[c];
            } else {
                // padded unknown: unit diagonal
                factors.rowScale[slot] = 1;
                factors.colScale[slot] = 1;
                factors.colMaxScaled[slot] = 1;
            }
        }
    }

    private static double powerOfTwoScale(double max) {
        return max > 0 && Double.isFinite(max) ? Math.scalb(1.0, -Math.getExponent(max)) : 1;
    }

    /**
     * Solves {@code A x = b} in place.
     *
     * @param b the right-hand side on entry, the solution on exit; at least {@code n} values (extra values untouched).
     *          Non-finite values give non-finite solutions, without exception.
     * @throws IllegalStateException if there is no valid factorization
     */
    public void solve(double[] b) {
        solve(b, false);
    }

    /**
     * Solves {@code A^T x = b} in place.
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
        // A x = b: equations are rows (b indexed by rows), unknowns are columns; A^T x = b: the opposite
        int[] in = transposed ? analysis.columnOfSlot : analysis.rowOfSlot;
        int[] out = transposed ? analysis.rowOfSlot : analysis.columnOfSlot;
        for (int slot = 0; slot < y.length; slot++) {
            int i = in[slot];
            y[slot] = i >= 0 ? b[i] : 0;
        }
        if (transposed) {
            kernel.solveTransposed(factors, y);
        } else {
            kernel.solve(factors, y);
        }
        for (int slot = 0; slot < y.length; slot++) {
            int i = out[slot];
            if (i >= 0) {
                b[i] = y[slot];
            }
        }
        counters.solves++;
        if (transposed) {
            counters.transposedSolves++;
        }
        counters.solveNanos += System.nanoTime() - start;
    }

    /**
     * Returns the indicators of the last successful factorization.
     *
     * @throws IllegalStateException if there is no valid factorization
     */
    public FactorizationReport report() {
        checkFactorized();
        return new FactorizationReport(factors.minPivot, factors.maxL, factors.reciprocalPivotGrowth(), factors.swaps,
                factors.perturbed, refinementArmed, lastFactorizationNanos);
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
