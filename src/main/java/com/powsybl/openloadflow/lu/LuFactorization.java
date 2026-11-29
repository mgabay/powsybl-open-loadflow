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
 *     them);</li>
 *     <li>when a refined solve still misses {@value #REFINEMENT_FAILURE}, the factorization is replaced, for its values,
 *     by a sparse LU with threshold partial pivoting ({@link PivotingLu}, decision D23), used by the solves until the
 *     next factorization (reported as {@link FactorizationReport.Kind#FALLBACK}; it allocates, the one exception to
 *     the allocation-free steady state);</li>
 *     <li>whenever refinement is armed (a pivot perturbed, the smallest scaled pivot below
 *     {@link LuOptions#singularPivotThreshold()}, or growth indicators beyond their thresholds: a large growth can turn
 *     an exactly zero pivot into rounding noise above the pivot thresholds), the 1-norm condition number of the
 *     scaled matrix is estimated with these corrected (and refined) solves, and the matrix is reported singular above
 *     {@link LuOptions#singularConditionThreshold()}, or when the correction itself is singular;</li>
 *     <li>the static factorization does not decide alone when it is doubtful (decision D57): a singular verdict with
 *     perturbed pivots (a static pairing that no longer suits the values gives factors with a large growth, whose
 *     errors reach the correction and the estimate), a regular verdict whose estimate the growth makes unreliable
 *     ({@link #ESTIMATE_RELIABILITY}), or an elimination of finite values that overflows. The fallback then factorizes
 *     the same values and decides: singular if it finds no pivot or if the condition estimate with its solves exceeds
 *     the threshold, otherwise it is used as above. After {@value #STICKY_RESCUES} consecutive overruled singular
 *     verdicts on an entry map, its factorizations with perturbed pivots go to the fallback directly.</li>
 * </ul>
 * Workspaces are allocated at creation or at first use: in steady state, factorizations and solves allocate nothing
 * (except the fallback).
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

    /** Unit roundoff of double precision. */
    private static final double EPS = 0x1.0p-53;

    /**
     * Refinement is also armed when the product of the two growth indicators, {@code maxScaledL / reciprocalPivotGrowth}
     * (about the ratio of {@code |L| |U|} to {@code |A|}, which bounds the backward error of the solves), exceeds this
     * value, although each is within its own threshold: a 6x6 matrix with {@code maxL} 365 and {@code rgrowth} 0.0158
     * (product 2.3e4) had unrefined backward errors of 5.5e-11 (adversarial review of phase 1). On the 477 dumped RTE
     * solves, this arms one more solve (19 instead of 18).
     */
    static final double COMBINED_GROWTH_THRESHOLD = 1e4;

    /**
     * Factor between the rounding noise of the capacitance of the perturbation correction ({@code eps} times the growth
     * of the factors) and the smallest capacitance pivot accepted (see {@link LowRankCorrection#prepare}); a smaller
     * pivot is a singular verdict, which the fallback then decides (decision D57).
     */
    static final double CAPACITANCE_NOISE_MARGIN = 1e4;

    /**
     * Bound on {@code eps x growth x conditionEstimate}, the relative accuracy of the solves of a static factorization
     * before refinement, above which its regular verdict is not trusted and the fallback decides: the estimate is then
     * computed from solves that may not even have one correct digit. Real Open Load Flow Jacobians (477 dumped solves)
     * stay below 0.1 (stressed diverging Newton iterates, estimates up to 2.7e10); an exactly singular matrix with a
     * growth of 2e7 got a static estimate of 1.2e10 (product 44) before its other checks were tightened.
     */
    static final double ESTIMATE_RELIABILITY = 1;

    /** Iteration cap of the equilibration of the condition estimate (linear convergence, a few passes in practice). */
    private static final int MAX_EQUILIBRATION_ITERATIONS = 50;

    private final LuAnalysis analysis;

    private final LuOptions options;

    private final NumericKernel kernel;

    /**
     * Factors of the current factorization: {@link #primaryFactors}, or {@link #secondaryFactors} for the full
     * factorizations done while the primary ones are kept close to the reference (see {@link #factorize}).
     */
    private Factors factors;

    /** Factors of the reference, partial and restored factorizations (and of full ones without reference). */
    private final Factors primaryFactors;

    /**
     * Second working buffer, allocated at first use (one more set of factors): the full factorizations that follow a
     * partial factorization or a restore (the Newton-Raphson iterations of a contingency) go there, so that the primary
     * factors keep differing from the reference on the blocks of the partial factorization only, and the next partial
     * factorization or restore copies back these blocks rather than all the factors.
     */
    private Factors secondaryFactors;

    /**
     * Whether {@link #rowScale} and {@link #colScale} hold the scale factors of the reference (as
     * {@link Factors#referenceScaled} for the factors): the Newton iterations of a contingency use the reference scaling
     * at each factorization, and the copies they would otherwise make cost 4 to 11% of such a refactorization on RTE
     * 6515 (measured).
     */
    private boolean callerReferenceScaled;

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

    /** Caller values with their duplicates summed (patterns with duplicates only), allocated at first use. */
    private double[] summedValues;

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

    /** Index of the next solve of the current Hager-Higham estimate (see {@link #solveScaled}). */
    private int estimateSolveIndex;

    /**
     * Number of passes of the iterated equilibration of the last condition estimate (0 when the power-of-2 scaling was
     * conclusive), for tests.
     */
    int lastEquilibrationPasses;

    // sparse solve workspaces, allocated at first use: slot vector (all zero between solves), block marks and lists
    private double[] sparseY;
    private int[] blockMark;
    private int markStamp;
    private int[] forwardBlocks;
    private int[] backwardBlocks;
    private double[] sparseDense;

    /**
     * Above this fraction of the work of a factorization on the elimination tree paths, a partial factorization is
     * replaced by a full one (decision D25): the comparison with the reference and the restore are then no longer
     * paid back.
     */
    static final double MAX_PARTIAL_WORK_FRACTION = 0.6;

    // working state of the primary factors relative to the reference: equal, different on dirtyBlocks only, or
    // different anywhere
    private static final int CLEAN = 0;
    private static final int DIRTY_ON = 1;
    private static final int DIRTY_ALL = 2;

    private int workingState = DIRTY_ALL;

    /**
     * All block columns in order: full factorizations pass this list rather than null, so that the kernel runs the
     * same code for full and partial factorizations (mixed calls with a null list made the JIT-compiled loop of the
     * full factorization about twice as slow on RTE 6515).
     */
    private final int[] allBlocks;

    /** Map and values of the reference factorization, null map if none. */
    private EntryMap referenceMap;
    private double[] referenceValues;

    private final ReferenceState reference = new ReferenceState();

    // partial factorization workspaces, allocated at first use: changed blocks, path blocks, dirty blocks, column work
    private int[] changedList;
    private int[] pathBlocks;
    private int[] dirtyBlocks;
    private int dirtyCount;
    private double[] columnWork;
    private double totalWork;

    private FactorizationReport.Kind lastKind = FactorizationReport.Kind.FULL;
    private double lastChangedFraction = 1;

    /** Threshold-pivoting factorization replacing the static one for the values of the last factorization, or null. */
    private PivotingLu fallback;

    /**
     * Number of consecutive singular verdicts of the static factorization of one entry map overruled by the fallback
     * after which the factorizations of this map with perturbed pivots go directly to the fallback (decision D57), so
     * that a pairing that does not suit the values does not pay a failed static check at every Newton iteration. A
     * factorization of this map without perturbed pivots takes the static path again and resets the count.
     */
    static final int STICKY_RESCUES = 3;

    /** Entry map whose consecutive rescued verdicts are counted (D57), or null. */
    private EntryMap rescuedMap;

    private int consecutiveRescues;

    /**
     * Forgets the rescued verdicts (D57) at the start of a contingency (reference, partial factorization or restore):
     * the path of its factorizations must not depend on the contingencies factorized before (requirement R17). Not
     * covered: a contingency whose first factorization is a full one ({@link #refactorize} beyond its bound, e.g.
     * many injections lost at once) keeps the count of the previous Newton sequence, and a Newton iterate taking the
     * partial path resets it (stickiness only saves time in pathological pairings).
     */
    private void resetRescues() {
        rescuedMap = null;
        consecutiveRescues = 0;
    }

    /** Whether a checked solve since the last factorization missed the accuracy target. */
    private boolean accuracyTargetMissed;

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
        this.primaryFactors = new Factors(analysis.symbolic, analysis.s);
        this.factors = primaryFactors;
        this.y = new double[analysis.s * analysis.blockCount];
        this.colMax = new double[analysis.n];
        this.rowMaxBits = new long[analysis.n];
        this.rowScale = new double[analysis.n];
        this.colScale = new double[analysis.n];
        this.allBlocks = new int[analysis.blockCount];
        Arrays.setAll(allBlocks, k -> k);
    }

    /**
     * Computes the numeric factorization of new values.
     * <p>
     * The power-of-2 scale factors of the previous factorization of the same entry map are reused (decision D18, P3:
     * computing them costs about 40% of a refactorization), unless a pivot then looks tiny. They steer the pivot choice
     * inside the 2x2 blocks and the indicators, so the factors and solutions of given values are bitwise those of the
     * same sequence of factorizations since the last scaling, not of the values alone (a bounded, documented exception
     * to a literal reading of requirement R17, decision 16): the accuracy target of the solves and the verdicts of
     * exactly singular and of well-conditioned matrices do not depend on that history (a matrix with a condition
     * number near the singularity threshold may be checked in one history and not in another).
     * The scaling restarts from the values of the reference at {@link #factorizeReference} and at
     * {@link #restoreReference()}, from the current values at a new map, in a new factorization, after a failed
     * factorization and when a pivot looks tiny with the reused factors, so that the results of an analysis (reference,
     * then the Newton sequence of each contingency) do not depend on the analyses factorized before. With a reference,
     * {@link #refactorize} uses the scale factors of the reference instead of those of the previous factorization.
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
        checkValues(map, values);
        factorizeFull(map, summedValues(map, values), false);
    }

    /** Full factorization of values of the summed pattern of the map ({@link #summedValues}). */
    private void factorizeFull(EntryMap map, double[] values, boolean referenceScaling) {
        int nnz = map.summedPattern.nonZeroCount();
        long start = System.nanoTime();
        useFactorsForFullFactorization(referenceScaling);
        if (referenceScaling) {
            useReferenceScaling(map);
        }
        boolean rescaled = beginFactorization(map, values, false);
        markPrimaryDirty();
        lastKind = FactorizationReport.Kind.FULL;
        lastChangedFraction = 1;
        int status = kernel.factorize(factors, map, values, options.perturbationThreshold(), options.perturbation(), allBlocks, allBlocks.length);
        if (!rescaled && status == Factors.OK && (factors.perturbed > 0 || factors.minPivot < options.singularPivotThreshold())) {
            // reused scale factors (decision D18, P3) can be far from the values of a diverging Newton iterate (rows off
            // by up to 2^24 on the stressed RTE dumps), which brings good pivots near the perturbation and singularity
            // thresholds: before perturbing or checking singularity, factorize again with fresh scale factors (the
            // work vector is clean after a successful kernel run). A matrix that stays near-singular on a fixed pattern
            // pays this retry at each factorization reusing scale factors, a rare and acceptable cost
            computeScaling(map.summedPattern, values);
            scaledMap = map;
            counters.rescaleRetries++;
            status = kernel.factorize(factors, map, values, options.perturbationThreshold(), options.perturbation(), allBlocks, allBlocks.length);
        }
        completeFactorization(values, nnz, start, status);
    }

    /**
     * Factorization of new values of the matrix, e.g. a Newton-Raphson iteration or the first factorization of a
     * contingency whose zeros did not change, whose result depends only on these values and on the reference
     * factorization of the map, if any ({@link #factorizeReference}), not on the factorizations in between (security
     * and sensitivity analyses give the same results whatever the order of the contingencies, requirement R17):
     * <ul>
     *     <li>values differing from the reference on at most {@link #partialScanCap()} blocks (beyond the change
     *     tolerance): a partial factorization ({@link #factorizePartial}), as a change of values and zeros;</li>
     *     <li>otherwise: a full factorization with the scale factors of the reference (the scale factors of the
     *     previous factorization, reused by {@link #factorize}, depend on what was factorized before).</li>
     * </ul>
     * With a reference for the map that is not restorable (perturbed pivots, fallback): always a full factorization
     * with its scale factors (no partial factorization relative to it). Without reference for the map:
     * {@link #factorize}. The detection stops at the first block beyond the bound: a pass over a few entries for a
     * Newton iterate, whose values all change.
     *
     * @throws SingularMatrixException as {@link #factorize}
     * @throws NonFiniteValueException as {@link #factorize}
     * @throws IllegalArgumentException as {@link #factorize}
     * @throws IllegalStateException as {@link #factorize}
     */
    public void refactorize(EntryMap map, double[] values) {
        checkOpen();
        checkValues(map, values);
        double[] summed = summedValues(map, values);
        if (map != referenceMap) {
            factorizeFull(map, summed, false);
        } else if (!reference.isRestorable() || changedBlockCountExceeds(map.summedPattern, summed, partialScanCap())) {
            factorizeFull(map, summed, true);
        } else {
            factorizePartialSummed(map, summed, null, 0);
        }
    }

    /**
     * Largest number of blocks changed relative to the reference for which {@link #refactorize} takes the partial path:
     * a contingency changes a few blocks, beyond a few percent of the blocks a partial factorization would hardly be
     * cheaper than a full one.
     */
    int partialScanCap() {
        return Math.max(16, analysis.blockCount / 32);
    }

    /** Whether the values differ from the reference (beyond the change tolerance) on more than {@code cap} blocks. */
    private boolean changedBlockCountExceeds(CscPattern pattern, double[] values, int cap) {
        ensurePartialWorkspaces();
        int stamp = nextMarkStamp();
        int shift = analysis.s - 1;
        int count = 0;
        int[] colStart = pattern.colStart;
        int[] rowIndex = pattern.rowIndex;
        for (int c = 0; c < analysis.n; c++) {
            int columnBlock = analysis.slotOfColumn[c] >> shift;
            for (int e = colStart[c]; e < colStart[c + 1]; e++) {
                if (isChanged(values[e], referenceValues[e])) {
                    int b = Math.min(columnBlock, analysis.slotOfRow[rowIndex[e]] >> shift);
                    if (blockMark[b] != stamp) {
                        blockMark[b] = stamp;
                        if (++count > cap) {
                            return true;
                        }
                    }
                }
            }
        }
        return false;
    }

    /**
     * Makes the scale factors of the reference those of the next full factorization (in the factors it will use), as
     * if it had been scaled.
     */
    private void useReferenceScaling(EntryMap map) {
        // usually already there: the previous Newton iteration of the contingency used them too
        if (!factors.referenceScaled) {
            System.arraycopy(reference.slotRowScale, 0, factors.rowScale, 0, factors.rowScale.length);
            System.arraycopy(reference.slotColScale, 0, factors.colScale, 0, factors.colScale.length);
            System.arraycopy(reference.colMaxScaled, 0, factors.colMaxScaled, 0, factors.colMaxScaled.length);
            factors.referenceScaled = true;
        }
        if (!callerReferenceScaled) {
            System.arraycopy(reference.rowScale, 0, rowScale, 0, rowScale.length);
            System.arraycopy(reference.colScale, 0, colScale, 0, colScale.length);
            callerReferenceScaled = true;
        }
        scaled = true;
        scaledMap = map;
    }

    /** Validates a map and its values. */
    private void checkValues(EntryMap map, double[] values) {
        Objects.requireNonNull(map);
        Objects.requireNonNull(values);
        if (map.owner != analysis.symbolic) {
            throw new IllegalArgumentException("Entry map of another analysis");
        }
        int nnz = map.pattern.nonZeroCount();
        if (values.length < nnz) {
            throw new IllegalArgumentException("Value array too short: " + values.length + " < " + nnz);
        }
    }

    /**
     * Returns the values of the caller pattern of a map as values of its summed pattern ({@link EntryMap#summedPattern}):
     * the caller array itself without duplicates, otherwise a workspace (overwritten by the next call) where the
     * duplicates are summed, in caller entry order. Everything after this call reads the summed values only.
     */
    private double[] summedValues(EntryMap map, double[] values) {
        int[] summedEntry = map.summedEntry;
        if (summedEntry == null) {
            return values;
        }
        int nnz = map.summedPattern.nonZeroCount();
        if (summedValues == null || summedValues.length < nnz) {
            summedValues = new double[nnz]; // first use, or a mapped pattern with more entries
        }
        EntryMap.sumValues(summedEntry, values, summedValues);
        return summedValues;
    }

    /**
     * State reset before a factorization, scale factors (D18) unless kept: a partial factorization computes those of
     * its changed blocks itself. Returns whether the scale factors were computed for these values.
     */
    private boolean beginFactorization(EntryMap map, double[] values, boolean keepScaling) {
        factorized = false;
        fallback = null;
        accuracyTargetMissed = false;
        snapshotValid = false;
        conditionEstimate = Double.NaN;
        boolean rescale = !keepScaling && (!scaled || options.rescaleEveryFactorization() || map != scaledMap);
        if (rescale) {
            // scale factors depend on the pattern: recomputed after an entry map change (decision D18)
            computeScaling(map.summedPattern, values);
            scaled = true;
            scaledMap = map;
        }
        currentMap = map;
        return rescale;
    }

    /** Status of the kernel, perturbation correction, refinement trigger and singularity verdict, counters. */
    private void completeFactorization(double[] values, int nnz, long start, int status) {
        // an overflow of the elimination with finite values (e.g. a cascade of perturbed pivots, each dividing by the
        // perturbation threshold) says nothing about the matrix: the fallback decides (decision D57)
        boolean overflow = status == Factors.NON_FINITE && allFinite(values, nnz);
        if (status != Factors.OK && !overflow) {
            fail(start);
            if (status == Factors.TINY_PIVOT) {
                throw new SingularMatrixException("Singular matrix: pivot of block " + factors.failedBlock
                        + " below the threshold " + options.perturbationThreshold() + " (scaled) with perturbation disabled");
            }
            throw new NonFiniteValueException("Non-finite value in the factorization"
                    + (factors.failedBlock >= 0 ? " at the pivot of block " + factors.failedBlock : ""));
        }
        if (overflow) {
            Arrays.fill(factors.work, 0); // the kernel stopped early
        }
        // whatever arms refinement also runs the singularity check: besides tiny or perturbed pivots, a large growth
        // can turn an exactly zero pivot into rounding noise above the pivot thresholds (eps x growth: around 1e-9 to
        // 1e-6 with growths of 1e7 to 1e12), which only the condition estimate tells from a regular pivot
        double rgrowth = factors.reciprocalPivotGrowth();
        refinementArmed = overflow || factors.perturbed > 0 || factors.minPivot < options.singularPivotThreshold()
                || factors.maxL > options.maxLThreshold() || rgrowth < options.rgrowthThreshold()
                || factors.maxL / rgrowth > COMBINED_GROWTH_THRESHOLD;
        boolean check = refinementArmed;
        if (refinementArmed || options.accuracyPolicy() == LuOptions.AccuracyPolicy.STRICT) {
            // refinement computes residuals with the values of this factorization, whatever the caller does later
            if (snapshot == null || snapshot.length < nnz) {
                snapshot = new double[nnz]; // first use, or a mapped pattern with more entries
            }
            System.arraycopy(values, 0, snapshot, 0, nnz);
            snapshotValid = true;
        }
        if (overflow) {
            correctionActive = false;
            counters.overflowFallbacks++;
            decideWithFallback(start, "the static factorization overflows");
            succeed(start);
            return;
        }
        correctionActive = false;
        boolean direct = factors.perturbed > 0 && currentMap == rescuedMap && consecutiveRescues >= STICKY_RESCUES;
        if (direct) {
            // the static pairing has needed the fallback for the last factorizations of this map (decision D57): its
            // perturbed pivots go directly to the fallback, without the correction and the static singularity check
            counters.directFallbacks++;
            decideWithFallback(start, "static singularity check skipped after " + consecutiveRescues + " rescued verdicts");
        } else {
            boolean rescued;
            try {
                rescued = checkStaticFactorization(start, check);
            } catch (SingularMatrixException e) {
                countRescue(false);
                throw e;
            }
            countRescue(rescued);
        }
        if (options.forceFallback() && fallback == null) {
            // tests: every factorization replaced by the threshold-pivoting fallback
            if (!snapshotValid) {
                if (snapshot == null || snapshot.length < nnz) {
                    snapshot = new double[nnz];
                }
                System.arraycopy(values, 0, snapshot, 0, nnz);
                snapshotValid = true;
            }
            if (!activateFallback()) {
                // not reached in practice: the static path reports exactly singular matrices first; kept as the
                // fallback's own verdict
                fail(start);
                throw new SingularMatrixException("Singular matrix: threshold pivoting finds no pivot");
            }
        }
        succeed(start);
    }

    /** Bookkeeping of a successful factorization. */
    private void succeed(long start) {
        factorized = true;
        accuracyTargetMissed = false; // the internal solves of the singularity check do not count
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

    /**
     * Perturbation correction and singularity verdict of a static factorization (decision D22), with the
     * threshold-pivoting arbitration of the verdicts that perturbed pivots make unreliable (decision D57). Returns
     * whether a singular verdict was overruled by the fallback.
     *
     * @throws SingularMatrixException if the matrix is reported singular
     */
    private boolean checkStaticFactorization(long start, boolean check) {
        // perturbed pivots (static pivoting): correct them exactly, so that solves, the condition estimate and the
        // singularity verdict are those of the matrix rather than of its perturbed factors (beyond the rank cap, the
        // perturbed factors are used as they are, and refinement corrects what it can)
        if (factors.perturbed > 0 && factors.perturbed <= LowRankCorrection.MAX_RANK) {
            double growth = Math.max(factors.maxL, 1 / factors.reciprocalPivotGrowth());
            if (!factors.perturbations.prepare(kernelSolver, CAPACITANCE_NOISE_MARGIN * EPS * growth)) {
                arbitrate(start, "the correction of the " + factors.perturbed + " perturbed pivots is singular (smallest scaled pivot "
                        + factors.minPivot + ")");
                return true;
            }
            correctionActive = true;
        }
        if (!check) {
            return false;
        }
        // tiny or perturbed pivot: singular, or a bad static pivot of a regular matrix that refinement corrects
        // (requirement R46); the backward error cannot tell them apart, the condition number can
        // the estimate's refined solves are the only ones between the two reads of the failure counter
        long failuresBefore = counters.refinementFailures;
        conditionEstimate = estimateCondition(snapshot, true);
        if (fallback == null && counters.refinementFailures > failuresBefore) {
            // the estimate's refined solves could not reach the accuracy target and the fallback did not take over (it
            // found no pivot): the solves are not those of the matrix (beyond the correction's rank, those of the
            // perturbed matrix), and neither is the estimate. The fallback decides (decision D23, requirement R47)
            decideWithFallback(start, "refinement does not converge (" + factors.perturbed + " perturbed pivots, " + LowRankCorrection.MAX_RANK
                    + " corrected at most)");
            return false;
        }
        if (fallback != null) {
            // the fallback took over during the estimate's refined solves: estimate again with its solves only, which
            // then decide
            judgeFallback(start, "fallback activated by the solves of the static condition estimate");
            return false;
        }
        if (!(conditionEstimate <= options.singularConditionThreshold())) {
            String verdict = "estimated condition number " + conditionEstimate + " of the scaled matrix above "
                    + options.singularConditionThreshold() + " (smallest scaled pivot " + factors.minPivot + ", "
                    + factors.perturbed + " perturbed pivots)";
            if (factors.perturbed == 0) {
                fail(start);
                throw new SingularMatrixException("Singular matrix: " + verdict);
            }
            arbitrate(start, verdict);
            return true;
        }
        double growth = Math.max(factors.maxL, 1 / factors.reciprocalPivotGrowth());
        if (!(EPS * growth * conditionEstimate <= ESTIMATE_RELIABILITY)) {
            // regular verdict from solves whose accuracy (about eps x growth x condition number) cannot support it:
            // the fallback decides
            counters.unreliableEstimateFallbacks++;
            decideWithFallback(start, "estimated condition number " + conditionEstimate + " not reliable with a growth of " + growth);
        }
        return false;
    }

    /** Whether the first {@code nnz} values are finite. */
    private static boolean allFinite(double[] values, int nnz) {
        for (int e = 0; e < nnz; e++) {
            if (!Double.isFinite(values[e])) {
                return false;
            }
        }
        return true;
    }

    /**
     * Arbitration of a singular verdict of the static factorization with perturbed pivots (decision D57). Such a
     * verdict is not reliable: a static pairing that does not suit the values (e.g. exact zeros on its pivots, after a
     * structure-preserving remap) gives factors with a large growth, from which the correction of the perturbations and
     * the condition estimate inherit errors of about {@code eps x growth x cond}, enough to report a regular matrix
     * singular. Threshold partial pivoting bounds the growth of each elimination step by {@code 1 + 1 / threshold}:
     * with a condition estimate on its (refined) solves, it is the standard reliable discriminator, and decides.
     *
     * @param staticVerdict the reason of the static singular verdict, for the message
     * @throws SingularMatrixException if the fallback confirms the verdict
     */
    private void arbitrate(long start, String staticVerdict) {
        decideWithFallback(start, "static verdict: " + staticVerdict);
        counters.rescuedSingularVerdicts++;
    }

    /**
     * Replaces the static factorization by the threshold-pivoting fallback for the snapshot values, and estimates the
     * condition number with its solves: singular if it finds no pivot or above the singularity threshold.
     *
     * @param context why the fallback decides, for the message
     * @throws SingularMatrixException if the matrix is singular
     */
    private void decideWithFallback(long start, String context) {
        if (!activateFallback()) {
            fail(start);
            throw new SingularMatrixException("Singular matrix: threshold pivoting finds no pivot (" + context + ")");
        }
        judgeFallback(start, context);
    }

    /**
     * Verdict of the threshold-pivoting fallback in place: singular if the refinement of the solves of its condition
     * estimate does not converge, or if the estimate exceeds the singularity threshold. Refinement converges when
     * {@code cond x growth x n x eps} is below about 1 (Skeel; Higham, chapter 12), with a growth bounded per step by
     * {@code 1 + 1 / threshold}: a failure means a condition number of about {@code 1 / (growth n eps)} or more, far
     * above the threshold, and the estimate from unconverged solves cannot be trusted. This relies on the singularity
     * threshold ({@link LuOptions#singularConditionThreshold()}) being at most about the reciprocal of
     * {@value #REFINEMENT_FAILURE}, the backward error refinement must reach.
     *
     * @throws SingularMatrixException if the matrix is singular
     */
    private void judgeFallback(long start, String context) {
        long failuresBefore = counters.refinementFailures;
        conditionEstimate = estimateCondition(snapshot, true);
        if (counters.refinementFailures > failuresBefore) {
            fail(start);
            throw new SingularMatrixException("Singular matrix: the refinement of the threshold pivoting solves does not converge"
                    + " (estimated condition number " + conditionEstimate + ", " + context + ")");
        }
        if (!(conditionEstimate <= options.singularConditionThreshold())) {
            fail(start);
            throw new SingularMatrixException("Singular matrix: estimated condition number " + conditionEstimate
                    + " of the scaled matrix above " + options.singularConditionThreshold() + " with threshold pivoting ("
                    + context + ")");
        }
    }

    /**
     * Counts the consecutive rescued verdicts of one entry map (decision D57), after a static check of the current
     * map: a rescue of another map starts a new count, any other outcome of a static check of the counted map resets
     * it, and factorizations of other maps leave it unchanged.
     */
    private void countRescue(boolean rescued) {
        if (currentMap == rescuedMap) {
            consecutiveRescues = rescued ? consecutiveRescues + 1 : 0;
        } else if (rescued) {
            rescuedMap = currentMap;
            consecutiveRescues = 1;
        }
    }

    /**
     * Factorizes the values of the reference state and keeps a copy of the factors (decisions D26 and D28 of the
     * design): the reference of later partial factorizations ({@link #factorizePartial}) and of
     * {@link #restoreReference()}. In a security or sensitivity analysis, the reference is the Jacobian of the
     * converged base state, which the base load flow itself never factorizes (it stops after the last update).
     * <p>
     * Copies the factors, the per-column indicators, the scale factors and the values (about 3 times the size of the
     * factors, allocated at the first call). The full factorizations that follow a partial factorization or a restore
     * then use a second set of factors (allocated at their first use), so that the next partial factorization or
     * restore copies back the blocks of the previous partial factorization only.
     *
     * @throws SingularMatrixException as {@link #factorize}; there is then no reference
     * @throws NonFiniteValueException as {@link #factorize}; there is then no reference
     */
    public void factorizeReference(EntryMap map, double[] values) {
        checkOpen();
        checkValues(map, values);
        double[] summed = summedValues(map, values);
        int nnz = map.summedPattern.nonZeroCount();
        referenceMap = null;
        clearReferenceScaled();
        resetRescues();
        // fresh scale factors: the reference, hence the analysis built on it, does not depend on what this object
        // factorized before (decision 16); factorized in the primary factors, from which the reference is copied
        scaled = false;
        factors = primaryFactors;
        factorizeFull(map, summed, false);
        if (referenceValues == null || referenceValues.length < nnz) {
            referenceValues = new double[nnz];
        }
        System.arraycopy(summed, 0, referenceValues, 0, nnz);
        reference.copyFrom(this);
        factors.referenceScaled = true;
        callerReferenceScaled = true;
        referenceMap = map;
        workingState = CLEAN;
        counters.referenceFactorizations++;
    }

    /**
     * Factorizes new values by recomputing only what changed relative to the reference factorization (decision D25 of
     * the design, requirement R7).
     * <p>
     * The changed entries are found by comparing the values with those of the reference: bit for bit, so that values
     * recomputed identically count as unchanged, or within {@link LuOptions#partialChangeTolerance()}. Each changed entry marks the earlier, in elimination order, of its
     * block row and block column; the block columns to recompute are the union of the elimination tree paths from
     * these blocks to the roots (all the others depend only on unchanged data). The scale factors of the rows and
     * columns of the changed blocks are recomputed, the others are those of the reference (also those of an unchanged
     * block sharing a changed entry, whose maximum may have changed: the scaling can differ from a full recomputation,
     * which only steers pivot choices and indicators). With a zero {@link LuOptions#partialChangeTolerance()}, the result is
     * bitwise the factorization {@link #factorize} would compute with the same scale factors; with a tolerance, the one of
     * a matrix within that relative distance of the given one, componentwise.
     * <p>
     * A full factorization is done instead, and reported as such ({@link FactorizationReport.Kind#PARTIAL_REQUESTED_FULL_PERFORMED}),
     * when there is no reference for this map, when the paths carry more than 60% of the work of a factorization, or
     * when the reference or the new factorization has perturbed pivots (whose correction is global), or when the
     * reference ended on the threshold-pivoting fallback.
     *
     * @param map the entry map of the reference factorization
     * @param values the new values
     * @param changedColumns null, or caller columns whose entries changed (for example the end buses of an outaged
     *                       branch): with the {@link LuOptions.AccuracyPolicy#STRICT} policy, the solver verifies that
     *                       every changed entry lies in one of these columns (or in the block of one of them), and
     *                       throws {@link IllegalStateException} otherwise, before any change (the current
     *                       factorization stays valid); it is not used to skip the comparison
     * @param changedCount the number of columns in {@code changedColumns}
     * @throws SingularMatrixException as {@link #factorize}
     * @throws NonFiniteValueException as {@link #factorize}
     * @throws IllegalArgumentException if an argument is invalid
     * @throws IllegalStateException if the factorization is closed, or if a verified caller change set misses a change
     */
    public void factorizePartial(EntryMap map, double[] values, int[] changedColumns, int changedCount) {
        checkOpen();
        checkValues(map, values);
        if (changedColumns != null) {
            if (changedCount < 0 || changedCount > changedColumns.length) {
                throw new IllegalArgumentException("Invalid number of changed columns: " + changedCount);
            }
            for (int k = 0; k < changedCount; k++) {
                if (changedColumns[k] < 0 || changedColumns[k] >= analysis.n) {
                    throw new IllegalArgumentException("Changed column out of range: " + changedColumns[k]);
                }
            }
        }
        factorizePartialSummed(map, summedValues(map, values), changedColumns, changedCount);
    }

    /** {@link #factorizePartial} of values of the summed pattern of the map ({@link #summedValues}), arguments checked. */
    private void factorizePartialSummed(EntryMap map, double[] values, int[] changedColumns, int changedCount) {
        int nnz = map.summedPattern.nonZeroCount();
        resetRescues();
        if (map != referenceMap || !reference.isRestorable()) {
            fullInsteadOfPartial(map, values);
            return;
        }
        long start = System.nanoTime();
        ensurePartialWorkspaces();
        if (changedColumns != null && options.accuracyPolicy() == LuOptions.AccuracyPolicy.STRICT) {
            // before anything changes: a rejected call keeps the current factorization
            verifyChangeSet(map.summedPattern, values, changedColumns, changedCount);
        }
        // from here the working factors change: no valid factorization until this one completes
        factorized = false;
        snapshotValid = false;
        restoreWorkingState();
        int changed = changedBlocks(map.summedPattern, values);
        int pathCount = treePaths(changedList, 0, changed, null, pathBlocks);
        double work = 0;
        for (int t = 0; t < pathCount; t++) {
            work += columnWork[pathBlocks[t]];
        }
        double fraction = totalWork > 0 ? work / totalWork : 0;
        if (fraction > MAX_PARTIAL_WORK_FRACTION) {
            fullInsteadOfPartial(map, values);
            return;
        }
        beginFactorization(map, values, true);
        rescaleChangedBlocks(map.summedPattern, values, changed);
        scaled = true;
        scaledMap = map;
        // the working arrays differ from the reference on the path blocks only
        workingState = DIRTY_ON;
        System.arraycopy(pathBlocks, 0, dirtyBlocks, 0, pathCount);
        dirtyCount = pathCount;
        int status = kernel.factorize(factors, map, values, options.perturbationThreshold(), options.perturbation(), pathBlocks, pathCount);
        if (status == Factors.OK && factors.perturbed > 0) {
            // perturbations are corrected globally: factorize everything (the work vector is clean on success)
            fullInsteadOfPartial(map, values);
            return;
        }
        if (status == Factors.OK) {
            // columns left out with L blocks in rescaled rows: their L maxima depend on the new row scale factors (they
            // become dirty too)
            int stamp = nextMarkStamp();
            for (int t = 0; t < dirtyCount; t++) {
                blockMark[dirtyBlocks[t]] = stamp;
            }
            Symbolic sym = analysis.symbolic;
            for (int t = 0; t < changed; t++) {
                int i = changedList[t];
                for (int q = sym.uColStart[i]; q < sym.uColStart[i + 1]; q++) {
                    int k = sym.uColBlock[q];
                    if (blockMark[k] != stamp) {
                        blockMark[k] = stamp;
                        kernel.refreshMaxL(factors, k);
                        dirtyBlocks[dirtyCount++] = k;
                    }
                }
            }
        }
        mergeIndicators();
        lastKind = FactorizationReport.Kind.PARTIAL;
        lastChangedFraction = fraction;
        completeFactorization(values, nnz, start, status);
        counters.partialFactorizations++;
        counters.partialChangedBlocks += changed;
        counters.partialPathBlocks += pathCount;
    }

    /** Full factorization instead of a partial one, with fresh scale factors. */
    private void fullInsteadOfPartial(EntryMap map, double[] values) {
        counters.partialRequestedFullPerformed++;
        // fresh scale factors, as for the reference: the result depends on the values only, not on what this object
        // factorized before (decision 16: the factorization of a contingency does not depend on the previous ones)
        scaled = false;
        factorizeFull(map, values, false);
        lastKind = FactorizationReport.Kind.PARTIAL_REQUESTED_FULL_PERFORMED;
    }

    /**
     * Marks the blocks of the changed entries (the earlier of the block row and block column of each) and lists them
     * in {@link #changedList}; returns their number.
     */
    private int changedBlocks(CscPattern pattern, double[] values) {
        int stamp = nextMarkStamp();
        int shift = analysis.s - 1;
        int count = 0;
        int[] colStart = pattern.colStart;
        int[] rowIndex = pattern.rowIndex;
        // by column: the block of the column is known without a search per changed entry
        for (int c = 0; c < analysis.n; c++) {
            int columnBlock = analysis.slotOfColumn[c] >> shift;
            for (int e = colStart[c]; e < colStart[c + 1]; e++) {
                if (isChanged(values[e], referenceValues[e])) {
                    int b = Math.min(columnBlock, analysis.slotOfRow[rowIndex[e]] >> shift);
                    if (blockMark[b] != stamp) {
                        blockMark[b] = stamp;
                        changedList[count++] = b;
                    }
                }
            }
        }
        return count;
    }

    /**
     * Whether {@code |v - r| <= tolerance max(|v|, |r|)}, for a finite value {@code v} ({@code r}, a value of the
     * reference factorization, is finite): an infinite value always counts as changed, so that the factorization
     * reports it.
     */
    private static boolean isWithinTolerance(double v, double r, double tolerance) {
        return Double.isFinite(v) && Math.abs(v - r) <= tolerance * Math.max(Math.abs(v), Math.abs(r));
    }

    /** Whether a value differs from its reference value (see {@link LuOptions#partialChangeTolerance()}). */
    private boolean isChanged(double value, double referenceValue) {
        double tolerance = options.partialChangeTolerance();
        return Double.doubleToRawLongBits(value) != Double.doubleToRawLongBits(referenceValue)
                && (tolerance == 0 || !isWithinTolerance(value, referenceValue, tolerance));
    }

    /** Column of entry {@code e}, by binary search in the column starts (changes are few). */
    private int columnOfEntry(int[] colStart, int e) {
        int c = Arrays.binarySearch(colStart, 0, analysis.n + 1, e);
        if (c < 0) {
            return -c - 2; // insertion point - 1: the column whose range contains e
        }
        while (colStart[c + 1] == e) {
            c++; // e starts column c, or a later one when columns are empty
        }
        return c;
    }

    /**
     * Verifies that every entry whose value differs from the reference lies in one of the caller's changed columns (in
     * the block of one of them), and throws {@link IllegalStateException} otherwise.
     */
    private void verifyChangeSet(CscPattern pattern, double[] values, int[] changedColumns, int changedCount) {
        int stamp = nextMarkStamp();
        int shift = analysis.s - 1;
        for (int k = 0; k < changedCount; k++) {
            blockMark[analysis.slotOfColumn[changedColumns[k]] >> shift] = stamp;
        }
        int nnz = pattern.colStart[analysis.n];
        for (int e = 0; e < nnz; e++) {
            if (isChanged(values[e], referenceValues[e])) {
                int c = columnOfEntry(pattern.colStart, e);
                if (blockMark[analysis.slotOfColumn[c] >> shift] != stamp) {
                    throw new IllegalStateException("The caller change set misses column " + c + " (changed entry at row "
                            + pattern.rowIndex[e] + ")");
                }
            }
        }
    }

    /**
     * Recomputes the scale factors of the rows and columns of the changed blocks (decision D25: the scale vector of a
     * partial factorization is the reference's with those recomputed), as {@link #computeScaling} does for all.
     */
    private void rescaleChangedBlocks(CscPattern pattern, double[] values, int changed) {
        factors.referenceScaled = false;
        callerReferenceScaled = false;
        int s = analysis.s;
        int shift = s - 1;
        int[] colStart = pattern.colStart;
        int[] rowIndex = pattern.rowIndex;
        for (int t = 0; t < changed; t++) {
            for (int slot = s * changedList[t]; slot < s * changedList[t] + s; slot++) {
                int r = analysis.rowOfSlot[slot];
                if (r >= 0) {
                    rowMaxBits[r] = 0;
                }
            }
        }
        // the entries of the rows of a changed block lie in the block columns coupled with it: itself and its factor
        // pattern (L column and U column, a superset of its adjacency in the matrix); duplicates are harmless
        Symbolic sym = analysis.symbolic;
        for (int t = 0; t < changed; t++) {
            int b = changedList[t];
            scanRowMaxima(pattern, values, b, b, shift);
            for (int q = sym.lColStart[b]; q < sym.lColStart[b + 1]; q++) {
                scanRowMaxima(pattern, values, sym.lBlockRow[q], b, shift);
            }
            for (int q = sym.uColStart[b]; q < sym.uColStart[b + 1]; q++) {
                scanRowMaxima(pattern, values, sym.uColBlock[q], b, shift);
            }
        }
        for (int t = 0; t < changed; t++) {
            for (int slot = s * changedList[t]; slot < s * changedList[t] + s; slot++) {
                int r = analysis.rowOfSlot[slot];
                if (r < 0) {
                    continue; // padding keeps its unit factors
                }
                rowScale[r] = powerOfTwoScale(Double.longBitsToDouble(rowMaxBits[r]));
                factors.rowScale[analysis.slotOfRow[r]] = rowScale[r];
            }
        }
        for (int t = 0; t < changed; t++) {
            for (int slot = s * changedList[t]; slot < s * changedList[t] + s; slot++) {
                int c = analysis.columnOfSlot[slot];
                if (c < 0) {
                    continue;
                }
                long maxBits = 0;
                for (int e = colStart[c]; e < colStart[c + 1]; e++) {
                    maxBits = Math.max(maxBits, Double.doubleToRawLongBits(Math.abs(values[e]) * rowScale[rowIndex[e]]));
                }
                double max = Double.longBitsToDouble(maxBits);
                colScale[c] = powerOfTwoScale(max);
                factors.colScale[slot] = colScale[c];
                factors.colMaxScaled[slot] = max * colScale[c];
            }
        }
    }

    /** Updates the row maxima of the rows of block {@code b} with the entries of the caller columns of block {@code j}. */
    private void scanRowMaxima(CscPattern pattern, double[] values, int j, int b, int shift) {
        int s = analysis.s;
        for (int slot = s * j; slot < s * j + s; slot++) {
            int c = analysis.columnOfSlot[slot];
            if (c < 0) {
                continue;
            }
            for (int e = pattern.colStart[c]; e < pattern.colStart[c + 1]; e++) {
                int r = pattern.rowIndex[e];
                if (analysis.slotOfRow[r] >> shift == b) {
                    rowMaxBits[r] = Math.max(rowMaxBits[r], Double.doubleToRawLongBits(Math.abs(values[e])));
                }
            }
        }
    }

    /** Global indicators from the per-column ones, after a partial factorization. */
    private void mergeIndicators() {
        double minPivot = Double.POSITIVE_INFINITY;
        double maxL = 0;
        for (int k = 0; k < analysis.blockCount; k++) {
            minPivot = Math.min(minPivot, factors.colMinPivot[k]);
            maxL = Math.max(maxL, factors.colMaxL[k]);
        }
        int swaps = 0;
        if (analysis.s == 2) {
            for (int k = 0; k < analysis.blockCount; k++) {
                swaps += factors.dPiv[k];
            }
        }
        factors.minPivot = minPivot;
        factors.maxL = maxL;
        factors.swaps = swaps;
    }

    /**
     * Makes the next factorization compute fresh scale factors, so that it depends only on its values, not on the
     * factorizations before it (which otherwise give their scale factors to the next factorizations of the same map,
     * along a Newton-Raphson sequence).
     */
    public void resetScaling() {
        scaled = false;
    }

    /**
     * Returns whether a reference factorization ({@link #factorizeReference}) exists for the given entry map, so that
     * {@link #factorizePartial} with this map can be partial.
     */
    public boolean hasReference(EntryMap map) {
        return referenceMap != null && referenceMap == map;
    }

    /**
     * Returns to the reference factorization without factorizing (decision D26): the factors, scale factors and
     * indicators of {@link #factorizeReference}, restored by copying back what later factorizations changed. A
     * reference with perturbed pivots, or that ended on the threshold-pivoting fallback, is factorized again from its
     * values instead (the correction and the fallback are not kept).
     *
     * @throws IllegalStateException if there is no reference or the factorization is closed
     */
    public void restoreReference() {
        checkOpen();
        if (referenceMap == null) {
            throw new IllegalStateException("No reference factorization");
        }
        resetRescues();
        if (!reference.isRestorable()) {
            // fresh scale factors, as when the reference was factorized: the same factorization again
            scaled = false;
            factorizeFull(referenceMap, referenceValues, false);
            counters.restores++;
            return;
        }
        restoreWorkingState();
        factorized = true;
        fallback = null;
        accuracyTargetMissed = false;
        currentMap = referenceMap;
        scaledMap = referenceMap;
        scaled = true;
        correctionActive = false;
        refinementArmed = reference.refinementArmed;
        conditionEstimate = reference.conditionEstimate;
        lastKind = FactorizationReport.Kind.FULL;
        lastChangedFraction = 1;
        snapshotValid = false;
        if (refinementArmed || options.accuracyPolicy() == LuOptions.AccuracyPolicy.STRICT) {
            int nnz = referenceMap.summedPattern.nonZeroCount();
            if (snapshot == null || snapshot.length < nnz) {
                snapshot = new double[nnz];
            }
            System.arraycopy(referenceValues, 0, snapshot, 0, nnz);
            snapshotValid = true;
        }
        lastBackwardError = Double.NaN;
        lastRefinementSteps = 0;
        counters.restores++;
    }

    /**
     * Makes the primary factors current, then copies back the reference into them where they differ (dirty
     * tracking).
     */
    private void restoreWorkingState() {
        if (factors != primaryFactors) {
            // back from the second buffer: the primary factors are as the last partial factorization or restore left
            // them; the scale factors in caller numbering, shared by both buffers, are those of the reference once the
            // dirty blocks are restored
            factors = primaryFactors;
            if (!callerReferenceScaled) {
                System.arraycopy(reference.rowScale, 0, rowScale, 0, rowScale.length);
                System.arraycopy(reference.colScale, 0, colScale, 0, colScale.length);
            }
        }
        if (workingState == DIRTY_ALL) {
            reference.copyTo(this);
        } else if (workingState == DIRTY_ON) {
            reference.copyBlocksTo(this, dirtyBlocks, dirtyCount);
        }
        workingState = CLEAN;
        // the primary factors equal the reference's, and the caller scale factors too (copied above, or changed on the
        // rows and columns of the dirty blocks only, restored with them)
        primaryFactors.referenceScaled = true;
        callerReferenceScaled = true;
    }

    /**
     * Chooses the factors of a full factorization: the second buffer when the primary factors are worth keeping (a
     * reference exists and they differ from it on a few blocks at most), with the scale factors of the last
     * factorization (reused by the full factorization, decision D18) unless those of the reference follow; the current
     * factors otherwise.
     */
    private void useFactorsForFullFactorization(boolean referenceScaling) {
        if (factors != primaryFactors || referenceMap == null || workingState == DIRTY_ALL) {
            return;
        }
        if (secondaryFactors == null) {
            secondaryFactors = new Factors(analysis.symbolic, analysis.s);
        }
        if (!referenceScaling) {
            System.arraycopy(primaryFactors.rowScale, 0, secondaryFactors.rowScale, 0, primaryFactors.rowScale.length);
            System.arraycopy(primaryFactors.colScale, 0, secondaryFactors.colScale, 0, primaryFactors.colScale.length);
            System.arraycopy(primaryFactors.colMaxScaled, 0, secondaryFactors.colMaxScaled, 0, primaryFactors.colMaxScaled.length);
            secondaryFactors.referenceScaled = primaryFactors.referenceScaled;
        }
        factors = secondaryFactors;
    }

    /** Forgets that scale factors hold those of the reference (a new reference is being factorized). */
    private void clearReferenceScaled() {
        primaryFactors.referenceScaled = false;
        if (secondaryFactors != null) {
            secondaryFactors.referenceScaled = false;
        }
        callerReferenceScaled = false;
    }

    /**
     * Whether the scale factors flagged as those of the reference ({@link Factors#referenceScaled},
     * {@link #callerReferenceScaled}) are bitwise those of the reference (tests: a stale flag would silently factorize
     * with other scale factors).
     */
    boolean referenceScaledFlagsHold() {
        return holdsReferenceScaling(primaryFactors) && holdsReferenceScaling(secondaryFactors)
                && (!callerReferenceScaled || reference.rowScale != null && Arrays.equals(rowScale, reference.rowScale)
                    && Arrays.equals(colScale, reference.colScale));
    }

    private boolean holdsReferenceScaling(Factors f) {
        return f == null || !f.referenceScaled || reference.slotRowScale != null && Arrays.equals(f.rowScale, reference.slotRowScale)
                && Arrays.equals(f.colScale, reference.slotColScale) && Arrays.equals(f.colMaxScaled, reference.colMaxScaled);
    }

    /** Records that the primary factors may differ from the reference anywhere, if they are the current ones. */
    private void markPrimaryDirty() {
        if (factors == primaryFactors) {
            workingState = DIRTY_ALL;
        }
    }

    private void ensurePartialWorkspaces() {
        ensureSparseWorkspaces();
        if (changedList == null) {
            int nb = analysis.blockCount;
            Symbolic sym = analysis.symbolic;
            changedList = new int[nb];
            pathBlocks = new int[nb];
            dirtyBlocks = new int[nb];
            // left-looking work of each block column: its scalings, and one block update per block of L(:, k) for
            // each U(k, j) block (as Symbolic#blockUpdateCount counts them)
            columnWork = new double[nb];
            for (int j = 0; j < nb; j++) {
                double w = sym.lColStart[j + 1] - sym.lColStart[j];
                for (int q = sym.uColStart[j]; q < sym.uColStart[j + 1]; q++) {
                    int k = sym.uColBlock[q];
                    w += sym.lColStart[k + 1] - sym.lColStart[k];
                }
                columnWork[j] = w;
                totalWork += w;
            }
        }
    }

    private int nextMarkStamp() {
        ensureSparseWorkspaces();
        if (++markStamp == Integer.MAX_VALUE) {
            Arrays.fill(blockMark, 0);
            markStamp = 1;
        }
        return markStamp;
    }

    private void fail(long start) {
        // the kernel may have stopped early: clear its work vector, and recompute the scale factors next time
        Arrays.fill(factors.work, 0);
        markPrimaryDirty();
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
        factors.referenceScaled = false;
        callerReferenceScaled = false;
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
        // solves with the threshold-pivoting fallback are always checked: it only replaces factorizations that
        // missed the accuracy target (or is forced in tests), so the check is rare and keeps the R41 guarantee
        if (policy == LuOptions.AccuracyPolicy.STRICT || policy == LuOptions.AccuracyPolicy.TRIGGERED && (refinementArmed || fallback != null)) {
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
        if (fallback != null) {
            fallback.solve(b, transposed);
            return;
        }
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
                || correctionActive || fallback != null;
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
        solveSparseColumn(rhsIndex, rhsValue, 0, rhsCount, outIndex, outCount, out, 0, transposed, -1);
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
        // the backward paths depend on the requested entries only: computed once for all the right-hand sides
        int backwardCount = -1;
        for (int r = 0; r < rhsColumns; r++) {
            backwardCount = solveSparseColumn(rhsIndex, rhsValue, rhsStart[r], rhsStart[r + 1], outIndex, outCount, out, r * outCount, transposed,
                    backwardCount);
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

    /**
     * @param knownBackwardCount the number of backward path blocks already in {@link #backwardBlocks} for these requested
     *                           entries, or -1 to compute them
     * @return the number of backward path blocks in {@link #backwardBlocks}, -1 if the solve was dense
     */
    private int solveSparseColumn(int[] rhsIndex, double[] rhsValue, int rhsFrom, int rhsTo, int[] outIndex, int outCount, double[] out,
                                  int outOffset, boolean transposed, int knownBackwardCount) {
        int n = analysis.n;
        LuOptions.AccuracyPolicy policy = options.accuracyPolicy();
        if (policy == LuOptions.AccuracyPolicy.STRICT || policy == LuOptions.AccuracyPolicy.TRIGGERED && refinementArmed || correctionActive
                || fallback != null) {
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
            return -1;
        }
        long start = System.nanoTime();
        ensureSparseWorkspaces();
        int[] inSlot = transposed ? analysis.slotOfColumn : analysis.slotOfRow;
        int[] outSlot = transposed ? analysis.slotOfRow : analysis.slotOfColumn;
        for (int q = rhsFrom; q < rhsTo; q++) {
            sparseY[inSlot[rhsIndex[q]]] += rhsValue[q];
        }
        int forwardCount = treePaths(rhsIndex, rhsFrom, rhsTo, inSlot, forwardBlocks);
        int backwardCount = knownBackwardCount >= 0 ? knownBackwardCount : treePaths(outIndex, 0, outCount, outSlot, backwardBlocks);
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
        return backwardCount;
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
     * caller indices (or of the given blocks if {@code slotOf} is null) to the roots, and returns its size. With a symmetric block pattern, this is the reach of the
     * indices in both triangles: no depth-first search is needed.
     */
    private int treePaths(int[] index, int from, int to, int[] slotOf, int[] blocks) {
        int stamp = nextMarkStamp();
        int[] parent = analysis.symbolic.parent;
        int shift = analysis.s - 1; // block of a slot: slot >> shift (s is 1 or 2)
        int count = 0;
        int min = Integer.MAX_VALUE;
        for (int q = from; q < to; q++) {
            int b = slotOf == null ? index[q] : slotOf[index[q]] >> shift;
            min = Math.min(min, b);
            for (int k = b; k != -1 && blockMark[k] != stamp; k = parent[k]) {
                blockMark[k] = stamp;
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
                if (blockMark[k] == stamp) {
                    blocks[count++] = k;
                }
            }
        }
        return count;
    }

    /** Entry map of the last factorization (that of the analysis before the first one). */
    private EntryMap currentEntryMap() {
        return currentMap != null ? currentMap : analysis.entryMap;
    }

    /** Pattern of the values of the last factorization, duplicates summed (see {@link EntryMap#summedPattern}). */
    private CscPattern currentPattern() {
        return currentEntryMap().summedPattern;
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
        int budget = factors.perturbed > 0 && fallback == null ? options.refinementMaxStepsPerturbed() : options.refinementMaxSteps();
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
            accuracyTargetMissed = true;
            if (fallback == null && snapshotValid && Double.isFinite(berr) && activateFallback()) {
                // static pivoting and refinement cannot reach the target for these values: solve again with the
                // threshold-pivoting fallback, used by the following solves until the next factorization (D23); a
                // non-finite residual comes from non-finite data, which another factorization does not change
                System.arraycopy(rhs, 0, x, 0, n);
                accuracyTargetMissed = false;
                solveRefined(x, transposed);
            }
        }
    }

    /**
     * Replaces the factorization, for the values of the last factorization (the snapshot), by a sparse LU with
     * threshold partial pivoting ({@link PivotingLu}, decision D23 step 3). It allocates (documented exception to the
     * allocation-free steady state). Returns false, and keeps the static factors, if it finds no acceptable pivot.
     */
    private boolean activateFallback() {
        int n = analysis.n;
        int[] columnOrder = new int[n];
        int[] preferredRow = new int[n];
        int k = 0;
        for (int slot = 0; slot < analysis.columnOfSlot.length; slot++) {
            int c = analysis.columnOfSlot[slot];
            if (c >= 0) {
                columnOrder[k++] = c;
                preferredRow[c] = analysis.rowOfSlot[slot];
            }
        }
        // fresh scale factors of these values (decision D18: recomputed after a fallback), for the threshold test of the
        // pivot choice and for the next factorization; the working state then differs from any reference
        // (restored if the fallback fails: the static factors, still in use then, were computed with the previous ones)
        double[][] saved = {factors.rowScale.clone(), factors.colScale.clone(), factors.colMaxScaled.clone(), rowScale.clone(), colScale.clone()};
        boolean savedScaled = scaled;
        EntryMap savedMap = scaledMap;
        int savedState = workingState;
        computeScaling(currentPattern(), snapshot);
        scaled = true;
        scaledMap = currentMap;
        markPrimaryDirty();
        PivotingLu lu = PivotingLu.factorize(currentPattern(), snapshot, columnOrder, preferredRow, rowScale, colScale);
        if (lu == null) {
            double[][] targets = {factors.rowScale, factors.colScale, factors.colMaxScaled, rowScale, colScale};
            for (int t = 0; t < targets.length; t++) {
                System.arraycopy(saved[t], 0, targets[t], 0, saved[t].length);
            }
            scaled = savedScaled;
            scaledMap = savedMap;
            workingState = savedState;
            return false;
        }
        fallback = lu;
        correctionActive = false;
        lastKind = FactorizationReport.Kind.FALLBACK;
        counters.fallbacks++;
        return true;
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
        EntryMap map = currentEntryMap();
        if (values.length < map.pattern.nonZeroCount() || x.length < n || b.length < n) {
            throw new IllegalArgumentException("Array too short");
        }
        ensureRefinementWorkspaces();
        return backwardError(summedValues(map, values), x, b, transposed, residual);
    }

    /**
     * Returns an estimate of the 1-norm condition number of the equilibrated matrix {@code R A C} (requirement R19):
     * Hager-Higham estimate of {@code ||(R A C)^-1||_1}, from 2 to 6 pairs of solves, times {@code ||R A C||_1}. When the
     * factorization armed refinement, the solves are refined, except all but the first one of each estimate on an exact
     * static factorization (no perturbed pivot, no fallback). A lower bound, usually within a factor 3. Costs a few
     * solves; allocates only at the first call.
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
     * <p>
     * The singularity verdict of a factorization uses the same estimate, but stops at the power-of-2 scale factors of the
     * factorization when they already support a regular verdict (an estimate in any scaling bounds the best-scaling one
     * from above): its {@link FactorizationReport#conditionEstimate()} can then exceed this one (6 to 24 times on real
     * Jacobians).
     * <p>
     * Like any refined solve, the estimate's solves replace the factorization by the threshold-pivoting fallback if
     * they cannot reach the accuracy target (not seen when the factorization checked its singularity already).
     *
     * @param values values of the last factorization, in entry order of its pattern
     * @throws IllegalStateException if there is no valid factorization
     * @throws IllegalArgumentException if the value array is too short
     */
    public double conditionEstimate(double[] values) {
        checkFactorized();
        EntryMap map = currentEntryMap();
        if (values.length < map.pattern.nonZeroCount()) {
            throw new IllegalArgumentException("Value array too short");
        }
        // the estimate's internal solves must not replace the diagnostics of the caller's last solve (a refined solve
        // missing the accuracy target may replace the factorization by the fallback, as for any solve)
        double berr = lastBackwardError;
        int steps = lastRefinementSteps;
        boolean missed = accuracyTargetMissed;
        double estimate = estimateCondition(summedValues(map, values), false);
        lastBackwardError = berr;
        lastRefinementSteps = steps;
        accuracyTargetMissed = missed;
        return estimate;
    }

    /**
     * Condition estimate of the values of the last factorization, as {@link #conditionEstimate(double[])} describes,
     * except that a verdict ({@code lazy}) first tries the power-of-2 scaling of the factorization. An estimate in any
     * scaling bounds the best-scaling one from above (up to the lower-bound nature of Hager-Higham, shared by both): when
     * it is below the singularity threshold and reliable ({@code eps x growth x estimate <= }
     * {@value #ESTIMATE_RELIABILITY}), it supports the regular verdict as well, and the iterated equilibration, which takes
     * 16 to 43 passes over the matrix on real Jacobians, is only run to rescue a matrix that looks singular or unreliable
     * because of its scaling. On the dumped RTE 1888 and 6515 matrices the power-of-2 estimate is 6 to 24 times the
     * equilibrated one, and below the threshold on every armed factorization (6.5e7 to 2.4e11).
     */
    private double estimateCondition(double[] values, boolean lazy) {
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
        System.arraycopy(rowScale, 0, estimatorRowScale, 0, n);
        System.arraycopy(colScale, 0, estimatorColScale, 0, n);
        lastEquilibrationPasses = 0;
        if (lazy) {
            double estimate = scaledEstimate(values);
            // the fallback has no reliability test of its own (its growth is bounded per step): growth 1
            double growth = fallback != null ? 1 : Math.max(factors.maxL, 1 / factors.reciprocalPivotGrowth());
            if (estimate <= options.singularConditionThreshold() && EPS * growth * estimate <= ESTIMATE_RELIABILITY) {
                return estimate;
            }
        }
        equilibrate(values);
        return scaledEstimate(values);
    }

    /** {@code ||R A C||_1} times the Hager-Higham estimate of {@code ||(R A C)^-1||_1}, with the estimator scale factors. */
    private double scaledEstimate(double[] values) {
        int n = analysis.n;
        CscPattern pattern = currentPattern();
        double norm = 0;
        for (int j = 0; j < n; j++) {
            double sum = 0;
            for (int e = pattern.colStart[j]; e < pattern.colStart[j + 1]; e++) {
                sum += Math.abs(values[e]) * estimatorRowScale[pattern.rowIndex[e]];
            }
            norm = Math.max(norm, sum * estimatorColScale[j]);
        }
        estimateSolveIndex = 0;
        return norm * ConditionEstimator.inverseNorm1(n, scaledSolver, estimatorX, estimatorZ, estimatorSign);
    }

    /**
     * Iterated 1-norm equilibration (Ruiz): passes dividing every row and every column by the square root of its
     * current 1-norm, computed from the same scaled matrix, until all 1-norms are within 10% of 1 or the iteration cap.
     */
    private void equilibrate(double[] values) {
        CscPattern pattern = currentPattern();
        int n = pattern.n;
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
            lastEquilibrationPasses++;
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
     * factors of the condition estimate. When refinement is armed, the first solve of each estimate is refined, and the
     * others too unless the factorization is an exact static one (no perturbed pivot, no fallback): its unrefined solves
     * have backward errors of about 5e-14 at most on real armed factorizations, far more than the digit an estimate
     * needs, and whether refinement converges, which decides the fallback in {@link #checkStaticFactorization}, depends
     * on the matrix and its factors, not on the right-hand side, so that one refined solve tells it. With perturbed
     * pivots (beyond the correction rank the solves are those of the perturbed matrix) or with the fallback (whose
     * verdict is that refinement does not converge), every solve is refined.
     */
    private void solveScaled(double[] v, boolean transposed) {
        int n = analysis.n;
        double[] before = transposed ? estimatorColScale : estimatorRowScale;
        double[] after = transposed ? estimatorRowScale : estimatorColScale;
        for (int i = 0; i < n; i++) {
            v[i] /= before[i];
        }
        boolean first = estimateSolveIndex++ == 0;
        boolean exactStatic = fallback == null && factors.perturbed == 0;
        if (refinementArmed && snapshotValid && (first || !exactStatic)) {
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
     * Above {@value #REFINEMENT_FAILURE}, that solve missed the accuracy target (see {@link #accuracyTargetMissed()}).
     */
    public double lastBackwardError() {
        return lastBackwardError;
    }

    /**
     * Returns whether a checked solve since the last factorization ended with a backward error above
     * {@value #REFINEMENT_FAILURE} (or not finite), refinement and the threshold-pivoting fallback included: the
     * accuracy target (requirement R41) was missed and the caller should treat the solution as unreliable (R47). Not
     * seen on real data; possible with non-finite right-hand sides, or a fallback that finds no pivot or stays
     * inaccurate. Reset by the next factorization; unchecked solves (refinement not armed) never set it.
     */
    public boolean accuracyTargetMissed() {
        return accuracyTargetMissed;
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
                factors.perturbed, refinementArmed, conditionEstimate, lastFactorizationNanos, lastKind, lastChangedFraction);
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

    /** The numeric state of the current factorization (tests): the primary or the second set of factors. */
    Factors factors() {
        return factors;
    }

    /**
     * Copy of the numeric state of the reference factorization: factors, per-column indicators, scale factors (slot
     * and caller numbering) and global indicators. Arrays allocated at the first copy.
     */
    private static final class ReferenceState {

        private double[] lx;
        private double[] ux;
        private double[] d;
        private int[] dPiv;
        private double[] slotRowScale;
        private double[] slotColScale;
        private double[] colMaxScaled;
        private double[] colMaxU;
        private double[] colMaxL;
        private double[] colMinPivot;
        private double[] rowScale;
        private double[] colScale;
        private double minPivot;
        private double maxL;
        private int swaps;
        private int perturbed;
        private boolean fallback;
        private boolean refinementArmed;
        private double conditionEstimate;

        void copyFrom(LuFactorization f) {
            Factors x = f.factors;
            lx = copy(x.lx, lx);
            ux = copy(x.ux, ux);
            d = copy(x.d, d);
            if (dPiv == null) {
                dPiv = new int[x.dPiv.length];
            }
            System.arraycopy(x.dPiv, 0, dPiv, 0, dPiv.length);
            slotRowScale = copy(x.rowScale, slotRowScale);
            slotColScale = copy(x.colScale, slotColScale);
            colMaxScaled = copy(x.colMaxScaled, colMaxScaled);
            colMaxU = copy(x.colMaxU, colMaxU);
            colMaxL = copy(x.colMaxL, colMaxL);
            colMinPivot = copy(x.colMinPivot, colMinPivot);
            rowScale = copy(f.rowScale, rowScale);
            colScale = copy(f.colScale, colScale);
            minPivot = x.minPivot;
            maxL = x.maxL;
            swaps = x.swaps;
            perturbed = x.perturbed;
            fallback = f.fallback != null;
            refinementArmed = f.refinementArmed;
            conditionEstimate = f.conditionEstimate;
        }

        /**
         * Whether the copied factors are those used by the solves of the reference: not when its pivots were perturbed
         * (the correction is not kept) or when it ended on the threshold-pivoting fallback (the static factors may
         * then be incomplete or inaccurate).
         */
        boolean isRestorable() {
            return perturbed == 0 && !fallback;
        }

        /** Copies {@code source} into {@code target}, allocated at the first copy (sizes are fixed by the analysis). */
        private static double[] copy(double[] source, double[] target) {
            double[] result = target != null ? target : new double[source.length];
            System.arraycopy(source, 0, result, 0, source.length);
            return result;
        }

        void copyTo(LuFactorization f) {
            Factors x = f.factors;
            System.arraycopy(lx, 0, x.lx, 0, lx.length);
            System.arraycopy(ux, 0, x.ux, 0, ux.length);
            System.arraycopy(d, 0, x.d, 0, d.length);
            System.arraycopy(dPiv, 0, x.dPiv, 0, dPiv.length);
            System.arraycopy(slotRowScale, 0, x.rowScale, 0, slotRowScale.length);
            System.arraycopy(slotColScale, 0, x.colScale, 0, slotColScale.length);
            System.arraycopy(colMaxScaled, 0, x.colMaxScaled, 0, colMaxScaled.length);
            System.arraycopy(colMaxU, 0, x.colMaxU, 0, colMaxU.length);
            System.arraycopy(colMaxL, 0, x.colMaxL, 0, colMaxL.length);
            System.arraycopy(colMinPivot, 0, x.colMinPivot, 0, colMinPivot.length);
            System.arraycopy(rowScale, 0, f.rowScale, 0, rowScale.length);
            System.arraycopy(colScale, 0, f.colScale, 0, colScale.length);
            copyScalarsTo(x);
        }

        /**
         * Copies back the blocks of the given block columns: their blocks of {@code L} and {@code D}, their column of
         * {@code D U} (each block {@code U(k, j)} is stored in the row of {@code D U} of block {@code k}, a descendant
         * that may not be given, at the position of {@code L(j, k)}), and their own row of {@code D U}.
         */
        void copyBlocksTo(LuFactorization f, int[] blocks, int count) {
            Factors x = f.factors;
            int s = f.analysis.s;
            int ss = s * s;
            Symbolic sym = f.analysis.symbolic;
            int[] lColStart = sym.lColStart;
            for (int t = 0; t < count; t++) {
                int k = blocks[t];
                int from = ss * lColStart[k];
                int length = ss * (lColStart[k + 1] - lColStart[k]);
                System.arraycopy(lx, from, x.lx, from, length);
                System.arraycopy(ux, from, x.ux, from, length);
                for (int q = sym.uColStart[k]; q < sym.uColStart[k + 1]; q++) {
                    int position = ss * sym.uColPos[q];
                    System.arraycopy(ux, position, x.ux, position, ss);
                }
                System.arraycopy(d, ss * k, x.d, ss * k, ss);
                x.dPiv[k] = dPiv[k];
                x.colMaxL[k] = colMaxL[k];
                x.colMinPivot[k] = colMinPivot[k];
                for (int slot = s * k; slot < s * k + s; slot++) {
                    x.rowScale[slot] = slotRowScale[slot];
                    x.colScale[slot] = slotColScale[slot];
                    x.colMaxScaled[slot] = colMaxScaled[slot];
                    x.colMaxU[slot] = colMaxU[slot];
                    int r = f.analysis.rowOfSlot[slot];
                    int c = f.analysis.columnOfSlot[slot];
                    if (r >= 0) {
                        f.rowScale[r] = rowScale[r];
                    }
                    if (c >= 0) {
                        f.colScale[c] = colScale[c];
                    }
                }
            }
            copyScalarsTo(x);
        }

        private void copyScalarsTo(Factors x) {
            x.minPivot = minPivot;
            x.maxL = maxL;
            x.swaps = swaps;
            x.perturbed = perturbed;
            x.perturbations.clear();
        }
    }
}
