/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.lu;

/**
 * Cumulative operation counts and durations of one {@link LuFactorization} (requirements R18 and R61), for
 * instrumentation. Updated by the factorization it belongs to, so it shares its thread confinement.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
public final class LuCounters {

    long factorizations;
    long factorizationNanos;
    long failedFactorizations;
    long armedFactorizations;
    long perturbedFactorizations;
    long solves;
    long transposedSolves;
    long sparseSolves;
    long referenceFactorizations;
    long partialFactorizations;
    long partialRequestedFullPerformed;
    long partialChangedBlocks;
    long partialPathBlocks;
    long restores;
    long fallbacks;
    long rescuedSingularVerdicts;
    long directFallbacks;
    long overflowFallbacks;
    long unreliableEstimateFallbacks;
    long rescaleRetries;
    long solveNanos;
    long conditionEstimates;
    long refinedSolves;
    long refinementSteps;
    long refinementFailures;

    LuCounters() {
    }

    /** Returns the number of successful numeric factorizations. */
    public long getFactorizations() {
        return factorizations;
    }

    /** Returns the total duration of the numeric factorizations (successful or not), in nanoseconds. */
    public long getFactorizationNanos() {
        return factorizationNanos;
    }

    /** Returns the number of factorizations that failed (singular matrix, non-finite value). */
    public long getFailedFactorizations() {
        return failedFactorizations;
    }

    /** Returns the number of successful factorizations whose indicators armed refinement. */
    public long getArmedFactorizations() {
        return armedFactorizations;
    }

    /** Returns the number of successful factorizations with at least one perturbed pivot. */
    public long getPerturbedFactorizations() {
        return perturbedFactorizations;
    }

    /** Returns the number of solves, both orientations. */
    public long getSolves() {
        return solves;
    }

    /** Returns the number of transposed solves (included in {@link #getSolves()}). */
    public long getTransposedSolves() {
        return transposedSolves;
    }

    /**
     * Returns the number of sparse solves (one per right-hand side, included in {@link #getSolves()}), including those
     * done as dense refined solves.
     */
    public long getSparseSolves() {
        return sparseSolves;
    }

    /** Returns the number of reference factorizations ({@link LuFactorization#factorizeReference}, also in {@link #getFactorizations()}). */
    public long getReferenceFactorizations() {
        return referenceFactorizations;
    }

    /** Returns the number of partial factorizations actually done partially (also in {@link #getFactorizations()}). */
    public long getPartialFactorizations() {
        return partialFactorizations;
    }

    /**
     * Returns the number of partial factorizations requested but done as full ones (no reference for the map, too much
     * work on the paths, perturbed pivots): expected about zero in a security analysis with a base-state reference.
     */
    public long getPartialRequestedFullPerformed() {
        return partialRequestedFullPerformed;
    }

    /** Returns the total number of changed blocks over the partial factorizations. */
    public long getPartialChangedBlocks() {
        return partialChangedBlocks;
    }

    /** Returns the total number of recomputed block columns (path blocks) over the partial factorizations. */
    public long getPartialPathBlocks() {
        return partialPathBlocks;
    }

    /** Returns the number of returns to the reference ({@link LuFactorization#restoreReference()}). */
    public long getRestores() {
        return restores;
    }

    /**
     * Returns the number of factorizations replaced by the threshold-pivoting fallback (static pivoting and refinement
     * could not reach the accuracy target, a singular verdict with perturbed pivots was arbitrated, or
     * {@link LuOptions#forceFallback()}).
     */
    public long getFallbacks() {
        return fallbacks;
    }

    /**
     * Returns the number of singular verdicts of the static factorization, made unreliable by perturbed pivots,
     * overruled by the threshold-pivoting fallback (the matrix was regular; decision D57). Included in
     * {@link #getFallbacks()}.
     */
    public long getRescuedSingularVerdicts() {
        return rescuedSingularVerdicts;
    }

    /**
     * Returns the number of factorizations with perturbed pivots replaced by the threshold-pivoting fallback without
     * the static singularity check, after repeated rescued verdicts on their entry map (decision D57). Included in
     * {@link #getFallbacks()}.
     */
    public long getDirectFallbacks() {
        return directFallbacks;
    }

    /**
     * Returns the number of static factorizations of finite values whose elimination overflowed, replaced by the
     * threshold-pivoting fallback, which decided the verdict (decision D57). Included in {@link #getFallbacks()}.
     */
    public long getOverflowFallbacks() {
        return overflowFallbacks;
    }

    /**
     * Returns the number of regular verdicts of static factorizations not trusted because the growth of the factors
     * made their condition estimate unreliable, replaced by the threshold-pivoting fallback, which decided the verdict
     * (decision D57). Included in {@link #getFallbacks()}.
     */
    public long getUnreliableEstimateFallbacks() {
        return unreliableEstimateFallbacks;
    }

    /**
     * Returns the number of factorizations done again with fresh scale factors because the reused ones put a pivot
     * below the singularity check or perturbation threshold.
     */
    public long getRescaleRetries() {
        return rescaleRetries;
    }

    /** Returns the number of condition estimates (singularity checks and calls of {@link LuFactorization#conditionEstimate(double[])}). */
    public long getConditionEstimates() {
        return conditionEstimates;
    }

    /**
     * Returns the number of solves whose backward error was checked, and refined when needed, including the internal
     * solves of the condition estimates.
     */
    public long getRefinedSolves() {
        return refinedSolves;
    }

    /** Returns the total number of refinement steps. */
    public long getRefinementSteps() {
        return refinementSteps;
    }

    /**
     * Returns the number of checked solves whose backward error stayed above {@value LuFactorization#REFINEMENT_FAILURE}
     * after refinement, including the internal solves of the condition estimates (also of factorizations reported
     * singular).
     */
    public long getRefinementFailures() {
        return refinementFailures;
    }

    /** Returns the total duration of the solves, refinement included, in nanoseconds. */
    public long getSolveNanos() {
        return solveNanos;
    }
}
