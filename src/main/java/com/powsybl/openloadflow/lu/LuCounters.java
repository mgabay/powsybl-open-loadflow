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
