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
    long solveNanos;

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

    /** Returns the total duration of the solves, in nanoseconds. */
    public long getSolveNanos() {
        return solveNanos;
    }
}
