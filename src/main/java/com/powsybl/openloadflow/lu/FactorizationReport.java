/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.lu;

/**
 * Indicators of a numeric factorization (requirement R18), all computed on the virtually scaled matrix
 * {@code R A C}, with power-of-2 row and column scale factors {@code R} and {@code C}.
 *
 * @param minScaledPivot smallest scaled magnitude of the pivots, before any perturbation
 * @param maxScaledL largest scaled magnitude of the entries of {@code L} ({@code r_i |l_ij| / r_j}), multipliers
 *                   inside the diagonal blocks excluded
 * @param reciprocalPivotGrowth smallest ratio, over the columns, of the largest scaled entry of the matrix to the
 *                              largest scaled entry of {@code U}; small values mean element growth
 * @param inBlockSwaps number of 2x2 diagonal blocks whose pivot rows were swapped
 * @param perturbedPivots number of pivots replaced by the perturbation threshold
 * @param refinementArmed whether solves with this factorization are refined
 * @param conditionEstimate estimate of the 1-norm condition number of the scaled matrix when the singularity check
 *                          ran (perturbed or tiny pivot), NaN otherwise
 * @param nanos duration of the factorization in nanoseconds, scaling pass included
 * @param kind full or partial factorization
 * @param changedFraction for a partial factorization, the fraction of the work of a full factorization on the
 *                        recomputed elimination tree paths (0 when nothing changed); 1 for a full factorization
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
public record FactorizationReport(double minScaledPivot,
                                  double maxScaledL,
                                  double reciprocalPivotGrowth,
                                  int inBlockSwaps,
                                  int perturbedPivots,
                                  boolean refinementArmed,
                                  double conditionEstimate,
                                  long nanos,
                                  Kind kind,
                                  double changedFraction) {

    /**
     * Kind of factorization.
     */
    public enum Kind {
        /** Full numeric factorization. */
        FULL,
        /** Partial factorization: the elimination tree paths of the changed blocks recomputed from the reference. */
        PARTIAL,
        /** Partial factorization requested, full factorization done (see {@link LuFactorization#factorizePartial}). */
        PARTIAL_REQUESTED_FULL_PERFORMED,
        /**
         * Factorization replaced, for its values, by the threshold-pivoting fallback (the indicators are those of the
         * static factorization).
         */
        FALLBACK
    }
}
