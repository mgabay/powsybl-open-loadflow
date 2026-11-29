/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.lu;

/**
 * Numeric kernel of a kernel block size (decision D16 of the design): numeric factorization and triangular solves on
 * internally numbered vectors. Kernels work on primitive arrays only, so that another implementation (e.g. a SIMD or
 * native backend) could be added without touching the analysis or the API, and pass the same tests.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
interface NumericKernel {

    /**
     * Factorizes the values in {@code factors}, using its scale factors, and sets its indicators.
     *
     * @param factors the numeric state, whose work vector is all zero on entry
     * @param map the entry map of the values
     * @param values caller values in entry order
     * @param perturbationThreshold scaled pivot magnitude below which a pivot is perturbed (or reported)
     * @param perturbation whether tiny pivots are perturbed rather than reported
     * @return {@link Factors#OK}, {@link Factors#NON_FINITE} or {@link Factors#TINY_PIVOT}; on failure the work
     *         vector may be left non-zero and the factors are meaningless
     */
    int factorize(Factors factors, EntryMap map, double[] values, double perturbationThreshold, boolean perturbation);

    /**
     * Solves {@code L (D U) y = y} in place, {@code y} in slot numbering.
     */
    void solve(Factors factors, double[] y);

    /**
     * Solves {@code (L (D U))^T y = y} in place, {@code y} in slot numbering.
     */
    void solveTransposed(Factors factors, double[] y);
}
