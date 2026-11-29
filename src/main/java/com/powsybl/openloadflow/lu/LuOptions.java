/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.lu;

import java.util.Objects;

/**
 * Options of the analysis and of the numeric factorization. Immutable; {@link #DEFAULT} holds the default values and
 * {@link #builder()} creates variants.
 * <p>
 * The accuracy thresholds come from a study of static in-block pivoting on 480 real Open Load Flow solves (RTE 1888
 * and 6515 Jacobians: load flows, security and sensitivity analyses, stressed and diverging Newton iterates) and on
 * synthetic singular and badly pivoted variants; each component documents its source and margin.
 *
 * @param kernel kernel block size selection (see {@link KernelSelection})
 * @param maxPaddingFraction largest fraction of padded unknowns, relative to the order, for which {@link KernelSelection#AUTO}
 *                           selects the 2x2 block kernel: a 1x1 item costs a padded 2x2 block, about 4 times the work of
 *                           a scalar, so the scalar kernel is preferred when many items are 1x1. Default 0.25.
 * @param denseNodeMinDegree with {@code denseNodeFactor}: a block of the block graph is dense, and ordered last instead of
 *                           by minimum degree, if its degree exceeds {@code max(denseNodeMinDegree, denseNodeFactor * sqrt(blocks))}.
 *                           This covers rows that are not local to a bus (slack distribution, controllers), which would
 *                           make minimum degree quadratic. Default 16.
 * @param denseNodeFactor see {@code denseNodeMinDegree}; default 10, the dense row rule of approximate minimum degree
 *                        (Amestoy, Davis and Duff, 1996)
 * @param orderingWorkCapFactor the minimum degree ordering is abandoned for the natural order (with dense nodes still
 *                              last) when its work exceeds this factor times the number of entries of the block graph.
 *                              Default 50: real grids need about 5 (RTE 6515: 87k updates for 16k graph entries).
 * @param perturbation whether tiny pivots are perturbed (default) or reported as singular directly
 * @param perturbationThreshold scaled pivot magnitude below which a pivot is perturbed to this magnitude (keeping its
 *                              sign) and refinement is armed. Default 1.5e-8 (about the square root of the machine
 *                              epsilon, the static pivoting recipe of Li and Demmel, 2003); never reached on real data,
 *                              whose smallest scaled pivot is 1.1e-5.
 * @param maxLThreshold refinement is armed when the largest scaled entry of {@code L} exceeds this value. Default 1e3:
 *                      in the accuracy study it fired on 3.3% of 480 real solves and on all solves whose unrefined
 *                      backward error exceeded 1e-13 (largest value 2.6e2 elsewhere). This implementation scales rows to
 *                      [1, 2) rather than [0.71, 1.41), so that scaled ratios differ by up to 2x from the study, and its
 *                      minimum degree order differs: on the non-stressed RTE 6515 matrices it measures 2.6e2 (margin
 *                      3.9x).
 * @param rgrowthThreshold refinement is armed when the scaled reciprocal pivot growth (smallest ratio of the largest
 *                         entry of a column of the scaled matrix to the largest entry of the same column of the scaled
 *                         {@code U}) is below this value. Default 1e-2, same calibration as {@code maxLThreshold} (0.1-0.3
 *                         on non-stressed data in the study, 0.37-0.49 on the non-stressed RTE AC matrices here). When
 *                         the scale factors are reused, the column maxima of the matrix are those of the last scaling,
 *                         an approximation.
 * @param singularPivotThreshold below this smallest scaled pivot refinement is armed, and with it the singularity check
 *                               with a condition estimate (which also runs when a pivot was perturbed or the growth
 *                               indicators arm refinement). Default 1e-8: real data is above 1.1e-5, exactly singular
 *                               variants below 5e-13.
 * @param singularConditionThreshold a checked matrix is reported singular when the estimated 1-norm condition number of
 *                                   the scaled matrix exceeds this value. Default 1e12: between a badly pivoted regular
 *                                   matrix (4e5) and singular variants (above 1e13). It should not exceed about 1e12,
 *                                   the reciprocal of the backward error that refinement must reach: the verdict of
 *                                   exactly singular matrices relies on refinement failing above it.
 * @param accuracyPolicy when solves are refined (see {@link AccuracyPolicy})
 * @param refinementMaxSteps largest number of refinement steps per solve. Default 3 (one step was always enough on
 *                           real data).
 * @param refinementMaxStepsPerturbed largest number of refinement steps per solve when a pivot was perturbed. Default 10:
 *                                    convergence is slower when a perturbation of relative size 1.5e-8 must be corrected.
 * @param rescaleEveryFactorization whether the scale factors are recomputed at every factorization (true) or only at
 *                                  the first factorization of a numeric object (default false: Newton iterations change
 *                                  values smoothly, and the scale factors only steer pivot choices and indicators;
 *                                  measured on the dumped Newton sequences: reuse only arms refinement on 2 more of 477
 *                                  solves, while rescaling costs about 45% of a refactorization on RTE 6515)
 * @param panelWidth number of right-hand sides solved together by the multiple right-hand side solves (1 to 64), which
 *                   allocate a panel of {@code 8 * panelWidth} bytes per unknown at first use. Default 32: on RTE 6515
 *                   (32 right-hand sides, gather and scatter included), 45 to 51 us per right-hand side, against 56 for
 *                   16, 65 for 8, 88 for 4 and 115 one at a time; the panel then takes 3.3 MB
 * @param forceFallback whether every factorization is replaced by the threshold-pivoting fallback (tests of the
 *                      fallback on the whole test suite; default false); a return to the reference factorization
 *                      ({@link LuFactorization#restoreReference()}) restores the static factors
 * @param supervariables whether single-column items with the same couplings are grouped by pairs into 2x2 blocks
 *                       (decision D12 of the design, for matrices given without their blocks, such as through a
 *                       generic matrix adapter). Default false: the caller's items are used as given
 * @param partialChangeTolerance relative difference below which a value is considered unchanged by a partial
 *                               factorization ({@link LuFactorization#factorizePartial}): {@code |v - r| <= tolerance
 *                               max(|v|, |r|)} for a value {@code v} and its reference value {@code r}. Default 0: bit
 *                               for bit comparison, the partial factorization being then bitwise a full one with the
 *                               same scale factors. A tolerance of a few ulps keeps the factorization partial when the
 *                               caller recomputes values that differ only by rounding (it then factorizes a matrix
 *                               within this relative distance of the given one, componentwise, which adds about this
 *                               tolerance to the componentwise backward error)
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
public record LuOptions(KernelSelection kernel,
                        double maxPaddingFraction,
                        int denseNodeMinDegree,
                        double denseNodeFactor,
                        double orderingWorkCapFactor,
                        boolean perturbation,
                        double perturbationThreshold,
                        double maxLThreshold,
                        double rgrowthThreshold,
                        double singularPivotThreshold,
                        double singularConditionThreshold,
                        AccuracyPolicy accuracyPolicy,
                        int refinementMaxSteps,
                        int refinementMaxStepsPerturbed,
                        boolean rescaleEveryFactorization,
                        int panelWidth,
                        boolean supervariables,
                        boolean forceFallback,
                        double partialChangeTolerance) {

    /**
     * Kernel block size selection.
     */
    public enum KernelSelection {
        /** 2x2 block kernel if padding stays below {@code maxPaddingFraction}, scalar kernel otherwise. */
        AUTO,
        /** Scalar kernel: every unknown is its own block. */
        SCALAR,
        /** 2x2 block kernel, whatever the padding. */
        BLOCK_2X2
    }

    /**
     * When solves are refined.
     */
    public enum AccuracyPolicy {
        /** Refinement only when the factorization indicators (or a perturbed pivot) arm it, or when the caller asks. */
        TRIGGERED,
        /** Backward error checked and refined on every solve (development and tests). */
        STRICT,
        /** Never refined, even when armed (tests of the unrefined factorization). */
        NONE
    }

    /** Default options. */
    public static final LuOptions DEFAULT = builder().build();

    /**
     * Validates the components.
     */
    public LuOptions {
        Objects.requireNonNull(kernel);
        Objects.requireNonNull(accuracyPolicy);
        checkPositive("maxPaddingFraction", maxPaddingFraction, true);
        if (denseNodeMinDegree < 1) {
            throw new IllegalArgumentException("denseNodeMinDegree must be positive: " + denseNodeMinDegree);
        }
        checkPositive("denseNodeFactor", denseNodeFactor, false);
        checkPositive("orderingWorkCapFactor", orderingWorkCapFactor, false);
        checkPositive("perturbationThreshold", perturbationThreshold, false);
        checkPositive("maxLThreshold", maxLThreshold, false);
        checkPositive("rgrowthThreshold", rgrowthThreshold, false);
        checkPositive("singularPivotThreshold", singularPivotThreshold, false);
        checkPositive("singularConditionThreshold", singularConditionThreshold, false);
        if (refinementMaxSteps < 0 || refinementMaxStepsPerturbed < 0) {
            throw new IllegalArgumentException("Refinement step budgets must be non-negative");
        }
        if (panelWidth < 1 || panelWidth > 64) {
            throw new IllegalArgumentException("panelWidth must be between 1 and 64: " + panelWidth);
        }
        checkPositive("partialChangeTolerance", partialChangeTolerance, true);
    }

    private static void checkPositive(String name, double value, boolean zeroAllowed) {
        if (!(value > 0 || zeroAllowed && value == 0) || !Double.isFinite(value)) {
            throw new IllegalArgumentException(name + " must be " + (zeroAllowed ? "non-negative" : "positive") + " and finite: " + value);
        }
    }

    /**
     * Returns a builder initialized with the default values.
     */
    public static Builder builder() {
        return new Builder();
    }

    /**
     * Returns a builder initialized with these options.
     */
    public Builder toBuilder() {
        return new Builder(this);
    }

    /**
     * Builder of {@link LuOptions}; see the record component of the same name for the meaning of each setter.
     */
    public static final class Builder {

        private KernelSelection kernel = KernelSelection.AUTO;
        private double maxPaddingFraction = 0.25;
        private int denseNodeMinDegree = 16;
        private double denseNodeFactor = 10;
        private double orderingWorkCapFactor = 50;
        private boolean perturbation = true;
        private double perturbationThreshold = 1.5e-8;
        private double maxLThreshold = 1e3;
        private double rgrowthThreshold = 1e-2;
        private double singularPivotThreshold = 1e-8;
        private double singularConditionThreshold = 1e12;
        private AccuracyPolicy accuracyPolicy = AccuracyPolicy.TRIGGERED;
        private int refinementMaxSteps = 3;
        private int refinementMaxStepsPerturbed = 10;
        private boolean rescaleEveryFactorization = false;
        private int panelWidth = 32;
        private boolean supervariables = false;
        private boolean forceFallback = false;
        private double partialChangeTolerance = 0;

        private Builder() {
        }

        private Builder(LuOptions o) {
            kernel = o.kernel;
            maxPaddingFraction = o.maxPaddingFraction;
            denseNodeMinDegree = o.denseNodeMinDegree;
            denseNodeFactor = o.denseNodeFactor;
            orderingWorkCapFactor = o.orderingWorkCapFactor;
            perturbation = o.perturbation;
            perturbationThreshold = o.perturbationThreshold;
            maxLThreshold = o.maxLThreshold;
            rgrowthThreshold = o.rgrowthThreshold;
            singularPivotThreshold = o.singularPivotThreshold;
            singularConditionThreshold = o.singularConditionThreshold;
            accuracyPolicy = o.accuracyPolicy;
            refinementMaxSteps = o.refinementMaxSteps;
            refinementMaxStepsPerturbed = o.refinementMaxStepsPerturbed;
            rescaleEveryFactorization = o.rescaleEveryFactorization;
            panelWidth = o.panelWidth;
            supervariables = o.supervariables;
            partialChangeTolerance = o.partialChangeTolerance;
            forceFallback = o.forceFallback;
        }

        /** Sets {@link LuOptions#kernel()}. */
        public Builder kernel(KernelSelection value) {
            kernel = value;
            return this;
        }

        /** Sets {@link LuOptions#maxPaddingFraction()}. */
        public Builder maxPaddingFraction(double value) {
            maxPaddingFraction = value;
            return this;
        }

        /** Sets {@link LuOptions#denseNodeMinDegree()}. */
        public Builder denseNodeMinDegree(int value) {
            denseNodeMinDegree = value;
            return this;
        }

        /** Sets {@link LuOptions#denseNodeFactor()}. */
        public Builder denseNodeFactor(double value) {
            denseNodeFactor = value;
            return this;
        }

        /** Sets {@link LuOptions#orderingWorkCapFactor()}. */
        public Builder orderingWorkCapFactor(double value) {
            orderingWorkCapFactor = value;
            return this;
        }

        /** Sets {@link LuOptions#perturbation()}. */
        public Builder perturbation(boolean value) {
            perturbation = value;
            return this;
        }

        /** Sets {@link LuOptions#perturbationThreshold()}. */
        public Builder perturbationThreshold(double value) {
            perturbationThreshold = value;
            return this;
        }

        /** Sets {@link LuOptions#maxLThreshold()}. */
        public Builder maxLThreshold(double value) {
            maxLThreshold = value;
            return this;
        }

        /** Sets {@link LuOptions#rgrowthThreshold()}. */
        public Builder rgrowthThreshold(double value) {
            rgrowthThreshold = value;
            return this;
        }

        /** Sets {@link LuOptions#singularPivotThreshold()}. */
        public Builder singularPivotThreshold(double value) {
            singularPivotThreshold = value;
            return this;
        }

        /** Sets {@link LuOptions#singularConditionThreshold()}. */
        public Builder singularConditionThreshold(double value) {
            singularConditionThreshold = value;
            return this;
        }

        /** Sets {@link LuOptions#accuracyPolicy()}. */
        public Builder accuracyPolicy(AccuracyPolicy value) {
            accuracyPolicy = value;
            return this;
        }

        /** Sets {@link LuOptions#refinementMaxSteps()}. */
        public Builder refinementMaxSteps(int value) {
            refinementMaxSteps = value;
            return this;
        }

        /** Sets {@link LuOptions#refinementMaxStepsPerturbed()}. */
        public Builder refinementMaxStepsPerturbed(int value) {
            refinementMaxStepsPerturbed = value;
            return this;
        }

        /** Sets {@link LuOptions#rescaleEveryFactorization()}. */
        public Builder rescaleEveryFactorization(boolean value) {
            rescaleEveryFactorization = value;
            return this;
        }

        /** Sets {@link LuOptions#panelWidth()}. */
        public Builder panelWidth(int value) {
            panelWidth = value;
            return this;
        }

        /** Sets {@link LuOptions#supervariables()}. */
        public Builder supervariables(boolean value) {
            supervariables = value;
            return this;
        }

        /** Sets {@link LuOptions#partialChangeTolerance()}. */
        public Builder partialChangeTolerance(double value) {
            partialChangeTolerance = value;
            return this;
        }

        /** Sets {@link LuOptions#forceFallback()}. */
        public Builder forceFallback(boolean value) {
            forceFallback = value;
            return this;
        }

        /**
         * Builds the options.
         *
         * @throws IllegalArgumentException if a value is out of range
         */
        public LuOptions build() {
            return new LuOptions(kernel, maxPaddingFraction, denseNodeMinDegree, denseNodeFactor, orderingWorkCapFactor,
                    perturbation, perturbationThreshold, maxLThreshold, rgrowthThreshold, singularPivotThreshold,
                    singularConditionThreshold, accuracyPolicy, refinementMaxSteps, refinementMaxStepsPerturbed,
                    rescaleEveryFactorization, panelWidth, supervariables, forceFallback, partialChangeTolerance);
        }
    }
}
