/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.lu;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class LuOptionsTest {

    @Test
    void defaults() {
        LuOptions o = LuOptions.DEFAULT;
        assertEquals(LuOptions.KernelSelection.AUTO, o.kernel());
        assertEquals(0.25, o.maxPaddingFraction());
        assertEquals(16, o.denseNodeMinDegree());
        assertEquals(10, o.denseNodeFactor());
        assertEquals(50, o.orderingWorkCapFactor());
        assertTrue(o.perturbation());
        assertEquals(1.5e-8, o.perturbationThreshold());
        assertEquals(1e3, o.maxLThreshold());
        assertEquals(1e-2, o.rgrowthThreshold());
        assertEquals(1e-8, o.singularPivotThreshold());
        assertEquals(1e12, o.singularConditionThreshold());
        assertEquals(LuOptions.AccuracyPolicy.TRIGGERED, o.accuracyPolicy());
        assertEquals(3, o.refinementMaxSteps());
        assertEquals(10, o.refinementMaxStepsPerturbed());
        assertFalse(o.rescaleEveryFactorization());
        assertEquals(32, o.panelWidth());
        assertFalse(o.supervariables());
        assertFalse(o.forceFallback());
        assertEquals(0, o.partialChangeTolerance());
    }

    @Test
    void builderRoundTrip() {
        LuOptions o = LuOptions.builder()
                .kernel(LuOptions.KernelSelection.SCALAR)
                .maxPaddingFraction(0)
                .denseNodeMinDegree(3)
                .denseNodeFactor(2)
                .orderingWorkCapFactor(1)
                .perturbation(false)
                .perturbationThreshold(1e-6)
                .maxLThreshold(10)
                .rgrowthThreshold(0.5)
                .singularPivotThreshold(1e-6)
                .singularConditionThreshold(1e10)
                .accuracyPolicy(LuOptions.AccuracyPolicy.STRICT)
                .refinementMaxSteps(0)
                .refinementMaxStepsPerturbed(1)
                .rescaleEveryFactorization(true)
                .panelWidth(64)
                .supervariables(true)
                .forceFallback(true)
                .partialChangeTolerance(1e-15)
                .build();
        assertEquals(LuOptions.KernelSelection.SCALAR, o.kernel());
        assertEquals(0, o.maxPaddingFraction());
        assertEquals(3, o.denseNodeMinDegree());
        assertEquals(2, o.denseNodeFactor());
        assertEquals(1, o.orderingWorkCapFactor());
        assertFalse(o.perturbation());
        assertEquals(1e-6, o.perturbationThreshold());
        assertEquals(10, o.maxLThreshold());
        assertEquals(0.5, o.rgrowthThreshold());
        assertEquals(1e-6, o.singularPivotThreshold());
        assertEquals(1e10, o.singularConditionThreshold());
        assertEquals(LuOptions.AccuracyPolicy.STRICT, o.accuracyPolicy());
        assertEquals(0, o.refinementMaxSteps());
        assertEquals(1, o.refinementMaxStepsPerturbed());
        assertTrue(o.rescaleEveryFactorization());
        assertEquals(64, o.panelWidth());
        assertTrue(o.supervariables());
        assertTrue(o.forceFallback());
        assertEquals(1e-15, o.partialChangeTolerance());
        assertEquals(o, o.toBuilder().build());
        assertEquals(LuOptions.DEFAULT, LuOptions.DEFAULT.toBuilder().build());
    }

    @Test
    void invalidValues() {
        LuOptions.Builder b = LuOptions.builder();
        assertThrows(IllegalArgumentException.class, () -> b.maxPaddingFraction(-0.1).build());
        assertThrows(IllegalArgumentException.class, () -> LuOptions.builder().denseNodeMinDegree(0).build());
        assertThrows(IllegalArgumentException.class, () -> LuOptions.builder().denseNodeFactor(0).build());
        assertThrows(IllegalArgumentException.class, () -> LuOptions.builder().orderingWorkCapFactor(Double.NaN).build());
        assertThrows(IllegalArgumentException.class, () -> LuOptions.builder().perturbationThreshold(Double.POSITIVE_INFINITY).build());
        assertThrows(IllegalArgumentException.class, () -> LuOptions.builder().maxLThreshold(-1).build());
        assertThrows(IllegalArgumentException.class, () -> LuOptions.builder().rgrowthThreshold(0).build());
        assertThrows(IllegalArgumentException.class, () -> LuOptions.builder().singularPivotThreshold(0).build());
        assertThrows(IllegalArgumentException.class, () -> LuOptions.builder().singularConditionThreshold(0).build());
        assertThrows(IllegalArgumentException.class, () -> LuOptions.builder().refinementMaxSteps(-1).build());
        assertThrows(IllegalArgumentException.class, () -> LuOptions.builder().refinementMaxStepsPerturbed(-1).build());
        assertThrows(IllegalArgumentException.class, () -> LuOptions.builder().panelWidth(0).build());
        assertThrows(IllegalArgumentException.class, () -> LuOptions.builder().panelWidth(65).build());
        assertThrows(IllegalArgumentException.class, () -> LuOptions.builder().partialChangeTolerance(-1e-16).build());
        assertThrows(IllegalArgumentException.class, () -> LuOptions.builder().partialChangeTolerance(Double.NaN).build());
        assertThrows(NullPointerException.class, () -> LuOptions.builder().kernel(null).build());
        assertThrows(NullPointerException.class, () -> LuOptions.builder().accuracyPolicy(null).build());
    }
}
