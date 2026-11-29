/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.sensi;

import com.powsybl.commons.PowsyblException;
import org.junit.jupiter.api.Test;

import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Detection of the part common to the right-hand sides of several factor groups (the slack participation of active
 * power injections), solved once by the selected solves of the AC sensitivity analysis.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class SharedRhsPrefixTest {

    private static int[] rows(int length, int own) {
        int[] rows = new int[length + 1];
        Arrays.setAll(rows, k -> k < length ? 100 + k : own);
        return rows;
    }

    private static double[] values(int length, double participation) {
        double[] values = new double[length + 1];
        Arrays.setAll(values, k -> k < length ? participation : 1);
        return values;
    }

    @Test
    void testSharedPrefix() {
        // groups 0, 2 and 3 share 10 participation entries then their own bus; group 1 is a voltage target (one entry);
        // group 3 shares only 9 of them (a participation entry differs)
        int[][] rows = {rows(10, 1), {5}, rows(10, 2), rows(10, 3)};
        double[][] values = {values(10, -0.1), {1}, values(10, -0.1), values(10, -0.1)};
        values[3][9] = -0.2;
        int length = AcSensitivityAnalysis.sharedPrefixLength(rows, values);
        assertEquals(9, length);
        int first = AcSensitivityAnalysis.firstSharing(rows);
        assertEquals(0, first);
        assertTrue(AcSensitivityAnalysis.hasPrefix(rows[2], values[2], rows[first], values[first], length));
        assertTrue(AcSensitivityAnalysis.hasPrefix(rows[3], values[3], rows[first], values[first], length));
        assertFalse(AcSensitivityAnalysis.hasPrefix(rows[1], values[1], rows[first], values[first], length));

        // a group whose prefix differs in its first entry does not share
        int[][] rows2 = {rows(10, 1), rows(10, 2), rows(10, 3)};
        double[][] values2 = {values(10, -0.1), values(10, -0.1), values(10, -0.1)};
        rows2[2][0] = 99;
        assertEquals(10, AcSensitivityAnalysis.sharedPrefixLength(rows2, values2));
        assertFalse(AcSensitivityAnalysis.hasPrefix(rows2[2], values2[2], rows2[0], values2[0], 10));

        // fewer common entries than the threshold, a single long group, or no group: no shared part
        assertEquals(0, AcSensitivityAnalysis.sharedPrefixLength(new int[][] {rows(5, 1), rows(5, 2)}, new double[][] {values(5, -0.2), values(5, -0.2)}));
        assertEquals(0, AcSensitivityAnalysis.sharedPrefixLength(new int[][] {rows(10, 1), {5}}, new double[][] {values(10, -0.1), {1}}));
        assertEquals(0, AcSensitivityAnalysis.sharedPrefixLength(new int[0][], new double[0][]));
    }

    @Test
    void testFactorsGroupCount() {
        AbstractSensitivityAnalysis.checkFactorsGroupCount(1000, 1000);
        assertThrows(PowsyblException.class, () -> AbstractSensitivityAnalysis.checkFactorsGroupCount(1_000_000, 1000));
    }
}
