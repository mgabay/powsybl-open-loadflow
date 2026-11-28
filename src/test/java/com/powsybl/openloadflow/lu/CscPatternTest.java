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
class CscPatternTest {

    @Test
    void validPatternIsCopied() {
        int[] colStart = {0, 2, 2, 4, 99};
        int[] rowIndex = {2, 0, 1, 1, 7};
        CscPattern p = new CscPattern(3, colStart, rowIndex);
        colStart[1] = 0;
        rowIndex[0] = 1;
        assertEquals(3, p.size());
        assertEquals(4, p.nonZeroCount());
        assertEquals(2, p.columnStart(1));
        assertEquals(2, p.columnStart(2));
        assertEquals(4, p.columnStart(3));
        // unsorted rows and duplicates (row 1 twice in column 2) are accepted as given
        assertEquals(2, p.rowIndex(0));
        assertEquals(1, p.rowIndex(2));
        assertEquals(1, p.rowIndex(3));
    }

    @Test
    void emptyAndOrderOne() {
        CscPattern empty = new CscPattern(0, new int[] {0}, new int[0]);
        assertEquals(0, empty.size());
        assertEquals(0, empty.nonZeroCount());
        CscPattern one = new CscPattern(1, new int[] {0, 1}, new int[] {0});
        assertEquals(1, one.nonZeroCount());
        CscPattern emptyColumns = new CscPattern(2, new int[] {0, 0, 0}, new int[0]);
        assertEquals(0, emptyColumns.nonZeroCount());
    }

    @Test
    void invalidPatterns() {
        int[] rows = {0};
        assertThrows(IllegalArgumentException.class, () -> new CscPattern(-1, new int[] {0}, rows));
        assertThrows(IllegalArgumentException.class, () -> new CscPattern(2, new int[] {0, 1}, rows));
        assertThrows(IllegalArgumentException.class, () -> new CscPattern(1, new int[] {1, 1}, rows));
        assertThrows(IllegalArgumentException.class, () -> new CscPattern(2, new int[] {0, 1, 0}, rows));
        assertThrows(IllegalArgumentException.class, () -> new CscPattern(1, new int[] {0, 2}, rows));
        assertThrows(IllegalArgumentException.class, () -> new CscPattern(1, new int[] {0, 1}, new int[] {1}));
        assertThrows(IllegalArgumentException.class, () -> new CscPattern(1, new int[] {0, 1}, new int[] {-1}));
        assertThrows(NullPointerException.class, () -> new CscPattern(1, null, rows));
        assertThrows(NullPointerException.class, () -> new CscPattern(1, new int[] {0, 1}, null));
    }
}
