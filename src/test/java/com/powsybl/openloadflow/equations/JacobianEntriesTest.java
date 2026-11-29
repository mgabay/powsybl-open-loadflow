/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.equations;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class JacobianEntriesTest {

    @Test
    void testColumnsAndSortedRows() {
        // 4 columns, columns 0 and 2 empty, more entries than the initial capacity
        JacobianEntries entries = new JacobianEntries(4, 1);
        for (int k = 0; k < 20; k++) {
            assertEquals(k, entries.add(k, 1, 0.5 * k, k % 2 == 0));
        }
        assertEquals(20, entries.add(3, 3, -1, true));
        assertEquals(21, entries.getCount());
        assertArrayEquals(new int[] {0, 0, 20, 20, 21}, entries.getColumnStart());
        assertTrue(entries.hasSortedRows());
        assertEquals(7, entries.getRow(7));
        assertEquals(3.5, entries.getValue(7));
        assertFalse(entries.hasActiveTerm(7));
        assertTrue(entries.hasActiveTerm(8));
    }

    @Test
    void testTrailingEmptyColumns() {
        JacobianEntries entries = new JacobianEntries(3, 4);
        entries.add(0, 0, 1, true);
        assertArrayEquals(new int[] {0, 1, 1, 1}, entries.getColumnStart());
        assertArrayEquals(new int[] {0, 0, 0}, new JacobianEntries(2, 4).getColumnStart());
    }

    @Test
    void testUnsortedOrDuplicatedRows() {
        JacobianEntries unsorted = new JacobianEntries(2, 4);
        unsorted.add(1, 0, 1, true);
        unsorted.add(0, 1, 1, true); // new column: rows may restart
        assertTrue(unsorted.hasSortedRows());
        unsorted.add(0, 1, 1, true); // duplicate
        assertFalse(unsorted.hasSortedRows());

        JacobianEntries decreasing = new JacobianEntries(1, 4);
        decreasing.add(2, 0, 1, true);
        decreasing.add(1, 0, 1, true);
        assertFalse(decreasing.hasSortedRows());
    }

    @Test
    void testColumnOrderIsRequired() {
        JacobianEntries entries = new JacobianEntries(2, 4);
        entries.add(0, 1, 1, true);
        assertThrows(IllegalArgumentException.class, () -> entries.add(0, 0, 1, true));
        assertThrows(IllegalArgumentException.class, () -> entries.add(0, 2, 1, true));
        assertThrows(IllegalArgumentException.class, () -> new JacobianEntries(2, 4).add(0, -1, 1, true));
    }
}
