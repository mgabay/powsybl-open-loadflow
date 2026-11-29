/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.equations;

import gnu.trove.list.array.TIntArrayList;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Slots of {@link JacobianReferenceLayout} (C3): only the columns paired on the diagonal with their variable.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class JacobianReferenceLayoutTest {

    @Test
    void testSlotColumns() {
        // column 0 paired on the diagonal with row 0 (key 100); column 1 naturally paired with the variable of row 0 too,
        // but not on the diagonal (row 1 has key 101); column 2 without paired variable
        long[] columnKeys = {10, 11, 12};
        long[] pairedRowKeys = {100, 100, JacobianReferenceLayout.NO_KEY};
        long[] rowKeys = {100, 101, 102};
        TIntArrayList rows = new TIntArrayList(new int[] {0, 1, 2});
        TIntArrayList columns = new TIntArrayList(new int[] {0, 1, 2});
        TIntArrayList indexes = new TIntArrayList(new int[] {0, 1, 2});
        JacobianReferenceLayout layout = new JacobianReferenceLayout(3, columnKeys, pairedRowKeys, rowKeys, rows, columns, indexes);
        assertEquals(0, layout.getSlotColumn(100));
        assertEquals(-1, layout.getSlotColumn(101));
        assertEquals(-1, layout.getSlotColumn(102));
        assertEquals(-1, layout.getSlotColumn(JacobianReferenceLayout.NO_KEY));
    }
}
