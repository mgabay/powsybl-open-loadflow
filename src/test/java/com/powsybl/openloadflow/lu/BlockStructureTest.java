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
class BlockStructureTest {

    @Test
    void none() {
        BlockStructure b = BlockStructure.none(3);
        assertEquals(3, b.size());
        assertEquals(3, b.itemCount());
        for (int j = 0; j < 3; j++) {
            assertEquals(-1, b.pairedRow(j));
            assertEquals(j, b.item(j));
        }
        assertEquals(0, BlockStructure.none(0).itemCount());
        assertThrows(IllegalArgumentException.class, () -> BlockStructure.none(-1));
    }

    @Test
    void itemsOfSizesOneToSixNumberedByBlockId() {
        // ids 9 (size 6), 2 (size 1), 5 (size 2), 0 (size 3): items numbered by increasing id: 0 -> 0, 2 -> 1, 5 -> 2, 9 -> 3
        int[] ids = {9, 9, 2, 9, 5, 9, 9, 5, 0, 9, 0, 0};
        int[] pairing = {-1, 3, 4, -1, -1, -1, 0, -1, -1, 11, -1, -1};
        BlockStructure b = BlockStructure.of(pairing, ids);
        assertEquals(12, b.size());
        assertEquals(4, b.itemCount());
        int[] expectedItems = {3, 3, 1, 3, 2, 3, 3, 2, 0, 3, 0, 0};
        for (int j = 0; j < 12; j++) {
            assertEquals(expectedItems[j], b.item(j));
            assertEquals(pairing[j], b.pairedRow(j));
        }
        // the caller arrays are copied
        pairing[1] = 5;
        ids[0] = 0;
        assertEquals(3, b.pairedRow(1));
        assertEquals(3, b.item(0));
    }

    @Test
    void invalidStructures() {
        assertThrows(IllegalArgumentException.class, () -> BlockStructure.of(new int[2], new int[3]));
        assertThrows(IllegalArgumentException.class, () -> BlockStructure.of(new int[] {2, -1}, new int[] {0, 1}));
        assertThrows(IllegalArgumentException.class, () -> BlockStructure.of(new int[] {-2, -1}, new int[] {0, 1}));
        assertThrows(IllegalArgumentException.class, () -> BlockStructure.of(new int[] {1, 1}, new int[] {0, 1}));
        assertThrows(IllegalArgumentException.class, () -> BlockStructure.of(new int[] {-1, -1}, new int[] {0, 2}));
        assertThrows(IllegalArgumentException.class, () -> BlockStructure.of(new int[] {-1, -1}, new int[] {-1, 0}));
        int[] none = new int[7];
        java.util.Arrays.fill(none, -1);
        // seven columns in one item: too large
        assertThrows(IllegalArgumentException.class, () -> BlockStructure.of(none, new int[7]));
        assertThrows(NullPointerException.class, () -> BlockStructure.of(null, new int[1]));
        assertThrows(NullPointerException.class, () -> BlockStructure.of(new int[1], null));
    }
}
