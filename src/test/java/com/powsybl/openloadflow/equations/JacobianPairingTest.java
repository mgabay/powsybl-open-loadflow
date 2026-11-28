/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.equations;

import com.powsybl.openloadflow.ac.equations.AcEquationType;
import com.powsybl.openloadflow.ac.equations.AcVariableType;
import org.junit.jupiter.api.Test;

import java.util.List;

import static com.powsybl.openloadflow.ac.equations.AcEquationType.*;
import static com.powsybl.openloadflow.ac.equations.AcVariableType.*;
import static org.junit.jupiter.api.Assertions.*;

/**
 * Unit tests of the pairing rules on hand-built structures (columns = equations, rows = variables).
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class JacobianPairingTest {

    /**
     * Rows: 0 = V of bus 0, 1 = phi of bus 0, 2 = V of bus 1, 3 = phi of bus 1, 4 = b of shunt 0.
     */
    private static final List<AcVariableType> ROW_TYPES = List.of(BUS_V, BUS_PHI, BUS_V, BUS_PHI, SHUNT_B);

    private static final int[] ROW_NUMS = {0, 0, 1, 1, 0};

    private static JacobianPairing<AcVariableType, AcEquationType> createPairing(List<AcEquationType> columnTypes, int[] columnNums, int[][] rowsByColumn) {
        int[] columnStart = new int[rowsByColumn.length + 1];
        int count = 0;
        for (int column = 0; column < rowsByColumn.length; column++) {
            columnStart[column] = count;
            count += rowsByColumn[column].length;
        }
        columnStart[rowsByColumn.length] = count;
        int[] rowIndices = new int[count];
        int i = 0;
        for (int[] rows : rowsByColumn) {
            for (int row : rows) {
                rowIndices[i++] = row;
            }
        }
        return new JacobianPairing<>(columnTypes, columnNums, ROW_TYPES, ROW_NUMS, columnStart, rowIndices);
    }

    private static void assertPairs(JacobianPairing<?, ?> pairing, int... expectedRowByColumn) {
        int pairCount = 0;
        for (int column = 0; column < expectedRowByColumn.length; column++) {
            int row = expectedRowByColumn[column];
            assertEquals(row, pairing.getPairedRow(column), "column " + column);
            if (row != -1) {
                assertEquals(column, pairing.getPairedColumn(row), "row " + row);
                pairCount++;
            }
        }
        assertEquals(pairCount, pairing.getPairCount());
    }

    @Test
    void testStructuralRules() {
        // column 0: P of bus 0 depends on phi0, V0 (two own variables: S2 cannot choose) and phi1
        // column 1: single variable equation on V1 (S1)
        // column 2: shunt equation depending on b0 and V0 (S2: the shunt's own variable b0)
        // column 3: Q of bus 1, depends on V1 and phi1: two own variables (S2 counts taken variables too), unpaired
        // column 4: P of bus 1, depends on phi0 and phi1 only (S2: phi1 is the only own variable)
        var pairing = createPairing(List.of(BUS_TARGET_P, BUS_TARGET_V, SHUNT_TARGET_B, BUS_TARGET_Q, BUS_TARGET_P),
                new int[] {0, 1, 0, 1, 1},
                new int[][] {{0, 1, 3}, {2}, {0, 4}, {2, 3}, {1, 3}});
        pairing.compute(null);
        assertPairs(pairing, -1, 2, 4, -1, 3);
        // row 0 (V0) and row 1 (phi0) are left to the solver, with columns 0 and 3
        assertEquals(-1, pairing.getPairedColumn(0));
        assertEquals(-1, pairing.getPairedColumn(1));
    }

    @Test
    void testForcedPairsBeforeOwnElementPairs() {
        // column 0: equation of bus 0 depending on V0 (own) and V1: S2 would take V0
        // column 1: single variable equation on V0, which must get it (S1 before S2, whatever the column order)
        var pairing = createPairing(List.of(BUS_TARGET_Q, BUS_TARGET_V),
                new int[] {0, 1},
                new int[][] {{0, 2}, {0}});
        pairing.compute(null);
        assertPairs(pairing, -1, 0);
    }

    @Test
    void testModelPairingFirst() {
        // column 0: P of bus 0 (phi0, V0, phi1), column 1: Q of bus 0 (phi0, V0), column 2: single variable on V1,
        // column 3: P of bus 1 (phi0, phi1, V1)
        var pairing = createPairing(List.of(BUS_TARGET_P, BUS_TARGET_Q, BUS_TARGET_V, BUS_TARGET_P),
                new int[] {0, 0, 1, 1},
                new int[][] {{0, 1, 3}, {0, 1}, {2}, {1, 2, 3}});
        pairing.compute(JacobianPairingTest::proposeAndCheckRejections);
        // column 1 (Q0) has two own variables (V0 and phi0): unpaired; column 2 lost V1 to the model pairing
        assertPairs(pairing, 1, -1, -1, 2);
    }

    /**
     * Model pairing of testModelPairingFirst, checking the lookups and every rejection case of the context.
     */
    private static void proposeAndCheckRejections(EquationVariablePairing.Context<AcVariableType, AcEquationType> context) {
        assertEquals(0, context.getColumn(BUS_TARGET_P, 0));
        assertEquals(3, context.getColumn(BUS_TARGET_P, 1));
        assertEquals(-1, context.getColumn(BUS_TARGET_PHI, 0)); // no such type in the structure
        assertEquals(-1, context.getColumn(BUS_TARGET_P, 7)); // no such element
        assertArrayEquals(new int[] {0, 1}, context.getEquationElementNums(BUS_TARGET_P));
        assertArrayEquals(new int[] {1}, context.getEquationElementNums(BUS_TARGET_V));
        assertArrayEquals(new int[0], context.getEquationElementNums(BUS_TARGET_PHI));
        assertEquals(4, context.getRow(SHUNT_B, 0));
        assertEquals(-1, context.getRow(BRANCH_RHO1, 0));
        assertEquals(-1, context.getRow(SHUNT_B, 1));

        // the model takes V1 for column 3 although column 2 has it as single variable: the model has priority
        assertTrue(context.pair(BUS_TARGET_P, 1, BUS_V, 1));
        // rejected: row already taken
        assertFalse(context.pair(BUS_TARGET_V, 1, BUS_V, 1));
        // rejected: no structural entry (Q of bus 0 does not depend on phi1)
        assertFalse(context.hasDerivative(1, 3));
        assertFalse(context.pair(BUS_TARGET_Q, 0, BUS_PHI, 1));
        // rejected: unknown equation or variable
        assertFalse(context.pair(BUS_TARGET_PHI, 0, BUS_PHI, 0));
        assertFalse(context.pair(BUS_TARGET_Q, 0, SHUNT_B, 3));
        assertFalse(context.pair(-1, 0));
        assertFalse(context.pair(0, 5));
        assertFalse(context.pair(99, 0));
        assertTrue(context.pair(BUS_TARGET_P, 0, BUS_PHI, 0));
        // rejected: column already paired
        assertFalse(context.pair(BUS_TARGET_P, 0, BUS_PHI, 1));
    }

    @Test
    void testNegativeElementNumbers() {
        // column 0: P of element -1 on phi0 (negative element number, e.g. from a custom equation system), column 1: Q
        // of bus 0 on V0
        var pairing = createPairing(List.of(BUS_TARGET_P, BUS_TARGET_Q), new int[] {-1, 0}, new int[][] {{1}, {0}});
        pairing.compute(context -> {
            // the negative element number cannot be looked up, the other items still can
            assertEquals(-1, context.getColumn(BUS_TARGET_P, -1));
            assertArrayEquals(new int[0], context.getEquationElementNums(BUS_TARGET_P));
            assertEquals(1, context.getColumn(BUS_TARGET_Q, 0));
            assertArrayEquals(new int[] {0}, context.getEquationElementNums(BUS_TARGET_Q));
            assertTrue(context.pair(BUS_TARGET_Q, 0, BUS_V, 0));
        });
        // column 0 is still paired by the structural rule S1 (single variable equation)
        assertPairs(pairing, 1, 0);
    }

    @Test
    void testEmptyStructure() {
        var pairing = new JacobianPairing<AcVariableType, AcEquationType>(List.of(), new int[0], List.of(), new int[0], new int[] {0}, new int[0]);
        pairing.compute(context -> {
            assertEquals(-1, context.getColumn(BUS_TARGET_P, 0));
            assertArrayEquals(new int[0], context.getEquationElementNums(BUS_TARGET_P));
        });
        assertEquals(0, pairing.getPairCount());
        assertFalse(pairing.hasDerivative(0, 0));
    }

    @Test
    void testInconsistentSizes() {
        List<AcEquationType> columnTypes = List.of(BUS_TARGET_P);
        int[] columnNums = {0};
        int[] columnStart = {0, 1};
        int[] badColumnStart = {0};
        int[] rowIndices = {0};
        assertThrows(IllegalArgumentException.class, () -> new JacobianPairing<>(columnTypes, columnNums, ROW_TYPES, ROW_NUMS, badColumnStart, rowIndices));
        int[] badColumnNums = {0, 1};
        assertThrows(IllegalArgumentException.class, () -> new JacobianPairing<>(columnTypes, badColumnNums, ROW_TYPES, ROW_NUMS, columnStart, rowIndices));
        int[] badRowNums = {0};
        assertThrows(IllegalArgumentException.class, () -> new JacobianPairing<>(columnTypes, columnNums, ROW_TYPES, badRowNums, columnStart, rowIndices));
    }
}
