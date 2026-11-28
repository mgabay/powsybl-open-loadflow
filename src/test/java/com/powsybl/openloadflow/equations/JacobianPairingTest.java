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

import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Random;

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
        // after S1 and S2: columns 1, 2, 4 paired with rows 2, 4, 3; columns 0 and 3, rows 0 and 1 left over, then S3:
        // column 0 takes the free row 0 directly; column 3 takes row 3 from column 4, which takes the free row 1
        assertPairs(pairing, 0, 2, 4, 3, 1);
    }

    @Test
    void testAugmentingPathMovesFewestPairs() {
        // a chain of model pairs (column i, row i) for i = 0..3, where column i also depends on row i + 1, and an
        // unpaired column 4 depending on rows 0 and 2; row 4 is the only free row
        // the path through row 0 moves 4 pairs (columns 0 to 3 each shift by one row), the path through row 2 only 2
        List<AcEquationType> columnTypes = List.of(BUS_TARGET_P, BUS_TARGET_P, BUS_TARGET_P, BUS_TARGET_P, BUS_TARGET_Q);
        int[] columnNums = {0, 1, 2, 3, 0};
        int[][] rowsByColumn = {{0, 1}, {1, 2}, {2, 3}, {3, 4}, {0, 2}};
        var pairing = createChainPairing(columnTypes, columnNums, rowsByColumn);
        pairing.compute(context -> {
            for (int i = 0; i < 4; i++) {
                assertTrue(context.pair(i, i));
            }
        });
        // shortest path: column 4 takes row 2, column 2 takes row 3, column 3 takes row 4; columns 0 and 1 keep their rows
        assertPairs(pairing, 0, 1, 3, 4, 2);
    }

    @Test
    void testStructurallySingularColumnLeftUnpaired() {
        // columns 0 and 1 both depend on row 0 only: one of them cannot be paired; column 2 still finds row 1 through
        // the rows skipped after the failed search of column 1
        List<AcEquationType> columnTypes = List.of(BUS_TARGET_P, BUS_TARGET_P, BUS_TARGET_P);
        int[] columnNums = {0, 1, 2};
        int[][] rowsByColumn = {{0}, {0}, {0, 1}};
        var pairing = createChainPairing(columnTypes, columnNums, rowsByColumn);
        pairing.compute(null);
        assertPairs(pairing, 0, -1, 1);
    }

    @Test
    void testAugmentingPathKeepsVariableTypes() {
        // rows: 0 = phi0, 1 = V0, 2 = phi1 (free), 3 = phi2, 4 = phi3 (free)
        // column 0: P of bus 0 (phi0, V0: two own variables, unpaired by S2)
        // columns 1, 2, 3: model pairs with phi0, V0, phi2; column 1 also depends on phi2, column 2 on phi1,
        // column 3 on phi3
        // shortest path: column 0 -> V0 (column 2) -> phi1, but column 2 would move from a voltage to an angle; the
        // longer path column 0 -> phi0 (column 1) -> phi2 (column 3) -> phi3 keeps the variable type of each moved column
        List<AcEquationType> columnTypes = List.of(BUS_TARGET_P, BUS_TARGET_P, BUS_TARGET_Q, BUS_TARGET_P);
        int[] columnNums = {0, 1, 1, 2};
        List<AcVariableType> rowTypes = List.of(BUS_PHI, BUS_V, BUS_PHI, BUS_PHI, BUS_PHI);
        int[] rowNums = {0, 0, 1, 2, 3};
        int[][] rowsByColumn = {{0, 1}, {0, 3}, {1, 2}, {3, 4}};
        var pairing = createPairing(columnTypes, columnNums, rowTypes, rowNums, rowsByColumn);
        pairing.compute(context -> {
            assertTrue(context.pair(1, 0));
            assertTrue(context.pair(2, 1));
            assertTrue(context.pair(3, 3));
        });
        assertPairs(pairing, 0, 3, 1, 4);

        // without a type preserving path, any path: column 1 only depends on phi0
        int[][] rowsByColumn2 = {{0, 1}, {0}, {1, 2}, {3, 4}};
        var pairing2 = createPairing(columnTypes, columnNums, rowTypes, rowNums, rowsByColumn2);
        pairing2.compute(context -> {
            assertTrue(context.pair(2, 1));
            assertTrue(context.pair(3, 3));
        });
        // S1 pairs column 1 with phi0, then column 0 -> V0 (column 2) -> phi1
        assertPairs(pairing2, 1, 0, 2, 3);
        assertTrue(pairing2.isCompleted(0));
        assertTrue(pairing2.isCompleted(2));
        assertFalse(pairing2.isCompleted(1));
        assertArrayEquals(new int[] {0, 2}, pairing2.getCompletedColumns());
    }

    private static JacobianPairing<AcVariableType, AcEquationType> createPairing(List<AcEquationType> columnTypes, int[] columnNums,
                                                                               List<AcVariableType> rowTypes, int[] rowNums,
                                                                               int[][] rowsByColumn) {
        int n = columnTypes.size();
        int[] columnStart = new int[n + 1];
        int[] rowIndices = new int[Arrays.stream(rowsByColumn).mapToInt(rows -> rows.length).sum()];
        int count = 0;
        for (int column = 0; column < n; column++) {
            columnStart[column] = count;
            for (int row : rowsByColumn[column]) {
                rowIndices[count++] = row;
            }
        }
        columnStart[n] = count;
        return new JacobianPairing<>(columnTypes, columnNums, rowTypes, rowNums, columnStart, rowIndices);
    }

    /**
     * Rows numbered 0..n-1 as voltages of buses 0..n-1 (n = number of columns).
     */
    private static JacobianPairing<AcVariableType, AcEquationType> createChainPairing(List<AcEquationType> columnTypes, int[] columnNums,
                                                                                    int[][] rowsByColumn) {
        int n = columnTypes.size();
        int[] rowNums = new int[n];
        Arrays.setAll(rowNums, i -> i);
        return createPairing(columnTypes, columnNums, Collections.nCopies(n, BUS_V), rowNums, rowsByColumn);
    }

    /**
     * On random structures (random model pairs first), the pairing is a maximum matching of the structure, as computed
     * by a simple reference algorithm, and only uses structural entries.
     */
    @Test
    void testCompletionGivesMaximumMatching() {
        Random random = new Random(42);
        for (int sample = 0; sample < 300; sample++) {
            int n = 1 + random.nextInt(12);
            int[][] rowsByColumn = new int[n][];
            for (int column = 0; column < n; column++) {
                rowsByColumn[column] = random.ints(random.nextInt(4), 0, n).sorted().distinct().toArray();
            }
            int[] columnNums = new int[n];
            Arrays.setAll(columnNums, i -> i);
            // two variable types, so that both passes of the completion (variable type kept, then any) are exercised
            List<AcVariableType> rowTypes = random.ints(n, 0, 2).mapToObj(t -> t == 0 ? BUS_V : BUS_PHI).toList();
            var pairing = createPairing(Collections.nCopies(n, BUS_TARGET_Q), columnNums, rowTypes, columnNums, rowsByColumn);
            int modelPairs = random.nextInt(n + 1);
            pairing.compute(context -> {
                for (int i = 0; i < modelPairs; i++) {
                    context.pair(random.nextInt(n), random.nextInt(n));
                }
            });
            assertEquals(maximumMatchingSize(rowsByColumn, n), pairing.getPairCount(), "sample " + sample);
            for (int column = 0; column < n; column++) {
                int row = pairing.getPairedRow(column);
                if (row != -1) {
                    assertTrue(pairing.hasDerivative(column, row));
                    assertEquals(column, pairing.getPairedColumn(row));
                }
            }
        }
    }

    /**
     * Reference: maximum bipartite matching size by depth first augmenting paths (Kuhn), from scratch.
     */
    private static int maximumMatchingSize(int[][] rowsByColumn, int rowCount) {
        int[] rowToColumn = new int[rowCount];
        Arrays.fill(rowToColumn, -1);
        int size = 0;
        for (int column = 0; column < rowsByColumn.length; column++) {
            if (augment(column, rowsByColumn, rowToColumn, new boolean[rowCount])) {
                size++;
            }
        }
        return size;
    }

    private static boolean augment(int column, int[][] rowsByColumn, int[] rowToColumn, boolean[] visited) {
        for (int row : rowsByColumn[column]) {
            if (!visited[row]) {
                visited[row] = true;
                if (rowToColumn[row] == -1 || augment(rowToColumn[row], rowsByColumn, rowToColumn, visited)) {
                    rowToColumn[row] = column;
                    return true;
                }
            }
        }
        return false;
    }

    @Test
    void testForcedPairsBeforeOwnElementPairs() {
        // column 0: equation of bus 0 depending on V0 (own) and V1: S2 would take V0
        // column 1: single variable equation on V0, which must get it (S1 before S2, whatever the column order)
        var pairing = createPairing(List.of(BUS_TARGET_Q, BUS_TARGET_V),
                new int[] {0, 1},
                new int[][] {{0, 2}, {0}});
        pairing.compute(null);
        // S2 cannot give V0 to column 0, which then gets V1 from the completion
        assertPairs(pairing, 2, 0);
        assertTrue(pairing.isCompleted(0));
        assertFalse(pairing.isCompleted(1));
    }

    @Test
    void testModelPairingFirst() {
        // column 0: P of bus 0 (phi0, V0, phi1), column 1: Q of bus 0 (phi0, V0), column 2: single variable on V1,
        // column 3: P of bus 1 (phi0, phi1, V1)
        var pairing = createPairing(List.of(BUS_TARGET_P, BUS_TARGET_Q, BUS_TARGET_V, BUS_TARGET_P),
                new int[] {0, 0, 1, 1},
                new int[][] {{0, 1, 3}, {0, 1}, {2}, {1, 2, 3}});
        pairing.compute(JacobianPairingTest::proposeAndCheckRejections);
        // column 1 (Q0) has two own variables (V0 and phi0): unpaired by S2, it gets the free V0 from the completion;
        // column 2 lost V1 to the model pairing: as V1 is its only variable, the completion takes it back, and column 3
        // moves to phi1 (no type preserving path: no voltage left for column 3)
        assertPairs(pairing, 1, 0, 2, 3);
        assertArrayEquals(new int[] {1, 2, 3}, pairing.getCompletedColumns());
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
    void testValues() {
        // column 0: entries at rows 1 and 0 (unsorted), and a duplicated entry at row 1 that adds up (equation arrays)
        // column 1: one entry at row 4
        JacobianEntries entries = new JacobianEntries(2, 4);
        entries.add(1, 0, 0.5, true);
        entries.add(0, 0, -2, true);
        entries.add(1, 0, 0.25, true);
        entries.add(4, 1, 3, true);
        var pairing = new JacobianPairing<AcVariableType, AcEquationType>(List.of(BUS_TARGET_P, SHUNT_TARGET_B), new int[] {0, 0},
                ROW_TYPES, ROW_NUMS, new int[] {0, 2, 3}, new int[] {0, 1, 4}, entries);
        pairing.compute(context -> {
            assertEquals(0.75, context.getValue(0, 1), 0);
            assertEquals(-2, context.getValue(0, 0), 0);
            assertEquals(3, context.getValue(1, 4), 0);
            assertEquals(0, context.getValue(1, 0), 0); // no entry
            assertEquals(0, context.getValue(-1, 0), 0); // invalid column or row
            assertEquals(0, context.getValue(0, -1), 0);
            assertEquals(0, context.getValue(2, 0), 0);
            assertEquals(0, context.getValue(0, 5), 0);
        });
        // without entries, values are not available
        var pairingWithoutValues = createPairing(List.of(BUS_TARGET_V), new int[] {0}, new int[][] {{0}});
        assertThrows(IllegalStateException.class, () -> pairingWithoutValues.getValue(0, 0));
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
