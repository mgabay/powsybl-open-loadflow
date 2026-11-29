/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.lu;

import org.junit.jupiter.api.Test;

import java.util.Arrays;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class PairingTest {

    /** Pattern from dense boolean rows: {@code nz[i][j]} = entry (i, j). */
    static CscPattern pattern(boolean[][] nz) {
        int n = nz.length;
        CscMatrix.Builder b = CscMatrix.builder(n);
        for (int j = 0; j < n; j++) {
            for (int i = 0; i < n; i++) {
                if (nz[i][j]) {
                    b.add(i, j, 1);
                }
            }
        }
        return b.build().pattern();
    }

    static CscPattern pattern(int n, int... rowColumnPairs) {
        boolean[][] nz = new boolean[n][n];
        for (int k = 0; k < rowColumnPairs.length; k += 2) {
            nz[rowColumnPairs[k]][rowColumnPairs[k + 1]] = true;
        }
        return pattern(nz);
    }

    private static int[] unpaired(int n) {
        int[] p = new int[n];
        Arrays.fill(p, -1);
        return p;
    }

    private static int[] identity(int n) {
        int[] p = new int[n];
        Arrays.setAll(p, j -> j);
        return p;
    }

    @Test
    void diagonalWhenComplete() {
        CscPattern p = pattern(3, 0, 0, 1, 1, 2, 2, 0, 1, 1, 0, 2, 0);
        assertArrayEquals(new int[] {0, 1, 2}, Pairing.complete(p, BlockStructure.none(3)));
    }

    @Test
    void callerPairsKeptEvenIfNotStructural() {
        // caller pairs column 0 with row 1, where there is no entry
        int[] pairing = {1, -1, -1};
        // column 1 has only row 1 (taken by the caller): structurally singular given the caller's pair
        StructurallySingularException e = assertThrows(StructurallySingularException.class,
            () -> Pairing.complete(pattern(3, 0, 0, 1, 1, 2, 2), BlockStructure.of(pairing, identity(3))));
        assertEquals(1, e.getDeficiency());
        assertTrue(e.getMessage().contains("column 1"));
        // with entries allowing it: column 1 takes row 0, column 2 row 2
        assertArrayEquals(new int[] {1, 0, 2}, Pairing.complete(pattern(3, 0, 1, 1, 1, 2, 2), BlockStructure.of(pairing, identity(3))));
    }

    @Test
    void augmentingPathMovesDiagonalPairs() {
        // column 0 only has row 1, whose diagonal pair (1, 1) must move to row 2
        CscPattern p = pattern(3, 1, 0, 1, 1, 2, 1, 0, 2, 2, 2);
        int[] rows = Pairing.complete(p, BlockStructure.none(3));
        assertArrayEquals(new int[] {1, 2, 0}, rows);
    }

    @Test
    void longAugmentingPath() {
        // column 0 only has row 1; column j has rows j and j + 1; the last column has rows n - 1 and 0: the diagonal
        // step pairs columns 1..n-1, then column 0 needs an augmenting path through every column
        int n = 2000;
        CscMatrix.Builder b = CscMatrix.builder(n);
        b.add(1, 0, 1);
        for (int j = 1; j < n - 1; j++) {
            b.add(j, j, 1);
            b.add(j + 1, j, 1);
        }
        b.add(n - 1, n - 1, 1);
        b.add(0, n - 1, 1);
        int[] rows = Pairing.complete(b.build().pattern(), BlockStructure.none(n));
        for (int j = 0; j < n - 1; j++) {
            assertEquals(j + 1, rows[j]);
        }
        assertEquals(0, rows[n - 1]);
    }

    @Test
    void structurallySingularPatterns() {
        // empty column
        assertDeficiency(1, pattern(2, 0, 0, 1, 0));
        // empty row
        assertDeficiency(1, pattern(2, 0, 0, 0, 1));
        // three columns covered by two rows (Hall's condition violated), the fourth column has two rows
        assertDeficiency(1, pattern(4, 0, 0, 1, 0, 0, 1, 1, 1, 0, 2, 1, 2, 2, 3, 3, 3));
        // all entries in one row
        assertDeficiency(3, pattern(4, 0, 0, 0, 1, 0, 2, 0, 3));
        // n = 1 without entry
        assertDeficiency(1, pattern(1));
    }

    private static void assertDeficiency(int expected, CscPattern p) {
        BlockStructure none = BlockStructure.none(p.size());
        StructurallySingularException e = assertThrows(StructurallySingularException.class, () -> Pairing.complete(p, none));
        assertEquals(expected, e.getDeficiency());
    }

    @Test
    void emptyMatrixAndOrderMismatch() {
        assertEquals(0, Pairing.complete(pattern(0), BlockStructure.none(0)).length);
        CscPattern p = pattern(1, 0, 0);
        BlockStructure two = BlockStructure.none(2);
        assertThrows(IllegalArgumentException.class, () -> Pairing.complete(p, two));
    }

    /** Maximum matching size by Kuhn's algorithm (reference), among the rows and columns not paired by the caller. */
    private static int referenceMatching(boolean[][] nz, int[] callerPairs) {
        int n = nz.length;
        int[] colOfRow = new int[n];
        Arrays.fill(colOfRow, -1);
        boolean[] rowFixed = new boolean[n];
        for (int r : callerPairs) {
            if (r >= 0) {
                rowFixed[r] = true;
            }
        }
        int size = 0;
        for (int j = 0; j < n; j++) {
            if (callerPairs[j] < 0 && kuhn(nz, j, colOfRow, rowFixed, new boolean[n])) {
                size++;
            }
        }
        return size;
    }

    private static boolean kuhn(boolean[][] nz, int j, int[] colOfRow, boolean[] rowFixed, boolean[] seen) {
        for (int r = 0; r < nz.length; r++) {
            if (nz[r][j] && !rowFixed[r] && !seen[r]) {
                seen[r] = true;
                if (colOfRow[r] < 0 || kuhn(nz, colOfRow[r], colOfRow, rowFixed, seen)) {
                    colOfRow[r] = j;
                    return true;
                }
            }
        }
        return false;
    }

    @Test
    void randomPatternsAgainstReference() {
        long seed = 20261129L;
        Random random = new Random(seed);
        int singular = 0;
        for (int trial = 0; trial < 2000; trial++) {
            int n = 1 + random.nextInt(14);
            double density = 0.05 + 0.4 * random.nextDouble();
            boolean[][] nz = new boolean[n][n];
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < n; j++) {
                    nz[i][j] = random.nextDouble() < density;
                }
            }
            // caller pairs on a random subset of a random permutation (structural or not)
            int[] perm = identity(n);
            for (int i = n - 1; i > 0; i--) {
                int k = random.nextInt(i + 1);
                int t = perm[i];
                perm[i] = perm[k];
                perm[k] = t;
            }
            int[] caller = unpaired(n);
            for (int j = 0; j < n; j++) {
                if (random.nextInt(4) == 0) {
                    caller[j] = perm[j];
                }
            }
            CscPattern p = pattern(nz);
            BlockStructure blocks = BlockStructure.of(caller, identity(n));
            int expectedFree = (int) Arrays.stream(caller).filter(r -> r < 0).count();
            int matching = referenceMatching(nz, caller);
            String context = "seed " + seed + " trial " + trial;
            if (matching < expectedFree) {
                singular++;
                StructurallySingularException e = assertThrows(StructurallySingularException.class, () -> Pairing.complete(p, blocks), context);
                assertEquals(expectedFree - matching, e.getDeficiency(), context);
            } else {
                int[] rows = Pairing.complete(p, blocks);
                assertArrayEquals(rows, Pairing.complete(p, blocks), context); // deterministic
                boolean[] used = new boolean[n];
                for (int j = 0; j < n; j++) {
                    assertFalse(used[rows[j]], context);
                    used[rows[j]] = true;
                    if (caller[j] >= 0) {
                        assertEquals(caller[j], rows[j], context);
                    } else {
                        assertTrue(nz[rows[j]][j], context);
                    }
                }
            }
        }
        // both outcomes must be exercised
        assertTrue(singular > 100 && singular < 1900, "singular cases: " + singular);
    }
}
