/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.lu;

import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;
import java.util.TreeSet;

import static org.junit.jupiter.api.Assertions.*;

/**
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class LuAnalysisTest {

    private static final long SEED = 20261129L;

    @Test
    void invariantsOnRandomCases() {
        Random random = new Random(SEED);
        for (int trial = 0; trial < 1000; trial++) {
            RandomSystems.Params params = RandomSystems.Params.DEFAULT
                    .withMaxItems(1 + random.nextInt(40))
                    .withPairedFraction(random.nextBoolean() ? 1.0 : 0.5);
            RandomSystems.Case c = RandomSystems.generate(random, params);
            LuOptions.KernelSelection kernel = LuOptions.KernelSelection.values()[trial % 3];
            LuAnalysis a = LuAnalysis.analyze(c.matrix().pattern(), c.blocks(), LuOptions.builder().kernel(kernel).build());
            checkInvariants(a, c, "seed " + SEED + " trial " + trial + " " + kernel + " " + c.description());
        }
    }

    @Test
    void invariantsWithOneKernelBlockPerItem() {
        // items of size <= 2 on the 2x2 kernel (or 1 on the scalar one): the symbolic pattern comes from the ordering
        Random random = new Random(SEED + 1);
        for (int trial = 0; trial < 300; trial++) {
            boolean scalar = trial % 2 == 0;
            RandomSystems.Params params = RandomSystems.Params.DEFAULT
                    .withMaxItems(1 + random.nextInt(40))
                    .withItemSize(scalar ? 1 : 2);
            RandomSystems.Case c = RandomSystems.generate(random, params);
            LuOptions.KernelSelection kernel = scalar ? LuOptions.KernelSelection.SCALAR : LuOptions.KernelSelection.BLOCK_2X2;
            LuAnalysis a = LuAnalysis.analyze(c.matrix().pattern(), c.blocks(), LuOptions.builder().kernel(kernel).build());
            assertEquals(c.blocks().itemCount(), a.blockCount());
            checkInvariants(a, c, "seed " + (SEED + 1) + " trial " + trial + " " + kernel + " " + c.description());
        }
    }

    static void checkInvariants(LuAnalysis a, RandomSystems.Case c, String context) {
        CscPattern pattern = c.matrix().pattern();
        int n = pattern.size();
        int s = a.kernelBlockSize();
        int nb = a.blockCount();
        // slots: a bijection between caller columns and non-padding slots, rows follow the completed pairing
        assertEquals(s * nb, a.columnOfSlot.length, context);
        assertEquals(s * nb - n, a.paddingCount(), context);
        for (int col = 0; col < n; col++) {
            int slot = a.slotOfColumn[col];
            assertEquals(col, a.columnOfSlot[slot], context);
            int row = a.rowOfSlot[slot];
            assertEquals(slot, a.slotOfRow[row], context);
            if (c.blocks().pairedRow(col) >= 0) {
                assertEquals(c.blocks().pairedRow(col), row, context);
            }
        }
        // the columns of an item are in consecutive slots, starting a block
        int[] firstSlot = new int[c.blocks().itemCount()];
        int[] lastSlot = new int[c.blocks().itemCount()];
        Arrays.fill(firstSlot, Integer.MAX_VALUE);
        for (int col = 0; col < n; col++) {
            int item = c.blocks().item(col);
            firstSlot[item] = Math.min(firstSlot[item], a.slotOfColumn[col]);
            lastSlot[item] = Math.max(lastSlot[item], a.slotOfColumn[col]);
        }
        for (int col = 0; col < n; col++) {
            int item = c.blocks().item(col);
            assertEquals(0, firstSlot[item] % s, context);
        }
        int[] itemSize = new int[c.blocks().itemCount()];
        for (int col = 0; col < n; col++) {
            itemSize[c.blocks().item(col)]++;
        }
        for (int item = 0; item < itemSize.length; item++) {
            assertEquals(itemSize[item] - 1, lastSlot[item] - firstSlot[item], context);
        }
        // brute-force kernel-block pattern: entries, symmetrized, plus couplings inside split items
        List<TreeSet<Integer>> adj = new ArrayList<>();
        for (int b = 0; b < nb; b++) {
            adj.add(new TreeSet<>());
        }
        for (int col = 0; col < n; col++) {
            int bj = a.slotOfColumn[col] / s;
            for (int e = pattern.columnStart(col); e < pattern.columnStart(col + 1); e++) {
                int bi = a.slotOfRow[pattern.rowIndex(e)] / s;
                if (bi != bj) {
                    adj.get(bi).add(bj);
                    adj.get(bj).add(bi);
                }
            }
        }
        for (int item = 0; item < itemSize.length; item++) {
            for (int b1 = firstSlot[item] / s; b1 <= lastSlot[item] / s; b1++) {
                for (int b2 = firstSlot[item] / s; b2 <= lastSlot[item] / s; b2++) {
                    if (b1 != b2) {
                        adj.get(b1).add(b2);
                    }
                }
            }
        }
        // brute-force elimination in block order gives the L pattern and the elimination tree
        Symbolic sym = a.symbolic;
        for (int j = 0; j < nb; j++) {
            TreeSet<Integer> below = new TreeSet<>(adj.get(j).tailSet(j + 1));
            int[] actual = Arrays.copyOfRange(sym.lBlockRow, sym.lColStart[j], sym.lColStart[j + 1]);
            assertArrayEquals(below.stream().mapToInt(Integer::intValue).toArray(), actual, context + " column " + j);
            assertEquals(below.isEmpty() ? -1 : below.first(), sym.parent[j], context);
            for (int u : below) {
                adj.get(u).remove(j);
                for (int w : below) {
                    if (w != u) {
                        adj.get(u).add(w);
                    }
                }
            }
        }
        // transposed index: U(k, j) blocks of column j, increasing k, pointing back to L(j, k)
        int count = 0;
        for (int j = 0; j < nb; j++) {
            int previous = -1;
            for (int q = sym.uColStart[j]; q < sym.uColStart[j + 1]; q++) {
                int k = sym.uColBlock[q];
                assertTrue(k > previous && k < j, context);
                previous = k;
                int pos = sym.uColPos[q];
                assertTrue(pos >= sym.lColStart[k] && pos < sym.lColStart[k + 1], context);
                assertEquals(j, sym.lBlockRow[pos], context);
                count++;
            }
        }
        assertEquals(sym.factorBlockCount(), count, context);
        assertEquals(a.factorBlockCount(), count, context);
        checkEntryMap(a, pattern, context);
    }

    static void checkEntryMap(LuAnalysis a, CscPattern callerPattern, String context) {
        EntryMap map = a.entryMap();
        assertSame(callerPattern, map.pattern());
        // the map is over the summed pattern: each caller entry summed into an entry of the same position
        CscPattern pattern = map.summedPattern;
        for (int j = 0; j < callerPattern.size(); j++) {
            for (int e = callerPattern.columnStart(j); e < callerPattern.columnStart(j + 1); e++) {
                int t = map.summedEntry == null ? e : map.summedEntry[e];
                assertTrue(t >= pattern.columnStart(j) && t < pattern.columnStart(j + 1), context + " entry " + e);
                assertEquals(callerPattern.rowIndex(e), pattern.rowIndex(t), context + " entry " + e);
            }
        }
        int s = a.kernelBlockSize();
        int ss = s * s;
        int nnz = pattern.nonZeroCount();
        int[] seen = new int[nnz];
        for (int b = 0; b < a.blockCount(); b++) {
            for (int q = map.colEntryStart[b]; q < map.colEntryStart[b + 1]; q++) {
                int e = map.entry[q];
                seen[e]++;
                int col = -1;
                for (int j = 0; j < pattern.size(); j++) {
                    if (e >= pattern.columnStart(j) && e < pattern.columnStart(j + 1)) {
                        col = j;
                    }
                }
                int row = pattern.rowIndex(e);
                int dest = map.dest[q];
                int blockRow = dest / ss;
                int columnInBlock = dest % ss / s;
                int rowInBlock = dest % s;
                assertEquals(a.slotOfColumn[col], s * b + columnInBlock, context);
                assertEquals(a.slotOfRow[row], s * blockRow + rowInBlock, context);
                // the destination block exists in the factor pattern: diagonal, L(blockRow, b) or U(blockRow, b)
                assertTrue(blockRow == b
                        || blockRow > b && contains(a.symbolic.lBlockRow, a.symbolic.lColStart[b], a.symbolic.lColStart[b + 1], blockRow)
                        || blockRow < b && contains(a.symbolic.uColBlock, a.symbolic.uColStart[b], a.symbolic.uColStart[b + 1], blockRow),
                        context + " entry " + e);
            }
            for (int q = map.padStart[b]; q < map.padStart[b + 1]; q++) {
                int dest = map.padDest[q];
                assertEquals(b, dest / ss, context); // the diagonal block of the padded unknown
                int t = dest % s;
                assertEquals(t, dest % ss / s, context);
                assertEquals(-1, a.columnOfSlot[s * b + t], context);
            }
        }
        for (int e = 0; e < nnz; e++) {
            assertEquals(1, seen[e], context + " entry " + e);
        }
        assertEquals(a.paddingCount(), map.padDest.length, context);
    }

    private static boolean contains(int[] array, int from, int to, int value) {
        for (int k = from; k < to; k++) {
            if (array[k] == value) {
                return true;
            }
        }
        return false;
    }

    @Test
    void denseItemAndOrderingWorkCap() {
        // star: item 0 coupled with 40 others; with denseNodeFactor 1 the threshold is max(16, sqrt(41)) = 16 < 40
        int n = 41;
        CscMatrix.Builder star = CscMatrix.builder(n);
        for (int j = 0; j < n; j++) {
            star.add(j, j, 4);
            if (j > 0) {
                star.add(0, j, 1);
            } else {
                for (int i = 1; i < n; i++) {
                    star.add(i, 0, 1);
                }
            }
        }
        RandomSystems.Case hub = new RandomSystems.Case(star.build(), BlockStructure.none(n), "star");
        LuAnalysis a = LuAnalysis.analyze(hub.matrix().pattern(), hub.blocks(), LuOptions.builder().denseNodeFactor(1).build());
        assertEquals(1, a.denseBlockCount());
        assertFalse(a.orderingGaveUp());
        checkInvariants(a, hub, "star");
        // 6x6 grid of 1x1 items: the ordering work exceeds 0.01 times the graph size
        int side = 6;
        CscMatrix.Builder grid = CscMatrix.builder(side * side);
        for (int v = 0; v < side * side; v++) {
            int i = v / side;
            int j = v % side;
            for (int u : new int[] {v - side, v - 1, v, v + 1, v + side}) {
                boolean neighbor = u >= 0 && u < side * side && (u / side == i || u % side == j);
                if (neighbor) {
                    grid.add(u, v, u == v ? 4 : -1);
                }
            }
        }
        RandomSystems.Case gridCase = new RandomSystems.Case(grid.build(), BlockStructure.none(side * side), "grid");
        LuAnalysis g = LuAnalysis.analyze(gridCase.matrix().pattern(), gridCase.blocks(), LuOptions.builder().orderingWorkCapFactor(0.01).build());
        assertTrue(g.orderingGaveUp());
        assertEquals(0, g.denseBlockCount());
        checkInvariants(g, gridCase, "grid");
    }

    @Test
    void kernelSelection() {
        // three items of size 1 and one of size 2: padding 3 of 5 unknowns
        CscPattern p = PairingTest.pattern(5, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 3, 4, 4, 3, 0, 4, 4, 0);
        BlockStructure blocks = BlockStructure.of(new int[] {0, 1, 2, 3, 4}, new int[] {0, 1, 2, 3, 3});
        assertEquals(1, LuAnalysis.analyze(p, blocks, LuOptions.DEFAULT).kernelBlockSize());
        assertEquals(2, LuAnalysis.analyze(p, blocks, LuOptions.builder().maxPaddingFraction(0.6).build()).kernelBlockSize());
        LuAnalysis forced = LuAnalysis.analyze(p, blocks, LuOptions.builder().kernel(LuOptions.KernelSelection.BLOCK_2X2).build());
        assertEquals(2, forced.kernelBlockSize());
        assertEquals(4, forced.blockCount());
        assertEquals(3, forced.paddingCount());
        LuAnalysis scalar = LuAnalysis.analyze(p, BlockStructure.of(new int[] {0, 1, 2, 3, 4}, new int[] {0, 0, 1, 1, 2}),
                LuOptions.builder().kernel(LuOptions.KernelSelection.SCALAR).build());
        assertEquals(1, scalar.kernelBlockSize());
        assertEquals(5, scalar.blockCount());
        assertEquals(0, scalar.paddingCount());
    }

    @Test
    void statisticsOfATridiagonalBlockMatrix() {
        // path of 4 buses (2x2 blocks): no fill, 3 L blocks, updates 1 + 1 + 1; the level tie-break eliminates both
        // ends first, so the tree has height 3 (a natural order would give a chain of height 4)
        List<Integer> entries = new ArrayList<>();
        for (int bus = 0; bus < 4; bus++) {
            for (int bus2 = Math.max(0, bus - 1); bus2 <= Math.min(3, bus + 1); bus2++) {
                for (int i = 0; i < 2; i++) {
                    for (int j = 0; j < 2; j++) {
                        entries.add(2 * bus + i);
                        entries.add(2 * bus2 + j);
                    }
                }
            }
        }
        int[] rc = entries.stream().mapToInt(Integer::intValue).toArray();
        CscPattern p = PairingTest.pattern(8, rc);
        LuAnalysis a = LuAnalysis.analyze(p, BlockStructure.of(new int[] {0, 1, 2, 3, 4, 5, 6, 7}, new int[] {0, 0, 1, 1, 2, 2, 3, 3}), LuOptions.DEFAULT);
        assertEquals(2, a.kernelBlockSize());
        assertEquals(4, a.blockCount());
        assertEquals(3, a.factorBlockCount());
        assertEquals(3, a.blockUpdateCount());
        assertEquals(3, a.eliminationTreeHeight());
        assertEquals(0, a.denseBlockCount());
        assertFalse(a.orderingGaveUp());
        assertEquals(8, a.size());
        assertSame(LuOptions.DEFAULT, a.options());
    }

    @Test
    void emptyMatrixAndErrors() {
        LuAnalysis a = LuAnalysis.analyze(PairingTest.pattern(0), BlockStructure.none(0), LuOptions.DEFAULT);
        assertEquals(0, a.blockCount());
        assertEquals(0, a.eliminationTreeHeight());
        CscPattern singular = PairingTest.pattern(2, 0, 0, 0, 1);
        assertThrows(StructurallySingularException.class, () -> LuAnalysis.analyze(singular, BlockStructure.none(2), LuOptions.DEFAULT));
        CscPattern p = PairingTest.pattern(1, 0, 0);
        BlockStructure none = BlockStructure.none(1);
        assertThrows(NullPointerException.class, () -> LuAnalysis.analyze(null, none, LuOptions.DEFAULT));
        assertThrows(NullPointerException.class, () -> LuAnalysis.analyze(p, null, LuOptions.DEFAULT));
        assertThrows(NullPointerException.class, () -> LuAnalysis.analyze(p, none, null));
        assertThrows(IllegalArgumentException.class, () -> LuAnalysis.analyze(p, BlockStructure.none(2), LuOptions.DEFAULT));
    }

    @Test
    void deterministic() {
        Random random = new Random(5);
        for (int trial = 0; trial < 50; trial++) {
            RandomSystems.Case c = RandomSystems.generate(random, RandomSystems.Params.DEFAULT);
            LuAnalysis a1 = LuAnalysis.analyze(c.matrix().pattern(), c.blocks(), LuOptions.DEFAULT);
            LuAnalysis a2 = LuAnalysis.analyze(c.matrix().pattern(), c.blocks(), LuOptions.DEFAULT);
            assertArrayEquals(a1.columnOfSlot, a2.columnOfSlot);
            assertArrayEquals(a1.symbolic.lBlockRow, a2.symbolic.lBlockRow);
            assertArrayEquals(a1.entryMap().dest, a2.entryMap().dest);
        }
    }
}
