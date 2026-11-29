/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.lu;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Random;

/**
 * Seeded random sparse systems with a block structure, for property and differential tests.
 * <p>
 * A system is built in a "paired layout" where each item (1 to 6 unknowns) occupies consecutive indices and the
 * paired entries are on the diagonal: dense diagonal item blocks, diagonally dominant up to row swaps inside aligned
 * pairs (zero diagonal entries included, so that pivoting inside 2x2 blocks is needed), and sparse random couplings
 * between items (about 3 neighbor items per item) whose total magnitude per row is about {@code coupling}. The systems
 * are block diagonally dominant up to the swaps: static block pivots never become tiny, which is what the solver
 * assumes of a good pairing (tiny static pivots are tested separately). The scaling and dominance parameters serve the
 * numeric factorization tests.
 * The caller's matrix is that layout under random row and column permutations, with random row and column scale
 * factors, duplicates (a value split into two entries), explicit zeros and unsorted rows.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
final class RandomSystems {

    /** A generated system. */
    record Case(CscMatrix matrix, BlockStructure blocks, String description) {
    }

    /**
     * Generation parameters.
     *
     * @param maxItems largest number of items
     * @param maxItemSize largest item size (1 to 6)
     * @param density probability of a coupling between two items (capped to about 3 neighbors per item)
     * @param coupling total magnitude of the couplings per row (dominant systems) or per entry (non-dominant ones)
     * @param logScale row and column scale factors are drawn in {@code [10^-logScale, 10^logScale]}
     * @param pairedFraction fraction of the columns paired by the caller (the others are completed structurally)
     * @param dominant whether the systems are block diagonally dominant (up to the swaps inside pairs)
     */
    record Params(int maxItems, int maxItemSize, double density, double coupling, double logScale, double pairedFraction, boolean dominant) {

        static final Params DEFAULT = new Params(40, 6, 0.08, 0.3, 8, 1.0, true);

        Params withItemSize(int maxSize) {
            return new Params(maxItems, maxSize, density, coupling, logScale, pairedFraction, dominant);
        }

        Params withScale(double log) {
            return new Params(maxItems, maxItemSize, density, coupling, log, pairedFraction, dominant);
        }

        Params withPairedFraction(double fraction) {
            return new Params(maxItems, maxItemSize, density, coupling, logScale, fraction, dominant);
        }

        Params withMaxItems(int items) {
            return new Params(items, maxItemSize, density, coupling, logScale, pairedFraction, dominant);
        }

        Params nonDominant() {
            return new Params(maxItems, maxItemSize, density, coupling, logScale, pairedFraction, false);
        }
    }

    private RandomSystems() {
    }

    static Case generate(Random random, Params params) {
        int items = 1 + random.nextInt(params.maxItems());
        List<Integer> sizes = new ArrayList<>();
        int n = 0;
        for (int k = 0; k < items; k++) {
            // mostly bus-like 2x2 items, some 1x1 and larger ones
            int size;
            double u = random.nextDouble();
            if (u < 0.6) {
                size = Math.min(2, params.maxItemSize());
            } else if (u < 0.85) {
                size = 1;
            } else {
                size = 1 + random.nextInt(params.maxItemSize());
            }
            sizes.add(size);
            n += size;
        }
        int[] itemOf = new int[n];
        int[] itemStart = new int[items + 1];
        for (int k = 0, i = 0; k < items; k++) {
            itemStart[k] = i;
            for (int t = 0; t < sizes.get(k); t++) {
                itemOf[i++] = k;
            }
            itemStart[k + 1] = i;
        }
        // paired layout values, dense[i][j], with a structure flag (explicit zeros are structural)
        double[][] value = new double[n][n];
        boolean[][] structural = new boolean[n][n];
        for (int k = 0; k < items; k++) {
            int a = itemStart[k];
            int m = sizes.get(k);
            fillDiagonalBlock(random, value, structural, a, m, params.dominant() ? 0.3 / m : 0.6);
        }
        // grid-like sparsity and conditioning: about 3 neighbor items per item at most, coupling entries scaled down
        // with the expected number of entries per row
        double density = Math.min(params.density(), 1.5 / items);
        double entriesPerRow = 2 * items * density * ((double) n / items) * 0.8;
        double coupling = params.dominant() ? params.coupling() / Math.max(1, entriesPerRow) : params.coupling();
        for (int k = 0; k < items; k++) {
            for (int l = 0; l < items; l++) {
                if (k != l && random.nextDouble() < density) {
                    boolean symmetric = random.nextDouble() < 0.9;
                    for (int i = itemStart[k]; i < itemStart[k + 1]; i++) {
                        for (int j = itemStart[l]; j < itemStart[l + 1]; j++) {
                            if (random.nextDouble() < 0.8) {
                                setCoupling(random, value, structural, i, j, coupling);
                                if (symmetric) {
                                    setCoupling(random, value, structural, j, i, coupling);
                                }
                            }
                        }
                    }
                }
            }
        }
        // unpaired columns get their intended row on the caller diagonal, so that the structural completion of the
        // pairing (diagonal first) finds the intended pairs
        boolean[] paired = new boolean[n];
        for (int j = 0; j < n; j++) {
            paired[j] = random.nextDouble() < params.pairedFraction();
        }
        int[] colPerm = permutation(random, n);
        // within an item, caller columns increase with the layout order, so that the 2x2 kernel splits an item into
        // the same aligned pairs as the layout
        for (int k = 0; k < items; k++) {
            Arrays.sort(colPerm, itemStart[k], itemStart[k + 1]);
        }
        int[] rowPerm = new int[n];
        boolean[] rowUsed = new boolean[n];
        for (int j = 0; j < n; j++) {
            if (!paired[j]) {
                rowPerm[j] = colPerm[j];
                rowUsed[colPerm[j]] = true;
            }
        }
        List<Integer> freeRows = new ArrayList<>();
        for (int r = 0; r < n; r++) {
            if (!rowUsed[r]) {
                freeRows.add(r);
            }
        }
        Collections.shuffle(freeRows, random);
        for (int j = 0, f = 0; j < n; j++) {
            if (paired[j]) {
                rowPerm[j] = freeRows.get(f++);
            }
        }
        double[] rowScale = new double[n];
        double[] colScale = new double[n];
        for (int i = 0; i < n; i++) {
            rowScale[i] = Math.pow(10, params.logScale() * (2 * random.nextDouble() - 1));
            colScale[i] = Math.pow(10, params.logScale() * (2 * random.nextDouble() - 1));
        }
        // caller matrix: A(rowPerm[i], colPerm[j]) = rowScale * M(i, j) * colScale, column by column of A
        int[] layoutColOfCaller = new int[n];
        for (int j = 0; j < n; j++) {
            layoutColOfCaller[colPerm[j]] = j;
        }
        CscMatrix.Builder builder = CscMatrix.builder(n);
        for (int c = 0; c < n; c++) {
            int j = layoutColOfCaller[c];
            List<Integer> rows = new ArrayList<>();
            for (int i = 0; i < n; i++) {
                if (structural[i][j]) {
                    rows.add(i);
                }
            }
            Collections.shuffle(rows, random);
            for (int i : rows) {
                int r = rowPerm[i];
                double v = rowScale[r] * value[i][j] * colScale[c];
                if (v != 0 && random.nextDouble() < 0.05) {
                    // duplicate: split the value into two entries
                    double part = v * random.nextDouble();
                    builder.add(r, c, part);
                    builder.add(r, c, v - part);
                } else {
                    builder.add(r, c, v);
                }
            }
        }
        int[] pairedRow = new int[n];
        int[] blockId = new int[n];
        int[] itemIds = permutation(random, n);
        for (int j = 0; j < n; j++) {
            pairedRow[colPerm[j]] = paired[j] ? rowPerm[j] : -1;
            blockId[colPerm[j]] = itemIds[itemOf[j]];
        }
        String description = "n=" + n + " items=" + items + " sizes=" + sizes;
        return new Case(builder.build(), BlockStructure.of(pairedRow, blockId), description);
    }

    private static void fillDiagonalBlock(Random random, double[][] value, boolean[][] structural, int a, int m, double noise) {
        // dense block: a diagonal with magnitudes in [1, 2] plus noise (for dominant systems, of row sum <= 0.3, so that
        // static pivoting across the 2x2 sub-blocks of a split item meets no tiny pivot), with rows swapped inside an
        // aligned pair from time to time (needs in-block pivoting)
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < m; j++) {
                structural[a + i][a + j] = true;
                value[a + i][a + j] = noise * (2 * random.nextDouble() - 1);
            }
            value[a + i][a + i] += (random.nextBoolean() ? 1 : -1) * (1 + random.nextDouble());
        }
        if (m >= 2 && random.nextDouble() < 0.15) {
            // swap two rows of the block, inside an aligned pair (as the P and Q rows of a bus): the diagonal becomes
            // small or zero, the pair and the block stay well conditioned
            int i = 2 * random.nextInt(m / 2);
            int k = i + 1;
            double[] tmp = Arrays.copyOfRange(value[a + i], a, a + m);
            System.arraycopy(value[a + k], a, value[a + i], a, m);
            System.arraycopy(tmp, 0, value[a + k], a, m);
            if (random.nextBoolean()) {
                value[a + i][a + i] = 0;
            }
        }
    }

    private static void setCoupling(Random random, double[][] value, boolean[][] structural, int i, int j, double coupling) {
        structural[i][j] = true;
        value[i][j] = random.nextDouble() < 0.05 ? 0 : coupling * (2 * random.nextDouble() - 1);
    }

    static int[] permutation(Random random, int n) {
        int[] p = new int[n];
        Arrays.setAll(p, i -> i);
        for (int i = n - 1; i > 0; i--) {
            int k = random.nextInt(i + 1);
            int t = p[i];
            p[i] = p[k];
            p[k] = t;
        }
        return p;
    }
}
