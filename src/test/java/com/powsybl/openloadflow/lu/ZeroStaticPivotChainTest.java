/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.lu;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Chains of exactly zero static pivots (requirements R16, R46, R47): a cyclic permutation matrix (entries 1 at
 * {@code ((j + 1) % n, j)}, condition number 1) given with explicit zeros on its diagonal and a diagonal pairing has
 * {@code n - 1} zero static pivots, each perturbed pivot multiplying the next fill by {@code 1 / perturbationThreshold}
 * (6.7e7). The static verdict is then singular (orders 5 to 9: correction computed from factors with a growth of 1e31
 * and more) or the elimination overflows (orders 41 and above): the threshold-pivoting fallback decides (decision
 * D57), as it does for orders 10 to 40 (more perturbed pivots than the correction handles). Found by the adversarial
 * review of phase 1.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class ZeroStaticPivotChainTest {

    @ParameterizedTest
    @ValueSource(ints = {2, 3, 4, 5, 8, 9, 10, 20, 40, 41, 60})
    void cyclicPermutationMatrixWithZeroDiagonalPairingIsSolved(int n) {
        CscMatrix.Builder builder = CscMatrix.builder(n);
        for (int j = 0; j < n; j++) {
            builder.add(j, j, 0);
            builder.add((j + 1) % n, j, 1);
        }
        CscMatrix m = builder.build();
        int[] identity = new int[n];
        for (int i = 0; i < n; i++) {
            identity[i] = i;
        }
        LuAnalysis analysis = LuAnalysis.analyze(m.pattern(), BlockStructure.of(identity, identity), LuOptions.DEFAULT);
        try (LuFactorization f = analysis.newFactorization()) {
            assertDoesNotThrow(() -> f.factorize(analysis.entryMap(), m.values()), "regular matrix (a permutation) of order " + n);
            // x_j = b_((j + 1) % n)
            double[] x = new double[n];
            for (int i = 0; i < n; i++) {
                x[i] = i + 1;
            }
            f.solve(x);
            for (int j = 0; j < n; j++) {
                assertEquals((j + 1) % n + 1, x[j], 1e-12, "order " + n + " unknown " + j);
            }
        }
    }
}
