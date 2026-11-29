/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.util.lu;

import com.powsybl.openloadflow.lu.BlockStructure;
import com.powsybl.openloadflow.lu.LuCounters;
import org.mockito.Mockito;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.ToLongFunction;

/**
 * Block LU matrix factory counting the symbolic analyses (LU decompositions of a matrix) and the matrices created, for
 * tests of the structure changes handled without a new analysis. The matrices are spies of real block LU matrices
 * (same class), so that the Jacobian matrix takes its block LU paths, and the decompositions are the real ones.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
public class CountingBlockLuMatrixFactory extends BlockLuMatrixFactory {

    private final AtomicInteger analyses = new AtomicInteger();

    private final AtomicInteger matrices = new AtomicInteger();

    private final List<StructuredLuDecomposition> decompositions = Collections.synchronizedList(new ArrayList<>());

    private BlockLuMatrix count(BlockLuMatrix matrix) {
        matrices.incrementAndGet();
        BlockLuMatrix spy = Mockito.mock(BlockLuMatrix.class, Mockito.withSettings()
                .spiedInstance(matrix)
                .defaultAnswer(Mockito.CALLS_REAL_METHODS)
                .stubOnly());
        Mockito.doAnswer(invocation -> {
            analyses.incrementAndGet();
            StructuredLuDecomposition lu = (StructuredLuDecomposition) invocation.callRealMethod();
            decompositions.add(lu);
            return lu;
        }).when(spy).decomposeLU();
        return spy;
    }

    @Override
    public BlockLuMatrix create(int rowCount, int columnCount, int estimatedValueCount) {
        return count(super.create(rowCount, columnCount, estimatedValueCount));
    }

    @Override
    public BlockLuMatrix create(int[] columnStart, int[] rowIndices, double[] values, BlockStructure blockStructure) {
        return count(super.create(columnStart, rowIndices, values, blockStructure));
    }

    /**
     * Number of symbolic analyses: LU decompositions of any matrix of this factory.
     */
    public int getAnalyses() {
        return analyses.get();
    }

    /**
     * Sum of a counter over all the decompositions created.
     */
    public long sumCounters(ToLongFunction<LuCounters> counter) {
        synchronized (decompositions) {
            return decompositions.stream().mapToLong(lu -> counter.applyAsLong(lu.getCounters())).sum();
        }
    }

    /**
     * Number of matrices created, decomposed or not.
     */
    public int getMatrices() {
        return matrices.get();
    }
}
