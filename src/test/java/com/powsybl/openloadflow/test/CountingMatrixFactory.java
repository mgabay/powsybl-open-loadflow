/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.test;

import com.powsybl.math.matrix.LUDecomposition;
import com.powsybl.math.matrix.Matrix;
import com.powsybl.math.matrix.MatrixFactory;
import org.mockito.Mockito;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Matrix factory counting the LU operations of the matrices it creates: full decompositions, updates with and without
 * pivot reuse, and releases of LU decompositions. Counters are thread safe, so that the factory can be shared by the
 * threads of a multi-threaded analysis. The matrices and LU decompositions created are kept, in creation order, for
 * inspection.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
public class CountingMatrixFactory implements MatrixFactory {

    private final MatrixFactory delegate;

    private final AtomicInteger decompositions = new AtomicInteger();

    private final AtomicInteger updatesWithPivotReuse = new AtomicInteger();

    private final AtomicInteger updatesWithoutPivotReuse = new AtomicInteger();

    private final AtomicInteger closes = new AtomicInteger();

    private final List<Matrix> matrices = Collections.synchronizedList(new ArrayList<>());

    private final List<LUDecomposition> luDecompositions = Collections.synchronizedList(new ArrayList<>());

    public CountingMatrixFactory(MatrixFactory delegate) {
        this.delegate = Objects.requireNonNull(delegate);
    }

    /**
     * Spy that does not record its invocations, which are never verified: recording them would retain every call made on
     * the matrices (an element addition per derivative and per Jacobian update) until the end of the test.
     */
    @SuppressWarnings("unchecked")
    private static <T> T spy(T object) {
        return Mockito.mock((Class<T>) object.getClass(), Mockito.withSettings()
                .spiedInstance(object)
                .defaultAnswer(Mockito.CALLS_REAL_METHODS)
                .stubOnly());
    }

    @Override
    public Matrix create(int rowCount, int columnCount, int estimatedValueCount) {
        Matrix matrix = spy(delegate.create(rowCount, columnCount, estimatedValueCount));
        Mockito.doAnswer(invocation -> {
            LUDecomposition lu = spy((LUDecomposition) invocation.callRealMethod());
            decompositions.incrementAndGet();
            luDecompositions.add(lu);
            Mockito.doAnswer(updateInvocation -> {
                if (updateInvocation.getArgument(0, Boolean.class)) {
                    updatesWithPivotReuse.incrementAndGet();
                } else {
                    updatesWithoutPivotReuse.incrementAndGet();
                }
                return updateInvocation.callRealMethod();
            }).when(lu).update(Mockito.anyBoolean());
            Mockito.doAnswer(closeInvocation -> {
                closes.incrementAndGet();
                return closeInvocation.callRealMethod();
            }).when(lu).close();
            return lu;
        }).when(matrix).decomposeLU();
        matrices.add(matrix);
        return matrix;
    }

    public List<Matrix> getMatrices() {
        return matrices;
    }

    public List<LUDecomposition> getLuDecompositions() {
        return luDecompositions;
    }

    public int getDecompositions() {
        return decompositions.get();
    }

    public int getUpdatesWithPivotReuse() {
        return updatesWithPivotReuse.get();
    }

    public int getUpdatesWithoutPivotReuse() {
        return updatesWithoutPivotReuse.get();
    }

    public int getCloses() {
        return closes.get();
    }

    public void assertCounts(int expectedDecompositions, int expectedUpdatesWithoutPivotReuse, int expectedUpdatesWithPivotReuse) {
        assertEquals(expectedDecompositions, getDecompositions(), "full decompositions");
        assertEquals(expectedUpdatesWithoutPivotReuse, getUpdatesWithoutPivotReuse(), "updates without pivot reuse");
        assertEquals(expectedUpdatesWithPivotReuse, getUpdatesWithPivotReuse(), "updates with pivot reuse");
    }
}
