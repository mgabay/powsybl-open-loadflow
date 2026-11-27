/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.equations;

import com.powsybl.math.matrix.MatrixFactory;
import gnu.trove.list.array.TIntArrayList;

import java.util.Iterator;

/**
 * Jacobian matrix used as a test oracle for a Jacobian matrix under test listening to the same equation system: it
 * builds a new matrix, fully decomposed, at each structure change (no reuse of any previous matrix or LU decomposition),
 * and keeps its own matrix element indexes. Equations cache one matrix element index per derivative, which the Jacobian
 * matrix under test relies on: a second Jacobian matrix building its own matrix through the equations would replace
 * them, which is harmless only when both matrices have the same element indexes (same structure, without structure
 * preservation). Values are updated as by {@link JacobianMatrix}, so that LU decompositions are computed the same way
 * (full decomposition, then updates with and without pivot reuse).
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class OracleJacobianMatrix<V extends Enum<V> & Quantity, E extends Enum<E> & Quantity> extends JacobianMatrix<V, E> {

    private final TIntArrayList elementIndexes = new TIntArrayList();

    OracleJacobianMatrix(EquationSystem<V, E> equationSystem, MatrixFactory matrixFactory) {
        super(equationSystem, matrixFactory);
    }

    private interface Handler {

        void onDer(int row, int column, double value);
    }

    /**
     * Derivatives in the column order (as required to build sparse matrices), the element indexes cached by the
     * equations being left unchanged.
     */
    private void der(Handler handler) {
        Iterator<SingleEquation<V, E>> itEquation = equationSystem.getIndex().getSortedSingleEquationsToSolve().iterator();
        Iterator<EquationArray<V, E>> itEquationArray = equationSystem.getIndex().getSortedEquationArraysToSolve().iterator();
        SingleEquation<V, E> eq = itEquation.hasNext() ? itEquation.next() : null;
        EquationArray<V, E> eqArray = itEquationArray.hasNext() ? itEquationArray.next() : null;
        int index = 0;
        while (eq != null || eqArray != null) {
            while (eq != null && index == eq.getColumn()) {
                int column = index;
                eq.der((variable, value, matrixElementIndex) -> {
                    handler.onDer(variable.getRow(), column, value);
                    return matrixElementIndex;
                });
                index++;
                eq = itEquation.hasNext() ? itEquation.next() : null;
            }
            while (eqArray != null && index == eqArray.getFirstColumn()) {
                eqArray.der((column, row, value, matrixElementIndex) -> {
                    handler.onDer(row, column, value);
                    return matrixElementIndex;
                });
                index += eqArray.getLength();
                eqArray = itEquationArray.hasNext() ? itEquationArray.next() : null;
            }
        }
    }

    @Override
    protected void initDer() {
        int rowCount = equationSystem.getIndex().getRowCount();
        int columnCount = equationSystem.getIndex().getColumnCount();
        matrix = matrixFactory.create(rowCount, columnCount, rowCount * 3);
        elementIndexes.clear();
        der((row, column, value) -> elementIndexes.add(matrix.addAndGetIndex(row, column, value)));
    }

    @Override
    protected void updateDer() {
        // the derivatives come in the same order as when the matrix was built, the structure being unchanged
        matrix.reset();
        int[] k = {0};
        der((row, column, value) -> matrix.addAtIndex(elementIndexes.getQuick(k[0]++), value));
    }
}
