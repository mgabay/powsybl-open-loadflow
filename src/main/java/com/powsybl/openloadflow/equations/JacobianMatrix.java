/**
 * Copyright (c) 2019, RTE (http://www.rte-france.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.equations;

import com.google.common.base.Stopwatch;
import com.powsybl.commons.PowsyblException;
import com.powsybl.math.matrix.DenseMatrix;
import com.powsybl.math.matrix.LUDecomposition;
import com.powsybl.math.matrix.Matrix;
import com.powsybl.math.matrix.MatrixException;
import com.powsybl.math.matrix.MatrixFactory;
import gnu.trove.list.array.TIntArrayList;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.Iterator;
import java.util.Objects;
import java.util.concurrent.TimeUnit;

import static com.powsybl.openloadflow.util.Markers.PERFORMANCE_MARKER;

/**
 * The derivatives of an equation system. The matrix is built for any shape, but {@link #solve} and
 * {@link #solveTransposed} go through an LU decomposition, which exists only for a square system.
 * On any other shape they throw.
 *
 * @author Geoffroy Jamgotchian {@literal <geoffroy.jamgotchian at rte-france.com>}
 */
public class JacobianMatrix<V extends Enum<V> & Quantity, E extends Enum<E> & Quantity>
        implements EquationSystemIndexListener<V, E>, StateVectorListener, AutoCloseable {

    protected static final Logger LOGGER = LoggerFactory.getLogger(JacobianMatrix.class);

    protected final EquationSystem<V, E> equationSystem;

    protected final MatrixFactory matrixFactory;

    private final boolean invalidateValuesWhenStateUpdate; // in DC mode, there is no need to recompute derivatives after state update

    protected Matrix matrix;

    private LUDecomposition lu;

    // A structure change (equations or variables entering or leaving the index) requires a new matrix and a full LU
    // decomposition (symbolic analysis and numeric factorization). Security and sensitivity analyses restore the base
    // case after each contingency, which often gives back the base structure. So the matrix and LU decomposition of a
    // reference structure are kept when the structure changes, and reused when the structure becomes identical to it
    // again: values are refilled and the LU decomposition is numerically re-factorized from scratch with
    // update(false), reusing only the symbolic analysis. As pivots are chosen again for the new values, the result is
    // the same as with a full decomposition when the symbolic analysis only depends on the structure (KLU).

    private MatrixStructure structure; // how the current matrix has been built, null if not recorded

    private boolean currentIsReference; // current matrix and LU decomposition are the reference structure ones

    private boolean nextStructureIsReference; // the next structure built becomes the reference one

    // reference structure matrix, LU decomposition and structure, kept while the current structure differs from it
    private Matrix referenceMatrix;

    private LUDecomposition referenceLu;

    private MatrixStructure referenceStructure;

    /**
     * Exact record of how {@link #initDer()} has built a matrix: the sequence of (row, column) insertions and the
     * element indexes returned by the matrix. Matrices created by the same factory with the same dimensions and the
     * same insertion sequence have the same structure (for a sparse matrix, the same column starts and row indices,
     * which a sparse LU decomposition requires to reuse its symbolic analysis), and comparing the returned element
     * indexes guarantees that the ones cached by the equations are valid for both matrices.
     */
    private static final class MatrixStructure {

        private final int rowCount;

        private final int columnCount;

        private final TIntArrayList rows;

        private final TIntArrayList columns;

        private final TIntArrayList elementIndexes;

        private MatrixStructure(int rowCount, int columnCount, int estimatedValueCount) {
            this.rowCount = rowCount;
            this.columnCount = columnCount;
            rows = new TIntArrayList(estimatedValueCount);
            columns = new TIntArrayList(estimatedValueCount);
            elementIndexes = new TIntArrayList(estimatedValueCount);
        }

        private int add(int row, int column, int elementIndex) {
            rows.add(row);
            columns.add(column);
            elementIndexes.add(elementIndex);
            return elementIndex;
        }

        private boolean isSameAs(MatrixStructure other) {
            return rowCount == other.rowCount
                    && columnCount == other.columnCount
                    && rows.equals(other.rows)
                    && columns.equals(other.columns)
                    && elementIndexes.equals(other.elementIndexes);
        }
    }

    protected enum Status {
        VALID,
        VALUES_INVALID, // same structure but values have to be updated
        VALUES_AND_ZEROS_INVALID, // same structure but values have to be updated and non zero values might have changed
        STRUCTURE_INVALID, // structure has changed
    }

    private Status status = Status.STRUCTURE_INVALID;

    public JacobianMatrix(EquationSystem<V, E> equationSystem, MatrixFactory matrixFactory, boolean invalidateValuesWhenStateUpdate) {
        this.equationSystem = Objects.requireNonNull(equationSystem);
        this.matrixFactory = Objects.requireNonNull(matrixFactory);
        this.invalidateValuesWhenStateUpdate = invalidateValuesWhenStateUpdate;
        equationSystem.getIndex().addListener(this);
        equationSystem.getStateVector().addListener(this);
    }

    public JacobianMatrix(EquationSystem<V, E> equationSystem, MatrixFactory matrixFactory) {
        this(equationSystem, matrixFactory, true);
    }

    public MatrixFactory getMatrixFactory() {
        return matrixFactory;
    }

    protected void updateStatus(Status status) {
        if (status.ordinal() > this.status.ordinal()) {
            this.status = status;
        }
    }

    @Override
    public void onEquationChange(SingleEquation<V, E> equation, ChangeType changeType) {
        updateStatus(Status.STRUCTURE_INVALID);
    }

    @Override
    public void onVariableChange(Variable<V> variable, ChangeType changeType) {
        updateStatus(Status.STRUCTURE_INVALID);
    }

    @Override
    public void onEquationTermChange(SingleEquationTerm<V, E> term) {
        updateStatus(Status.VALUES_AND_ZEROS_INVALID);
    }

    @Override
    public void onEquationArrayChange(EquationArray<V, E> equationArray, ChangeType changeType) {
        updateStatus(Status.STRUCTURE_INVALID);
    }

    @Override
    public void onEquationTermArrayChange(EquationTermArray<V, E> equationTermArray, int termNum, ChangeType changeType) {
        updateStatus(Status.VALUES_AND_ZEROS_INVALID);
    }

    @Override
    public void onEquationIndexOrderChanged() {
        updateStatus(Status.STRUCTURE_INVALID);
    }

    @Override
    public void onEquationTermConstantsChanged() {
        updateStatus(Status.VALUES_INVALID);
    }

    @Override
    public void onStateUpdate() {
        if (invalidateValuesWhenStateUpdate) {
            updateStatus(Status.VALUES_INVALID);
        }
    }

    protected void initDer() {
        Stopwatch stopwatch = Stopwatch.createStarted();
        int rowCount = equationSystem.getIndex().getRowCount();
        int columnCount = equationSystem.getIndex().getColumnCount();

        int estimatedNonZeroValueCount = rowCount * 3;
        matrix = matrixFactory.create(rowCount, columnCount, estimatedNonZeroValueCount);
        MatrixStructure newStructure = new MatrixStructure(rowCount, columnCount, estimatedNonZeroValueCount);

        // When initializing the matrix, it must be filled in the column order (in case of SparseMatrix)
        //
        // SingleEquations are sorted by their column number
        // EquationArrays are sorted by their first column number (and all following column numbers are contiguous for a defined length)
        //
        // Example of EquationSystemIndex organization (e.g. in Fast Decoupled) with each index (corresponding to unique column number) :
        //   0    |   1    | ... | 12 | 13 | ... | 31 | 32 | 33 | ... | 51 |   52   |   53   | ... | 64 | ... | 83 | 84 | ... | 101 |  <-- index
        // Single | Single | ... |        Array       |        Array       | Single | Single | ... |     Array     |      Array     |

        Iterator<SingleEquation<V, E>> itSortedSingleEquation = equationSystem.getIndex().getSortedSingleEquationsToSolve().iterator();
        Iterator<EquationArray<V, E>> itSortedEquationArray = equationSystem.getIndex().getSortedEquationArraysToSolve().iterator();

        SingleEquation<V, E> eq = itSortedSingleEquation.hasNext() ? itSortedSingleEquation.next() : null;
        EquationArray<V, E> eqArray = itSortedEquationArray.hasNext() ? itSortedEquationArray.next() : null;
        int index = 0; // index is either the column number of SingleEquation, either the first column of EquationArray
        while (eq != null || eqArray != null) {
            while (eq != null && index == eq.getColumn()) { // Compute derivatives of all SingleEquations until next EquationArray
                final int column = index;
                eq.der((variable, value, matrixElementIndex) -> {
                    int row = variable.getRow();
                    return newStructure.add(row, column, matrix.addAndGetIndex(row, column, value));
                });
                index++;
                eq = itSortedSingleEquation.hasNext() ? itSortedSingleEquation.next() : null;
            }
            while (eqArray != null && index == eqArray.getFirstColumn()) { // Compute derivatives of next EquationArrays
                eqArray.der((column, row, value, matrixElementIndex) ->
                        newStructure.add(row, column, matrix.addAndGetIndex(row, column, value)));
                index += eqArray.getLength();
                eqArray = itSortedEquationArray.hasNext() ? itSortedEquationArray.next() : null;
            }
        }
        structure = newStructure;

        LOGGER.debug(PERFORMANCE_MARKER, "Jacobian matrix built in {} us", stopwatch.elapsed(TimeUnit.MICROSECONDS));
    }

    private void clearLu() {
        if (lu != null) {
            lu.close();
        }
        lu = null;
    }

    private void releaseReference() {
        if (referenceLu != null) {
            referenceLu.close();
        }
        referenceMatrix = null;
        referenceLu = null;
        referenceStructure = null;
    }

    /**
     * Builds the matrix of the current structure.
     *
     * @return true if the structure is identical to the reference one, whose matrix and LU decomposition become the
     * current ones: their values then have to be refilled and the LU decomposition re-factorized with update(false).
     */
    private boolean initMatrix() {
        if (currentIsReference) {
            // keep the reference matrix and LU decomposition for a later reuse
            referenceMatrix = matrix;
            referenceLu = lu;
            referenceStructure = structure;
            lu = null;
            currentIsReference = false;
        } else {
            clearLu();
        }

        structure = null; // left null by subclasses building their own matrix: no reuse for them
        initDer();
        boolean becomesReference = nextStructureIsReference;
        nextStructureIsReference = false;
        if (structure == null) {
            return false;
        }

        if (referenceStructure == null) {
            // no reference yet: the first structure built becomes the reference one
            currentIsReference = true;
            return false;
        }

        if (structure.isSameAs(referenceStructure)) {
            // the matrix just built is dropped, the element indexes cached by the equations are valid for the
            // reference matrix (checked by the structure comparison)
            matrix = referenceMatrix;
            lu = referenceLu;
            structure = referenceStructure;
            referenceMatrix = null;
            referenceLu = null;
            referenceStructure = null;
            currentIsReference = true;
            return true;
        }

        if (becomesReference) {
            // chosen by useCurrentStructureAsReference() while the structure was invalid
            releaseReference();
            currentIsReference = true;
        }
        return false;
    }

    /**
     * Makes the current structure the reference one, whose matrix and LU decomposition are kept when the structure
     * changes and reused when the structure becomes identical to it again. By default, the reference structure is the
     * first one built. Analyses that restore a base state after each simulation (security and sensitivity analyses)
     * should call this method on that base state, so that the reference structure is the one restored and depends
     * neither on the order of the simulations nor on how they are split between threads.
     * <p>
     * If the structure has changed since the matrix was last built, the derivatives are not evaluated by this method,
     * as the state vector may not have been resized for the new structure yet (solvers do it at the start of their
     * run): the structure built at the next update, which is the current one unless the equation system changes
     * again before, becomes the reference one.
     */
    public void useCurrentStructureAsReference() {
        if (status == Status.STRUCTURE_INVALID) {
            // also when nothing has been built yet, the first structure built being the reference one anyway
            nextStructureIsReference = true;
        } else if (!currentIsReference && structure != null) {
            releaseReference();
            currentIsReference = true;
        }
    }

    protected void updateDer() {
        Stopwatch stopwatch = Stopwatch.createStarted();

        matrix.reset();
        for (SingleEquation<V, E> eq : equationSystem.getIndex().getSortedSingleEquationsToSolve()) {
            eq.der((variable, value, matrixElementIndex) -> {
                matrix.addAtIndex(matrixElementIndex, value);
                return matrixElementIndex; // don't change element index
            });
        }
        for (var eq : equationSystem.getIndex().getSortedEquationArraysToSolve()) {
            eq.der((column, row, value, matrixElementIndex) -> {
                matrix.addAtIndex(matrixElementIndex, value);
                return matrixElementIndex; // don't change element index
            });
        }

        LOGGER.debug(PERFORMANCE_MARKER, "Jacobian matrix values updated in {} us", stopwatch.elapsed(TimeUnit.MICROSECONDS));
    }

    private void updateLu(boolean allowIncrementalUpdate) {
        if (lu != null) {
            Stopwatch stopwatch = Stopwatch.createStarted();

            lu.update(allowIncrementalUpdate);

            LOGGER.debug(PERFORMANCE_MARKER, "LU decomposition updated in {} us", stopwatch.elapsed(TimeUnit.MICROSECONDS));
        }
    }

    private void updateValues(boolean allowIncrementalUpdate) {
        updateDer();
        try {
            updateLu(allowIncrementalUpdate);
        } catch (MatrixException ex) {
            if (allowIncrementalUpdate) {
                // Try another time without incremental
                LOGGER.warn("Exception when updating LU matrix in incremental mode. Retrying without incremental mode");
                updateLu(false);
            } else {
                // Rethrow the exception
                throw ex;
            }
        }
    }

    public void forceUpdate() {
        update();
    }

    private void update() {
        if (status != Status.VALID) {
            switch (status) {
                case STRUCTURE_INVALID:
                    if (initMatrix()) {
                        // never update(true): pivots chosen for other values must not be reused. On failure, the
                        // status stays invalid and the next update goes through this path again
                        updateValues(false);
                    }
                    break;

                case VALUES_INVALID:
                    updateValues(true);
                    break;

                case VALUES_AND_ZEROS_INVALID:
                    updateValues(false);
                    break;

                default:
                    break;
            }
            status = Status.VALID;
        }
    }

    public Matrix getMatrix() {
        update();
        return matrix;
    }

    /**
     * For consumers of {@link #getMatrix()} that require a square system without going through an LU decomposition.
     * Checked on the equation system rather than on the matrix, which is a square sub-matrix in fast decoupled mode.
     *
     * @throws com.powsybl.commons.PowsyblException if the equation system is not square
     */
    public void checkSquare() {
        int rowCount = equationSystem.getIndex().getRowCount();
        int columnCount = equationSystem.getIndex().getColumnCount();
        if (rowCount != columnCount) {
            throw new PowsyblException("Expected to have same number of equations (" + columnCount
                    + ") and variables (" + rowCount + ")");
        }
    }

    private LUDecomposition getLUDecomposition() {
        checkSquare();
        Matrix m = getMatrix();
        if (lu == null) {
            Stopwatch stopwatch = Stopwatch.createStarted();

            lu = m.decomposeLU();

            LOGGER.debug(PERFORMANCE_MARKER, "LU decomposition done in {} us", stopwatch.elapsed(TimeUnit.MICROSECONDS));
        }
        return lu;
    }

    /** Requires a square equation system. */
    public void solve(double[] b) {
        getLUDecomposition().solve(b);
    }

    /** Requires a square equation system. */
    public void solveTransposed(double[] b) {
        getLUDecomposition().solveTransposed(b);
    }

    /** Requires a square equation system. */
    public void solve(DenseMatrix b) {
        getLUDecomposition().solve(b);
    }

    /** Requires a square equation system. */
    public void solveTransposed(DenseMatrix b) {
        getLUDecomposition().solveTransposed(b);
    }

    @Override
    public void close() {
        equationSystem.getIndex().removeListener(this);
        equationSystem.getStateVector().removeListener(this);
        matrix = null;
        structure = null;
        currentIsReference = false;
        nextStructureIsReference = false;
        clearLu();
        releaseReference();
    }
}
