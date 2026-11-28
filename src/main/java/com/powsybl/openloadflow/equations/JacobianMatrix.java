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
 * <p>The equations keep a single matrix element index per derivative, set by the last Jacobian matrix that built the
 * structure: an element index of the model matrix when it is filled directly (natural pairing disabled, or a model
 * pairing that declares the identity), an entry number otherwise. Several Jacobian matrices can share an equation system
 * only if they produce the same kind of indexes: either all record entries (natural pairing, with a model pairing that
 * does not declare the identity), whatever their matrix factories, or all fill the model matrix directly with the same
 * matrix factory class. Otherwise they corrupt each other's value updates (e.g. one with and one without natural
 * pairing on a system whose model pairing does not declare the identity).</p>
 *
 * @author Geoffroy Jamgotchian {@literal <geoffroy.jamgotchian at rte-france.com>}
 */
public class JacobianMatrix<V extends Enum<V> & Quantity, E extends Enum<E> & Quantity>
        implements EquationSystemIndexListener<V, E>, StateVectorListener, AutoCloseable {

    protected static final Logger LOGGER = LoggerFactory.getLogger(JacobianMatrix.class);

    protected final EquationSystem<V, E> equationSystem;

    protected final MatrixFactory matrixFactory;

    private final boolean invalidateValuesWhenStateUpdate; // in DC mode, there is no need to recompute derivatives after state update

    /**
     * True to give the LU decomposition a solver layout built from the natural equation/variable pairing, false to
     * decompose the model matrix as it is.
     */
    private final boolean naturalPairing;

    protected Matrix matrix;

    private LUDecomposition lu;

    /**
     * Element index in {@link #matrix} of each Jacobian entry recorded by {@link #initDer()}, null while
     * {@link #matrix} is not built or if it has been filled directly (natural pairing disabled or identity pairing).
     */
    private int[] modelElementIndexes;

    /**
     * Jacobian entries of the current structure, with their current values, kept while {@link #matrix} is not built
     * (solver layout only), so that it can be built on demand.
     */
    private JacobianEntries entries;

    /**
     * Layout of the matrix given to the LU decomposition, built from the natural equation/variable pairing, or null
     * if the LU decomposition is done on {@link #matrix} directly.
     */
    private JacobianSolverLayout layout;

    /**
     * Number of Jacobian entries of the last structure, used as the initial capacity of the next one: consecutive
     * structures (e.g. contingencies of a security analysis) have similar sizes, so the entries are recorded without
     * growing their buffers.
     */
    private int lastEntryCount = 0;

    protected enum Status {
        VALID,
        VALUES_INVALID, // same structure but values have to be updated
        VALUES_AND_ZEROS_INVALID, // same structure but values have to be updated and non zero values might have changed
        STRUCTURE_INVALID, // structure has changed
    }

    private Status status = Status.STRUCTURE_INVALID;

    /**
     * @param invalidateValuesWhenStateUpdate false if the derivatives do not depend on the state (linear system)
     * @param naturalPairing true to give the LU decomposition the Jacobian with each equation paired on the diagonal with
     *                       the variable it naturally determines (see {@link JacobianSolverLayout}), false to decompose
     *                       the Jacobian in model numbering
     */
    public JacobianMatrix(EquationSystem<V, E> equationSystem, MatrixFactory matrixFactory, boolean invalidateValuesWhenStateUpdate,
                          boolean naturalPairing) {
        this.equationSystem = Objects.requireNonNull(equationSystem);
        this.matrixFactory = Objects.requireNonNull(matrixFactory);
        this.invalidateValuesWhenStateUpdate = invalidateValuesWhenStateUpdate;
        this.naturalPairing = naturalPairing;
        equationSystem.getIndex().addListener(this);
        equationSystem.getStateVector().addListener(this);
    }

    /**
     * A Jacobian matrix without natural pairing: the LU decomposition gets the Jacobian in model numbering.
     *
     * @param invalidateValuesWhenStateUpdate false if the derivatives do not depend on the state (linear system)
     */
    public JacobianMatrix(EquationSystem<V, E> equationSystem, MatrixFactory matrixFactory, boolean invalidateValuesWhenStateUpdate) {
        this(equationSystem, matrixFactory, invalidateValuesWhenStateUpdate, false);
    }

    /**
     * A Jacobian matrix of a nonlinear system (derivatives updated at each state update), without natural pairing.
     */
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

        int estimatedNonZeroValueCount = estimateNonZeroValueCount(rowCount);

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

        // derivatives are first recorded as entries: the equations keep the entry number as their matrix element index,
        // and each entry is then mapped to its element in the model matrix and, if any, in the solver matrix of the
        // layout (see JacobianSolverLayout). If no layout can result (natural pairing disabled, or a model pairing that
        // guarantees the identity), the model matrix is filled directly instead, and the equations keep its element
        // indexes: no extra cost
        EquationVariablePairing<V, E> pairing = equationSystem.getVariablePairing();
        boolean direct = !naturalPairing || pairing != null && pairing.isIdentity(equationSystem.getIndex());
        JacobianEntries entries;
        if (direct) {
            entries = null;
            layout = null;
            modelElementIndexes = null;
            this.entries = null;
            matrix = matrixFactory.create(rowCount, columnCount, estimatedNonZeroValueCount);
        } else {
            entries = new JacobianEntries(columnCount, Math.max(estimatedNonZeroValueCount, lastEntryCount));
        }

        SingleEquation<V, E> eq = itSortedSingleEquation.hasNext() ? itSortedSingleEquation.next() : null;
        EquationArray<V, E> eqArray = itSortedEquationArray.hasNext() ? itSortedEquationArray.next() : null;
        int index = 0; // index is either the column number of SingleEquation, either the first column of EquationArray
        while (eq != null || eqArray != null) {
            while (eq != null && index == eq.getColumn()) { // Compute derivatives of all SingleEquations until next EquationArray
                final int column = index;
                eq.derWithActivity((variable, value, hasActiveTerm, matrixElementIndex) -> direct
                        ? matrix.addAndGetIndex(variable.getRow(), column, value)
                        : entries.add(variable.getRow(), column, value, hasActiveTerm));
                index++;
                eq = itSortedSingleEquation.hasNext() ? itSortedSingleEquation.next() : null;
            }
            while (eqArray != null && index == eqArray.getFirstColumn()) { // Compute derivatives of next EquationArrays
                eqArray.derWithActivity((column, row, value, hasActiveTerm, matrixElementIndex) -> direct
                        ? matrix.addAndGetIndex(row, column, value)
                        : entries.add(row, column, value, hasActiveTerm));
                index += eqArray.getLength();
                eqArray = itSortedEquationArray.hasNext() ? itSortedEquationArray.next() : null;
            }
        }

        if (direct) {
            LOGGER.debug(PERFORMANCE_MARKER, "Jacobian matrix built in {} us", stopwatch.elapsed(TimeUnit.MICROSECONDS));
            return;
        }
        lastEntryCount = entries.getCount();

        layout = JacobianSolverLayout.create(equationSystem, entries, matrixFactory);
        if (layout == null) {
            // the LU decomposition is done on the model matrix
            buildModelMatrix(entries);
        } else {
            // the model matrix is only needed by consumers of getMatrix(): built on demand, which saves building and
            // updating a second copy of the Jacobian in the usual case (Newton-Raphson only solves)
            matrix = null;
            modelElementIndexes = null;
            this.entries = entries;
        }

        LOGGER.debug(PERFORMANCE_MARKER, "Jacobian matrix built in {} us", stopwatch.elapsed(TimeUnit.MICROSECONDS));
    }

    private static int estimateNonZeroValueCount(int rowCount) {
        return rowCount * 3;
    }

    /**
     * Build the model matrix from the recorded entries (in column order, as required to fill a SparseMatrix).
     */
    private void buildModelMatrix(JacobianEntries entries) {
        int rowCount = equationSystem.getIndex().getRowCount();
        int columnCount = equationSystem.getIndex().getColumnCount();
        matrix = matrixFactory.create(rowCount, columnCount, estimateNonZeroValueCount(rowCount));
        int[] columnStart = entries.getColumnStart();
        modelElementIndexes = new int[entries.getCount()];
        for (int column = 0; column < columnCount; column++) {
            for (int entry = columnStart[column]; entry < columnStart[column + 1]; entry++) {
                modelElementIndexes[entry] = matrix.addAndGetIndex(entries.getRow(entry), column, entries.getValue(entry));
            }
        }
        this.entries = null;
    }

    /**
     * @param entry the matrix element index kept by the equations: an entry number, or an element index of the model
     *              matrix if it has been filled directly (no entry recorded)
     */
    private void updateEntry(int entry, double value) {
        if (matrix != null) {
            matrix.addAtIndex(modelElementIndexes != null ? modelElementIndexes[entry] : entry, value);
        } else {
            entries.setValue(entry, value);
        }
        if (layout != null) {
            layout.addValue(entry, value);
        }
    }

    private void clearLu() {
        if (lu != null) {
            lu.close();
        }
        lu = null;
    }

    private void initMatrix() {
        initDer();
        clearLu();
    }

    protected void updateDer() {
        Stopwatch stopwatch = Stopwatch.createStarted();

        if (matrix != null) {
            matrix.reset();
        }
        if (layout != null) {
            layout.getSolverMatrix().reset();
        }
        for (SingleEquation<V, E> eq : equationSystem.getIndex().getSortedSingleEquationsToSolve()) {
            eq.der((variable, value, entry) -> {
                updateEntry(entry, value);
                return entry; // don't change element index
            });
        }
        for (var eq : equationSystem.getIndex().getSortedEquationArraysToSolve()) {
            eq.der((column, row, value, entry) -> {
                updateEntry(entry, value);
                return entry; // don't change element index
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
                    initMatrix();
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

    /**
     * Get the Jacobian matrix in model numbering (columns are equations, rows are variables). With a solver layout,
     * it is built at the first call after a structure change, and then kept up to date with the values.
     */
    public Matrix getMatrix() {
        update();
        if (matrix == null) {
            buildModelMatrix(entries);
        }
        return matrix;
    }

    /**
     * @return the layout of the matrix given to the LU decomposition, or null if it is {@link #getMatrix()} itself
     */
    JacobianSolverLayout getSolverLayout() {
        update();
        return layout;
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
        update();
        if (lu == null) {
            Stopwatch stopwatch = Stopwatch.createStarted();

            lu = layout != null ? layout.getSolverMatrix().decomposeLU() : matrix.decomposeLU();

            LOGGER.debug(PERFORMANCE_MARKER, "LU decomposition done in {} us", stopwatch.elapsed(TimeUnit.MICROSECONDS));
        }
        return lu;
    }

    /** Requires a square equation system. */
    public void solve(double[] b) {
        LUDecomposition luDecomposition = getLUDecomposition();
        if (layout != null) {
            layout.solve(luDecomposition, b);
        } else {
            luDecomposition.solve(b);
        }
    }

    /** Requires a square equation system. */
    public void solveTransposed(double[] b) {
        LUDecomposition luDecomposition = getLUDecomposition();
        if (layout != null) {
            layout.solveTransposed(luDecomposition, b);
        } else {
            luDecomposition.solveTransposed(b);
        }
    }

    /** Requires a square equation system. */
    public void solve(DenseMatrix b) {
        LUDecomposition luDecomposition = getLUDecomposition();
        if (layout != null) {
            layout.solve(luDecomposition, b);
        } else {
            luDecomposition.solve(b);
        }
    }

    /** Requires a square equation system. */
    public void solveTransposed(DenseMatrix b) {
        LUDecomposition luDecomposition = getLUDecomposition();
        if (layout != null) {
            layout.solveTransposed(luDecomposition, b);
        } else {
            luDecomposition.solveTransposed(b);
        }
    }

    @Override
    public void close() {
        equationSystem.getIndex().removeListener(this);
        equationSystem.getStateVector().removeListener(this);
        matrix = null;
        modelElementIndexes = null;
        entries = null;
        layout = null;
        clearLu();
    }
}
