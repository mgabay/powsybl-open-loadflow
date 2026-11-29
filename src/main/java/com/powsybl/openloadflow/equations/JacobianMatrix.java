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
import com.powsybl.openloadflow.util.BufferedDenseMatrix;
import com.powsybl.openloadflow.util.lu.BlockLuMatrix;
import com.powsybl.openloadflow.util.lu.BlockLuMatrixFactory;
import com.powsybl.openloadflow.util.lu.StructuredLuDecomposition;
import gnu.trove.list.array.TIntArrayList;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.DoubleBuffer;
import java.util.Arrays;
import java.util.Iterator;
import java.util.Objects;
import java.util.concurrent.TimeUnit;

import static com.powsybl.openloadflow.util.Markers.PERFORMANCE_MARKER;

/**
 * The derivatives of an equation system. The matrix is built for any shape, but {@link #solve} and
 * {@link #solveTransposed} go through an LU decomposition, which exists only for a square system.
 * On any other shape they throw.
 * <p>
 * With natural pairing (opt-in), the LU decomposition gets a permuted copy of the Jacobian with each equation paired on
 * the diagonal with the variable it naturally determines (see {@link JacobianSolverLayout}).
 * <p>
 * When the structure is preserved (constructor flag, set for the AC Newton-Raphson Jacobian by the load flow parameter
 * preserveJacobianStructure, on by default), a structure made of a subset of the equations and variables of the
 * reference structure is solved with the matrix and LU decomposition of the reference structure (see
 * {@link #JacobianMatrix(EquationSystem, MatrixFactory, boolean, boolean, boolean)}). With natural pairing, the matrix of
 * the reference structure is the one given to the LU decomposition, that is the permuted copy of its solver layout: a
 * mapped structure keeps the pairs of the reference structure whose equation and variable are both left.
 * <p>
 * The equations keep a single matrix element index per derivative, set by the last Jacobian matrix that built the
 * structure: an element index of the model matrix when it is filled directly (natural pairing disabled, or a model
 * pairing that declares the identity), an entry number otherwise, or an element index of the matrix of the reference
 * structure when the current structure is mapped onto it. Several Jacobian matrices can share an equation system only
 * if they produce the same kind of indexes and none preserves its structure: either all record entries (natural
 * pairing, with a model pairing that does not declare the identity), whatever their matrix factories, or all fill the
 * model matrix directly with the same matrix factory class. Otherwise they corrupt each other's value updates (e.g. one
 * with and one without natural pairing on a system whose model pairing does not declare the identity).
 *
 * @author Geoffroy Jamgotchian {@literal <geoffroy.jamgotchian at rte-france.com>}
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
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
     * (solver layout only), so that it can be built on demand. Also the entries just recorded by {@link #initDer()},
     * before the solver layout is computed.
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

    // reference structure matrices, LU decomposition, structure and solver layout, kept while the current structure
    // differs from it (the fields of the current structure with the same name)
    private Matrix referenceMatrix;

    private LUDecomposition referenceLu;

    private MatrixStructure referenceStructure;

    private int[] referenceModelElementIndexes;

    private JacobianSolverLayout referenceSolverLayout;

    // Structure preservation (constructor flag). When the structure changes into a subset of the reference one (equations and
    // variables removed, for instance the ones of buses lost by a contingency, nothing added), the matrix of the
    // reference structure is kept as a physical layout: each remaining equation and variable keeps the column and row
    // it has in the reference structure, and each removed equation (dead column) is paired with a removed variable
    // (dead row) on an element of the reference structure, which gets the value 1, all the other elements of dead
    // columns and rows being exactly 0. The physical matrix is then a permutation of diag(J, I), where J is the matrix
    // of the current structure: eliminating a unit pivot whose row and column are otherwise exactly zero changes no
    // other element, also in floating point (0 * x = 0 and a - 0 = a for finite values), so the solution of the
    // current structure is the one of J alone for the same pivot sequence, and the LU decomposition of the reference
    // structure can be re-factorized with update(false), reusing its symbolic analysis instead of a full decomposition.
    // Pivots are chosen again for the new values; the pivot sequence may differ from a full decomposition of J (with
    // KLU, the ordering is the one of the reference structure), which changes results at rounding level only.
    // Right-hand sides and solutions are copied between the logical (current structure) and physical (reference
    // structure) numberings, with zeros in the right-hand side slots of dead columns or rows.
    // With natural pairing, the physical matrix is the one given to the LU decomposition of the reference structure,
    // that is the permuted copy of its solver layout (or its model matrix if it has no layout): the physical numbering
    // is the solver numbering of the reference structure, and the solver layout is not used while the current structure
    // is mapped (the mapping replaces it). The pairs of the reference structure whose equation and variable are both
    // left stay on the diagonal; the pairing of the current structure is not computed.
    private final boolean preserveStructure;

    private boolean mapped; // the current structure is mapped onto the reference one (whose matrix is filled directly)

    private LayoutMapping mapping; // current structure mapped onto the reference one, null if identical or not mapped

    private LayoutMismatch layoutMismatch; // why the current structure is not mapped onto the reference one, null if it is or if not tried

    // keys of the current structure computed by a failed mapping onto the reference layout, reused for the structure
    // built right after it (the equation system has not changed in between), or null
    private StructureKeys unmappedStructureKeys;

    /**
     * Matrix of a mapped structure whose derivatives are not all elements of the reference matrix, in the physical
     * numbering of the reference structure (equations in slots, see below), with its pattern and the element index of
     * each entry number (the derivatives, numbered as the equations keep them, then the unit pivots of the dead slots).
     */
    private record RemappedMatrix(Matrix matrix, int[] columnStart, int[] rows, int[] elementIndexes) {
    }

    // Equations taking the place of others (in slots; decomposition implementing StructuredLuDecomposition only). An
    // equation absent from the reference structure can be mapped onto the column (slot) of a reference equation
    // naturally paired with the same variable, if that equation is not in the current structure: the reactive power
    // balance of a bus switched from voltage control (PV to PQ) takes the column of its voltage target, and conversely.
    // Its derivatives are not elements of the reference matrix, but they are in the blocks that the decomposition
    // already factorizes (those of the active power balance of the same bus): the current structure then gets a matrix
    // of its own, in the physical numbering of the reference structure, which the decomposition of the reference
    // structure factorizes without a new symbolic analysis (StructuredLuDecomposition.useMatrix). The same applies to
    // any mapped structure with a derivative outside the reference matrix. With other decompositions (KLU), such
    // structures are built and decomposed as new ones, as before.
    private RemappedMatrix remapped; // matrix of the current mapped structure when it is not the reference one, or null

    // the remapped matrix of the structure current when the reference factorization was captured (the base state of an
    // analysis whose base load flow switched buses, PV/PQ), reused for the mapped structures that follow whose entries
    // are in its pattern (the base state restored, buses lost), so that they are factorized relative to the reference
    // factorization (StructuredLuDecomposition.factorizeReference)
    private RemappedMatrix referenceRemapped;

    // whether the mapped structures whose entries are in the pattern of referenceRemapped are located in it directly
    // (remapInsideReferenceRemapped; tests compare with the general path), and how many were
    private boolean remapInsideReferencePattern = true;
    private int remapsInsideReferencePattern;

    // a reference factorization to capture at the next update (structure invalid when it was asked for)
    private boolean referenceFactorizationPending;

    private double[] workVector; // physical right-hand side of vector solves, reused

    private ByteBuffer workBuffer; // physical right-hand sides of matrix solves (blocks of columns), reused

    /**
     * Maximum number of values of a block of physical right-hand sides (256 KB), so that a block stays in the processor
     * cache from its copy from the right-hand sides to the copy of its solutions back (which halves the cost of the
     * copies, measured on 4000 right-hand sides of the IEEE 300 buses network), and that the memory needed to solve with
     * a mapped structure is bounded whatever the number of right-hand sides (sensitivity analyses can solve for a number
     * of right-hand sides limited only by the maximum size of a dense matrix).
     */
    private static final int MAX_WORK_BLOCK_VALUE_COUNT = 1 << 15;

    /**
     * Minimum number of columns of a block of physical right-hand sides, whatever the size of the matrix: sparse LU
     * decompositions solve several right-hand sides in a single pass over their factors (KLU: 4).
     */
    private static final int MIN_WORK_BLOCK_COLUMN_COUNT = 4;

    /**
     * Reasons why a structure is not mapped onto the layout of the reference structure, in the order they are checked.
     */
    enum LayoutMismatch {
        NOT_SQUARE, // the current or the reference structure is not square: no LU decomposition
        EQUATION_ADDED, // an equation is not in the reference structure
        VARIABLE_ADDED, // a variable is not in the reference structure
        // the same equations and variables as a reference structure with a solver layout: the structure is built and
        // compared with the reference one instead, which reuses the reference matrix, solver layout and LU decomposition
        // for an identical structure with the same pairing, so that solves go through the solver layout and the model
        // matrix stays available (a mapping would permute the right-hand sides and solutions as the layout does)
        SAME_ITEMS_AS_PAIRED_REFERENCE,
        SLOT_CONFLICT, // an equation not in the reference structure has no free column (slot) to take
        SLOT_VARIABLE_REMOVED, // the variable of the column an equation would take is not in the current structure
        UNPAIRABLE, // removed equations and variables cannot be paired on elements of the reference structure
        ELEMENT_OUTSIDE_REFERENCE, // a derivative is not an element of the reference structure (e.g. a recreated equation)
        // an equation taking a column (slot) has no derivative with respect to its variable, or a derivative falls
        // outside the blocks factorized by the decomposition of the reference structure
        OUTSIDE_ANALYSIS,
    }

    /**
     * Keys identifying the equation of each column and the variable of each row of a structure, independently of the
     * column and row numbers, which change with the structure.
     */
    private static final class StructureKeys {

        private final long[] columnKeys;

        private final long[] pairedRowKeys; // key of the variable naturally paired with the equation of each column, or JacobianReferenceLayout.NO_KEY

        private final long[] slotRowKeys; // key of the variable of the slot the equation of each column can take, or JacobianReferenceLayout.NO_KEY

        private final long[] rowKeys;

        private StructureKeys(int rowCount, int columnCount) {
            columnKeys = new long[columnCount];
            pairedRowKeys = new long[columnCount];
            slotRowKeys = new long[columnCount];
            rowKeys = new long[rowCount];
        }
    }

    /**
     * Mapping of the current structure onto the layout of the reference structure.
     */
    private static final class LayoutMapping {

        private final int size; // physical size, the one of the reference structure

        private final int[] columnMap; // physical column of each logical column

        private final int[] rowMap; // physical row of each logical row

        private final int[] deadColumns;

        private final int[] deadRows;

        private final int[] pairElementIndexes; // element of each unit pivot pairing a dead column with a dead row

        private LayoutMapping(int size, int[] columnMap, int[] rowMap, int[] deadColumns, int[] deadRows, int[] pairElementIndexes) {
            this.size = size;
            this.columnMap = columnMap;
            this.rowMap = rowMap;
            this.deadColumns = deadColumns;
            this.deadRows = deadRows;
            this.pairElementIndexes = pairElementIndexes;
        }

        private void addUnitPivots(Matrix matrix) {
            for (int elementIndex : pairElementIndexes) {
                matrix.addAtIndex(elementIndex, 1);
            }
        }
    }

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

        private final boolean entryIndexes; // element indexes are entry numbers (entries recorded), not matrix element indexes

        private StructureKeys keys; // recorded when the structure is preserved, null otherwise

        private JacobianReferenceLayout layout; // built at the first use of this structure as a reference layout

        private MatrixStructure(int rowCount, int columnCount, int estimatedValueCount, boolean entryIndexes) {
            this.rowCount = rowCount;
            this.columnCount = columnCount;
            this.entryIndexes = entryIndexes;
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
                    && entryIndexes == other.entryIndexes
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

    /**
     * @param invalidateValuesWhenStateUpdate whether derivatives depend on the state (false for a linear system)
     * @param naturalPairing true to give the LU decomposition the Jacobian with each equation paired on the diagonal with
     *                       the variable it naturally determines (see {@link JacobianSolverLayout}), false to decompose
     *                       the Jacobian in model numbering
     * @param preserveStructure whether a structure made of a subset of the equations and variables of the reference
     *                          structure (see {@link #useCurrentStructureAsReference()}) is solved with the matrix and
     *                          LU decomposition of the reference structure, re-factorized without a new symbolic
     *                          analysis. Solutions differ at rounding level from the ones of a full decomposition, and
     *                          {@link #getMatrix()} is then not available, as the matrix is the reference one. As the
     *                          equations cache the element index of each of their derivatives in the matrix, no other
     *                          Jacobian matrix may evaluate the derivatives of the same equation system.
     */
    public JacobianMatrix(EquationSystem<V, E> equationSystem, MatrixFactory matrixFactory, boolean invalidateValuesWhenStateUpdate,
                          boolean naturalPairing, boolean preserveStructure) {
        this.equationSystem = Objects.requireNonNull(equationSystem);
        this.matrixFactory = Objects.requireNonNull(matrixFactory);
        this.invalidateValuesWhenStateUpdate = invalidateValuesWhenStateUpdate;
        this.naturalPairing = naturalPairing;
        this.preserveStructure = preserveStructure;
        equationSystem.getIndex().addListener(this);
        equationSystem.getStateVector().addListener(this);
    }

    /**
     * A Jacobian matrix that does not preserve its structure.
     *
     * @param invalidateValuesWhenStateUpdate false if the derivatives do not depend on the state (linear system)
     * @param naturalPairing see {@link #JacobianMatrix(EquationSystem, MatrixFactory, boolean, boolean, boolean)}
     */
    public JacobianMatrix(EquationSystem<V, E> equationSystem, MatrixFactory matrixFactory, boolean invalidateValuesWhenStateUpdate,
                          boolean naturalPairing) {
        this(equationSystem, matrixFactory, invalidateValuesWhenStateUpdate, naturalPairing, false);
    }

    /**
     * A Jacobian matrix without natural pairing, that does not preserve its structure: the LU decomposition gets the
     * Jacobian in model numbering.
     *
     * @param invalidateValuesWhenStateUpdate false if the derivatives do not depend on the state (linear system)
     */
    public JacobianMatrix(EquationSystem<V, E> equationSystem, MatrixFactory matrixFactory, boolean invalidateValuesWhenStateUpdate) {
        this(equationSystem, matrixFactory, invalidateValuesWhenStateUpdate, false);
    }

    /**
     * A Jacobian matrix of a nonlinear system (derivatives updated at each state update), without natural pairing,
     * that does not preserve its structure.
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
        // layout (see JacobianSolverLayout and createSolverLayout()). If no layout can result (natural pairing disabled,
        // or a model pairing that guarantees the identity), the model matrix is filled directly instead, and the
        // equations keep its element indexes: no extra cost
        EquationVariablePairing<V, E> pairing = equationSystem.getVariablePairing();
        boolean direct = !naturalPairing || pairing != null && pairing.isIdentity(equationSystem.getIndex());
        JacobianEntries newEntries;
        modelElementIndexes = null;
        layout = null;
        if (direct) {
            newEntries = null;
            matrix = matrixFactory.create(rowCount, columnCount, estimatedNonZeroValueCount);
        } else {
            newEntries = new JacobianEntries(columnCount, Math.max(estimatedNonZeroValueCount, lastEntryCount));
            matrix = null;
        }
        // the record of the insertions, to compare the structure with the reference one
        MatrixStructure newStructure = new MatrixStructure(rowCount, columnCount, estimatedNonZeroValueCount, !direct);

        SingleEquation<V, E> eq = itSortedSingleEquation.hasNext() ? itSortedSingleEquation.next() : null;
        EquationArray<V, E> eqArray = itSortedEquationArray.hasNext() ? itSortedEquationArray.next() : null;
        int index = 0; // index is either the column number of SingleEquation, either the first column of EquationArray
        while (eq != null || eqArray != null) {
            while (eq != null && index == eq.getColumn()) { // Compute derivatives of all SingleEquations until next EquationArray
                final int column = index;
                eq.derWithActivity((variable, value, hasActiveTerm, matrixElementIndex) -> {
                    int row = variable.getRow();
                    return newStructure.add(row, column, direct
                            ? matrix.addAndGetIndex(row, column, value)
                            : newEntries.add(row, column, value, hasActiveTerm));
                });
                index++;
                eq = itSortedSingleEquation.hasNext() ? itSortedSingleEquation.next() : null;
            }
            while (eqArray != null && index == eqArray.getFirstColumn()) { // Compute derivatives of next EquationArrays
                eqArray.derWithActivity((column, row, value, hasActiveTerm, matrixElementIndex) ->
                        newStructure.add(row, column, direct
                                ? matrix.addAndGetIndex(row, column, value)
                                : newEntries.add(row, column, value, hasActiveTerm)));
                index += eqArray.getLength();
                eqArray = itSortedEquationArray.hasNext() ? itSortedEquationArray.next() : null;
            }
        }
        structure = newStructure;
        entries = newEntries;
        if (newEntries != null) {
            lastEntryCount = newEntries.getCount();
        }

        LOGGER.debug(PERFORMANCE_MARKER, "Jacobian matrix built in {} us", stopwatch.elapsed(TimeUnit.MICROSECONDS));
    }

    private static int estimateNonZeroValueCount(int rowCount) {
        return rowCount * 3;
    }

    /**
     * Completes the matrices of a structure whose entries have just been recorded by {@link #initDer()}: computes the
     * pairing and the solver layout, or builds the model matrix if the LU decomposition is done on it. Separate from
     * {@link #initDer()} so that a structure identical to the reference one reuses its layout without computing the
     * pairing again.
     */
    private void createSolverLayout() {
        if (entries == null || matrix != null || layout != null) {
            return; // model matrix filled directly, or built by a subclass
        }
        layout = JacobianSolverLayout.create(equationSystem, entries, matrixFactory);
        if (layout == null) {
            // the LU decomposition is done on the model matrix
            buildModelMatrix(entries);
        }
        // otherwise the model matrix is only needed by consumers of getMatrix(): built on demand, which saves building
        // and updating a second copy of the Jacobian in the usual case (Newton-Raphson only solves)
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

    /**
     * @return the matrix given to the LU decomposition: the solver matrix of the layout if any, else the model matrix
     */
    private Matrix getLuMatrix() {
        if (remapped != null) {
            return remapped.matrix();
        }
        return layout != null ? layout.getSolverMatrix() : matrix;
    }

    /**
     * Makes a structured decomposition of the reference structure factorize the matrix of the current structure: the
     * reference matrix itself, or the matrix of a structure with equations taking the place of others.
     */
    private void useLuMatrix() {
        if (lu instanceof StructuredLuDecomposition structuredLu && !structuredLu.useMatrix(getLuMatrix())) {
            // the reference matrix always fits, and a remapped matrix has been checked when created
            throw new IllegalStateException("Matrix outside the analysis of the reference structure");
        }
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
        referenceModelElementIndexes = null;
        referenceSolverLayout = null;
        referenceRemapped = null;
    }

    /**
     * What the LU decomposition needs after the matrix of a new structure has been initialized.
     */
    private enum MatrixInit {
        NEW_MATRIX, // a new matrix, decomposed at the next solve
        REFERENCE_MATRIX, // the reference matrix (identical structure), whose values have to be refilled and re-factorized
        MAPPED_REFERENCE_MATRIX, // the reference matrix, filled with the mapped structure, whose values have to be re-factorized
    }

    /**
     * @param recordedEntries the entries just recorded for a structure identical to the reference one, which have its
     *                        current values (kept if the model matrix of the reference structure has to be built on
     *                        demand), or null for a mapped structure
     */
    private void useReferenceAsCurrent(JacobianEntries recordedEntries) {
        matrix = referenceMatrix;
        lu = referenceLu;
        structure = referenceStructure;
        modelElementIndexes = referenceModelElementIndexes;
        layout = referenceSolverLayout;
        entries = matrix == null ? recordedEntries : null;
        referenceMatrix = null;
        referenceLu = null;
        referenceStructure = null;
        referenceModelElementIndexes = null;
        referenceSolverLayout = null;
        currentIsReference = true;
    }

    /**
     * Builds the matrix of the current structure, or reuses the reference one if the structure is identical to the
     * reference one or, when the structure is preserved, if it can be mapped onto it.
     */
    private MatrixInit initMatrix() {
        if (currentIsReference) {
            // keep the reference matrix and LU decomposition for a later reuse
            referenceMatrix = matrix;
            referenceLu = lu;
            referenceStructure = structure;
            referenceModelElementIndexes = modelElementIndexes;
            referenceSolverLayout = layout;
            lu = null;
            currentIsReference = false;
        } else {
            clearLu();
        }
        matrix = null;
        modelElementIndexes = null;
        entries = null;
        layout = null;
        mapped = false;
        mapping = null;
        layoutMismatch = null;
        remapped = null;

        // a reference chosen while the structure was invalid has to be the structure built now, not a mapped one
        unmappedStructureKeys = null;
        if (preserveStructure && referenceStructure != null && !nextStructureIsReference) {
            layoutMismatch = mapOntoReferenceLayout();
            if (layoutMismatch == null) {
                unmappedStructureKeys = null;
                return MatrixInit.MAPPED_REFERENCE_MATRIX;
            }
            LOGGER.debug("Jacobian matrix structure not mapped onto the reference one: {}", layoutMismatch);
        }

        structure = null; // left null by subclasses building their own matrix: no reuse for them
        initDer();
        boolean becomesReference = nextStructureIsReference;
        nextStructureIsReference = false;
        if (structure == null) {
            createSolverLayout();
            return MatrixInit.NEW_MATRIX;
        }
        if (preserveStructure) {
            // the keys of the failed mapping, if any, are those of this structure
            structure.keys = unmappedStructureKeys != null ? unmappedStructureKeys : computeStructureKeys(structure.rowCount, structure.columnCount);
        }
        unmappedStructureKeys = null;

        if (referenceStructure == null) {
            // no reference yet: the first structure built becomes the reference one
            createSolverLayout();
            currentIsReference = true;
            return MatrixInit.NEW_MATRIX;
        }

        boolean sameAsReference = structure.isSameAs(referenceStructure);
        if (sameAsReference && entries != null) {
            // the pairing of the same entries may differ (terms activity, model pairing depending on values): computed
            // again, the solver layout of the reference structure being reused only if it is the one of the pairing
            layout = JacobianSolverLayout.create(equationSystem, entries, matrixFactory, referenceSolverLayout);
            sameAsReference = layout == referenceSolverLayout;
            if (!sameAsReference && layout == null) {
                buildModelMatrix(entries);
            }
        }
        if (sameAsReference) {
            // the matrix just built (or the entries just recorded) is dropped, the element indexes (or entry numbers)
            // cached by the equations are valid for the reference matrix and solver layout (checked by the structure
            // comparison)
            useReferenceAsCurrent(entries);
            useLuMatrix();
            return MatrixInit.REFERENCE_MATRIX;
        }

        createSolverLayout();

        if (becomesReference) {
            // chosen by useCurrentStructureAsReference() while the structure was invalid
            releaseReference();
            currentIsReference = true;
        }
        return MatrixInit.NEW_MATRIX;
    }

    private static long equationKey(Enum<?> type, int elementNum, boolean inArray) {
        // an equation array and single equations could have the same type
        return ((long) (2 * type.ordinal() + (inArray ? 1 : 0)) << 32) | (elementNum & 0xFFFFFFFFL);
    }

    private static long variableKey(Enum<?> type, int elementNum) {
        return ((long) type.ordinal() << 32) | (elementNum & 0xFFFFFFFFL);
    }

    private long pairedVariableKey(E equationType, int elementNum) {
        V variableType = getPairedVariableType(equationType);
        return variableType != null ? variableKey(variableType, elementNum) : JacobianReferenceLayout.NO_KEY;
    }

    private long slotVariableKey(E equationType, int elementNum) {
        V variableType = getSlotVariableType(equationType);
        return variableType != null ? variableKey(variableType, elementNum) : JacobianReferenceLayout.NO_KEY;
    }

    /**
     * Type of the variable whose slot an equation of the given type and absent from the reference structure can take,
     * with the same element (see {@link StructuredLuDecomposition} and the equations in slots in this class): the
     * variable it determines, as for {@link #getPairedVariableType}, which it defaults to. Only used with a structured
     * decomposition.
     *
     * @return the variable type, or null if none
     */
    protected V getSlotVariableType(E equationType) {
        return getPairedVariableType(equationType);
    }

    /**
     * Type of the variable naturally paired with an equation of the given type and the same element when both are
     * removed from the structure: the variable the equation determines, such as the voltage angle for the active power
     * balance of a bus. Only a preference for the pairing of removed equations and variables when the structure is
     * preserved, which pairs them anyway when no natural pair exists. With natural pairing, the pairs of the solver
     * layout of the reference structure take precedence: this preference only applies to the equations it leaves
     * unpaired.
     *
     * @return the variable type, or null if none
     */
    protected V getPairedVariableType(E equationType) {
        return null;
    }

    private StructureKeys computeStructureKeys(int rowCount, int columnCount) {
        EquationSystemIndex<V, E> index = equationSystem.getIndex();
        StructureKeys keys = new StructureKeys(rowCount, columnCount);
        for (SingleEquation<V, E> eq : index.getSortedSingleEquationsToSolve()) {
            keys.columnKeys[eq.getColumn()] = equationKey(eq.getType(), eq.getElementNum(), false);
            keys.pairedRowKeys[eq.getColumn()] = pairedVariableKey(eq.getType(), eq.getElementNum());
            keys.slotRowKeys[eq.getColumn()] = slotVariableKey(eq.getType(), eq.getElementNum());
        }
        for (EquationArray<V, E> eqArray : index.getSortedEquationArraysToSolve()) {
            for (int elementNum = 0; elementNum < eqArray.getElementCount(); elementNum++) {
                if (eqArray.isElementActive(elementNum)) {
                    int column = eqArray.getElementNumToColumn(elementNum);
                    keys.columnKeys[column] = equationKey(eqArray.getType(), elementNum, true);
                    keys.pairedRowKeys[column] = pairedVariableKey(eqArray.getType(), elementNum);
                    keys.slotRowKeys[column] = slotVariableKey(eqArray.getType(), elementNum);
                }
            }
        }
        for (Variable<V> variable : index.getSortedVariablesToFind()) {
            keys.rowKeys[variable.getRow()] = variableKey(variable.getType(), variable.getElementNum());
        }
        return keys;
    }

    /**
     * Maps the current structure onto the layout of the reference structure: each equation and variable takes the
     * column and row it has in the reference structure, dead columns and rows are paired, and the reference matrix is
     * filled with the derivatives of the current structure (the equations caching their element in the reference
     * matrix) and the unit pivots of the pairs. All the other elements of the reference matrix are zero, in particular
     * the other elements of dead columns (no equation is mapped onto them) and of dead rows (no derivative with
     * respect to a variable out of the structure). The structure of the reference matrix never changes, which a sparse
     * LU decomposition requires to reuse its symbolic analysis.
     *
     * @return null if the current structure is mapped onto the reference one, which then becomes the current one,
     * otherwise the reason why it cannot be, the reference being kept
     */
    private LayoutMismatch mapOntoReferenceLayout() {
        EquationSystemIndex<V, E> index = equationSystem.getIndex();
        int rowCount = index.getRowCount();
        int columnCount = index.getColumnCount();
        if (rowCount != columnCount || referenceStructure.rowCount != referenceStructure.columnCount) {
            return LayoutMismatch.NOT_SQUARE;
        }
        JacobianReferenceLayout referenceLayout = getReferenceLayout();
        int size = referenceLayout.getSize();
        StructureKeys keys = computeStructureKeys(rowCount, columnCount);
        unmappedStructureKeys = keys; // dropped by initMatrix if the structure is mapped
        boolean structuredLu = referenceLu instanceof StructuredLuDecomposition;

        // equations and variables keep the column and row they have in the reference structure
        boolean identity = columnCount == size;
        int[] columnMap = new int[columnCount];
        boolean[] liveColumns = new boolean[size];
        int newcomerCount = 0;
        for (int column = 0; column < columnCount; column++) {
            int physicalColumn = referenceLayout.getColumn(keys.columnKeys[column]);
            if (physicalColumn == -1) {
                if (!structuredLu) {
                    return LayoutMismatch.EQUATION_ADDED;
                }
                newcomerCount++; // given a slot below, once the live columns and rows are known
            } else {
                liveColumns[physicalColumn] = true;
            }
            columnMap[column] = physicalColumn;
            identity &= physicalColumn == column;
        }
        int[] rowMap = new int[rowCount];
        boolean[] liveRows = new boolean[size];
        for (int row = 0; row < rowCount; row++) {
            int physicalRow = referenceLayout.getRow(keys.rowKeys[row]);
            if (physicalRow == -1) {
                return LayoutMismatch.VARIABLE_ADDED;
            }
            rowMap[row] = physicalRow;
            liveRows[physicalRow] = true;
            identity &= physicalRow == row;
        }
        int[] aliasedColumns = new int[newcomerCount];
        if (newcomerCount > 0) {
            LayoutMismatch aliasMismatch = aliasNewcomers(referenceLayout, keys, columnMap, liveColumns, liveRows, aliasedColumns);
            if (aliasMismatch != null) {
                return aliasMismatch;
            }
        }

        // pairing of dead columns and dead rows (as many of each, both structures being square)
        int deadCount = size - columnCount;
        if (deadCount == 0 && newcomerCount == 0 && referenceSolverLayout != null) {
            return LayoutMismatch.SAME_ITEMS_AS_PAIRED_REFERENCE;
        }
        int[] deadColumns = new int[deadCount];
        int[] deadRows = new int[deadCount];
        int[] deadRowPositions = new int[size];
        int deadColumnCount = 0;
        int deadRowCount = 0;
        for (int i = 0; i < size; i++) {
            if (!liveColumns[i]) {
                deadColumns[deadColumnCount++] = i;
            }
            deadRowPositions[i] = liveRows[i] ? -1 : deadRowCount;
            if (!liveRows[i]) {
                deadRows[deadRowCount++] = i;
            }
        }
        int[] pairedDeadRows = new int[deadCount];
        int[] pairElementIndexes = referenceLayout.pairDeadSlots(deadColumns, deadRowPositions, deadRowCount, pairedDeadRows);
        if (pairElementIndexes == null) {
            return LayoutMismatch.UNPAIRABLE;
        }

        if (newcomerCount == 0 && fillReferenceMatrix(referenceLayout, columnMap, rowMap)) {
            useReferenceAsCurrent(null);
            useLuMatrix();
            mapped = true;
            if (!identity) {
                mapping = new LayoutMapping(size, columnMap, rowMap, deadColumns, deadRows, pairElementIndexes);
                mapping.addUnitPivots(getLuMatrix());
            }
            return null;
        }
        // the element indexes cached by the equations are not valid: they are all set again by the new matrix
        if (!structuredLu) {
            return LayoutMismatch.ELEMENT_OUTSIDE_REFERENCE;
        }
        int[] deadPairRows = new int[deadCount];
        for (int k = 0; k < deadCount; k++) {
            deadPairRows[k] = deadRows[pairedDeadRows[k]];
        }
        return remapOntoReferenceAnalysis(size, columnMap, rowMap, aliasedColumns, deadColumns, deadRows, deadPairRows);
    }

    /**
     * Gives each equation absent from the reference structure (column mapped to -1) the slot of the reference
     * equation naturally paired with the same variable, if that slot is free: its equation not in the current
     * structure, and no other equation taking it. The variable of the slot must be in the current structure.
     *
     * @param aliasedColumns receives the physical column of each equation given a slot
     * @return null if every such equation has a slot, otherwise why not
     */
    private LayoutMismatch aliasNewcomers(JacobianReferenceLayout referenceLayout, StructureKeys keys, int[] columnMap, boolean[] liveColumns,
                                          boolean[] liveRows, int[] aliasedColumns) {
        int aliasCount = 0;
        for (int column = 0; column < columnMap.length; column++) {
            if (columnMap[column] != -1) {
                continue;
            }
            long slotVariableKey = keys.slotRowKeys[column];
            int slot = referenceLayout.getSlotColumn(slotVariableKey);
            if (slot == -1) {
                return LayoutMismatch.EQUATION_ADDED;
            }
            if (liveColumns[slot]) {
                return LayoutMismatch.SLOT_CONFLICT;
            }
            if (!liveRows[slot]) {
                // a slot is paired on the diagonal: its row is the one of its variable
                return LayoutMismatch.SLOT_VARIABLE_REMOVED;
            }
            liveColumns[slot] = true;
            columnMap[column] = slot;
            aliasedColumns[aliasCount++] = slot;
        }
        return null;
    }

    /**
     * Builds the matrix of the current structure in the physical numbering of the reference structure, with its own
     * pattern (the derivatives of the current structure and the unit pivots of the dead slots), and makes the
     * structured decomposition of the reference structure factorize it without a new symbolic analysis. The
     * equations keep the number of each of their derivatives, mapped to its element of the new matrix.
     *
     * @param deadPairRows the physical row paired with each dead column
     * @return null if done, the current structure then being mapped onto the reference one, otherwise why not, the
     * reference being kept
     */
    private LayoutMismatch remapOntoReferenceAnalysis(int size, int[] columnMap, int[] rowMap, int[] aliasedColumns, int[] deadColumns,
                                                      int[] deadRows, int[] deadPairRows) {
        Matrix referenceLuMatrix = referenceSolverLayout != null ? referenceSolverLayout.getSolverMatrix() : referenceMatrix;
        if (!(matrixFactory instanceof BlockLuMatrixFactory blockLuMatrixFactory) || !(referenceLuMatrix instanceof BlockLuMatrix referenceBlockLuMatrix)
                || referenceBlockLuMatrix.getBlockStructure() == null) {
            return LayoutMismatch.ELEMENT_OUTSIDE_REFERENCE;
        }
        if (referenceRemapped != null && remapInsideReferencePattern) {
            LayoutMismatch mismatch = remapInsideReferenceRemapped(size, columnMap, rowMap, aliasedColumns, deadColumns, deadRows, deadPairRows);
            if (mismatch != LayoutMismatch.ELEMENT_OUTSIDE_REFERENCE) {
                return mismatch;
            }
        }
        // physical (row, column, value) of each derivative, in emission order, then the unit pivots of the dead pairs
        PhysicalEntries recorder = new PhysicalEntries(size, lastEntryCount + deadColumns.length);
        for (SingleEquation<V, E> eq : equationSystem.getIndex().getSortedSingleEquationsToSolve()) {
            int physicalColumn = columnMap[eq.getColumn()];
            eq.der((variable, value, matrixElementIndex) -> recorder.add(rowMap[variable.getRow()], physicalColumn, value));
        }
        for (EquationArray<V, E> eqArray : equationSystem.getIndex().getSortedEquationArraysToSolve()) {
            eqArray.der((column, row, value, matrixElementIndex) -> recorder.add(rowMap[row], columnMap[column], value));
        }
        int derivativeCount = recorder.count;
        for (int k = 0; k < deadColumns.length; k++) {
            recorder.add(deadPairRows[k], deadColumns[k], 1);
        }
        int[] elementIndexes = recorder.sort();
        // a column taking a slot must have a derivative with respect to the variable of the slot: its pivot, on the
        // diagonal of the physical numbering (slots are pairs of the reference structure on the diagonal)
        for (int slot : aliasedColumns) {
            if (!recorder.hasEntry(slot, slot)) {
                return LayoutMismatch.OUTSIDE_ANALYSIS;
            }
        }
        int entryCount = recorder.columnStart[size];
        int[] referencePositions = referenceRemapped != null ? recorder.locateIn(referenceRemapped.columnStart(), referenceRemapped.rows()) : null;
        RemappedMatrix newRemapped;
        if (referencePositions != null) {
            // inside the pattern of the remapped matrix of the reference factorization (e.g. the base state restored
            // after a contingency, or with a lost bus): that matrix is reused, the other entries being zero, so that
            // the factorization can be relative to the reference. The derivatives may be numbered differently (the
            // order of the equations in the index may have changed)
            for (int k = 0; k < elementIndexes.length; k++) {
                elementIndexes[k] = referencePositions[elementIndexes[k]];
            }
            newRemapped = new RemappedMatrix(referenceRemapped.matrix(), referenceRemapped.columnStart(), referenceRemapped.rows(), elementIndexes);
            Matrix m = newRemapped.matrix();
            m.reset();
            for (int e = 0; e < entryCount; e++) {
                m.addAtIndex(referencePositions[e], recorder.sortedValues[e]);
            }
        } else {
            BlockLuMatrix newMatrix = blockLuMatrixFactory.create(recorder.columnStart, recorder.sortedRows, recorder.sortedValues,
                    referenceBlockLuMatrix.getBlockStructure());
            newRemapped = new RemappedMatrix(newMatrix, recorder.columnStart, Arrays.copyOf(recorder.sortedRows, entryCount), elementIndexes);
        }
        if (!((StructuredLuDecomposition) referenceLu).useMatrix(newRemapped.matrix())) {
            return LayoutMismatch.OUTSIDE_ANALYSIS;
        }
        useReferenceAsCurrent(null);
        mapped = true;
        remapped = newRemapped;
        mapping = new LayoutMapping(size, columnMap, rowMap, deadColumns, deadRows, Arrays.copyOfRange(elementIndexes, derivativeCount, recorder.count));
        return null;
    }

    /**
     * Same as {@link #remapOntoReferenceAnalysis} when every derivative and dead pivot is an entry of the remapped matrix
     * of the reference factorization (the base state restored after a contingency, buses lost), the common case: each
     * one is located directly in the pattern of that matrix, in a single pass, without recording and sorting the
     * entries (which cost about half of the remapping). The matrix gets the same values bitwise: entries at the same
     * position are summed in the same (emission) order.
     *
     * @return null if done, {@link LayoutMismatch#ELEMENT_OUTSIDE_REFERENCE} if an entry is outside that pattern
     * (nothing changed then, except the derivative numbers that the equations cache, which the general path numbers
     * again), otherwise why the structure is not mapped
     */
    private LayoutMismatch remapInsideReferenceRemapped(int size, int[] columnMap, int[] rowMap, int[] aliasedColumns, int[] deadColumns,
                                                        int[] deadRows, int[] deadPairRows) {
        ReferencePatternEntries entries = new ReferencePatternEntries(referenceRemapped.columnStart(), referenceRemapped.rows(),
                lastEntryCount + deadColumns.length);
        for (SingleEquation<V, E> eq : equationSystem.getIndex().getSortedSingleEquationsToSolve()) {
            int physicalColumn = columnMap[eq.getColumn()];
            eq.der((variable, value, matrixElementIndex) -> entries.add(rowMap[variable.getRow()], physicalColumn, value));
        }
        for (EquationArray<V, E> eqArray : equationSystem.getIndex().getSortedEquationArraysToSolve()) {
            eqArray.der((column, row, value, matrixElementIndex) -> entries.add(rowMap[row], columnMap[column], value));
        }
        int derivativeCount = entries.count;
        for (int k = 0; k < deadColumns.length; k++) {
            entries.add(deadPairRows[k], deadColumns[k], 1);
        }
        if (entries.outside) {
            return LayoutMismatch.ELEMENT_OUTSIDE_REFERENCE;
        }
        // as in the general path: a column taking a slot must have its pivot on the diagonal
        for (int slot : aliasedColumns) {
            if (!entries.hasEntry(slot, slot)) {
                return LayoutMismatch.OUTSIDE_ANALYSIS;
            }
        }
        int[] elementIndexes = Arrays.copyOf(entries.positions, entries.count);
        RemappedMatrix newRemapped = new RemappedMatrix(referenceRemapped.matrix(), referenceRemapped.columnStart(), referenceRemapped.rows(),
                elementIndexes);
        Matrix m = newRemapped.matrix();
        m.reset();
        for (int k = 0; k < entries.count; k++) {
            m.addAtIndex(elementIndexes[k], entries.values[k]);
        }
        if (!((StructuredLuDecomposition) referenceLu).useMatrix(m)) {
            return LayoutMismatch.OUTSIDE_ANALYSIS;
        }
        useReferenceAsCurrent(null);
        mapped = true;
        remapped = newRemapped;
        mapping = new LayoutMapping(size, columnMap, rowMap, deadColumns, deadRows, Arrays.copyOfRange(elementIndexes, derivativeCount, entries.count));
        remapsInsideReferencePattern++;
        return null;
    }

    /**
     * Entries of a matrix (e.g. the derivatives of the equations) located, as they are added, in a given pattern
     * (compressed sparse columns, rows sorted in each column), with their values in the order they are added.
     */
    private static final class ReferencePatternEntries {

        private final int[] columnStart;

        private final int[] rows;

        private int[] positions;

        private double[] values;

        private int count;

        private final boolean[] present;

        private boolean outside;

        private ReferencePatternEntries(int[] columnStart, int[] rows, int estimatedCount) {
            this.columnStart = columnStart;
            this.rows = rows;
            int capacity = Math.max(estimatedCount, 16);
            positions = new int[capacity];
            values = new double[capacity];
            present = new boolean[columnStart[columnStart.length - 1]];
        }

        /**
         * @return the number of the entry (meaningless once an entry is outside the pattern)
         */
        private int add(int row, int column, double value) {
            int position = Arrays.binarySearch(rows, columnStart[column], columnStart[column + 1], row);
            if (position < 0) {
                outside = true;
                return -1;
            }
            if (count == positions.length) {
                positions = Arrays.copyOf(positions, 2 * count);
                values = Arrays.copyOf(values, 2 * count);
            }
            positions[count] = position;
            values[count] = value;
            present[position] = true;
            return count++;
        }

        /**
         * @return true if an entry has been added at (row, column)
         */
        private boolean hasEntry(int row, int column) {
            int position = Arrays.binarySearch(rows, columnStart[column], columnStart[column + 1], row);
            return position >= 0 && present[position];
        }
    }

    /**
     * Entries of a matrix recorded in any order (e.g. the derivatives of the equations), then sorted into compressed
     * sparse columns, rows sorted in each column and repeated entries merged, as {@link Matrix#addAndGetIndex} would
     * give in column order.
     */
    private static final class PhysicalEntries {

        private final int size;

        private int[] rows;

        private int[] columns;

        private double[] values;

        private int count;

        private int[] columnStart;

        private int[] sortedRows;

        private double[] sortedValues;

        private PhysicalEntries(int size, int estimatedCount) {
            this.size = size;
            int capacity = Math.max(estimatedCount, 16);
            rows = new int[capacity];
            columns = new int[capacity];
            values = new double[capacity];
        }

        /**
         * @return the number of the entry
         */
        private int add(int row, int column, double value) {
            if (count == rows.length) {
                rows = Arrays.copyOf(rows, 2 * count);
                columns = Arrays.copyOf(columns, 2 * count);
                values = Arrays.copyOf(values, 2 * count);
            }
            rows[count] = row;
            columns[count] = column;
            values[count] = value;
            return count++;
        }

        /**
         * Sorts the entries by column (counting sort), then by row (stable insertion sort: rows are mostly sorted in
         * emission order), and merges repeated (row, column) entries.
         *
         * @return the element index of each entry number in the sorted arrays
         */
        private int[] sort() {
            int[] start = new int[size + 1];
            for (int k = 0; k < count; k++) {
                start[columns[k] + 1]++;
            }
            for (int column = 0; column < size; column++) {
                start[column + 1] += start[column];
            }
            int[] order = new int[count];
            int[] next = Arrays.copyOf(start, size);
            for (int k = 0; k < count; k++) {
                int column = columns[k];
                int i = next[column]++;
                while (i > start[column] && rows[order[i - 1]] > rows[k]) {
                    order[i] = order[i - 1];
                    i--;
                }
                order[i] = k;
            }
            int[] elementIndexes = new int[count];
            columnStart = new int[size + 1];
            sortedRows = new int[count];
            sortedValues = new double[count];
            int sortedCount = 0;
            for (int column = 0; column < size; column++) {
                columnStart[column] = sortedCount;
                for (int i = start[column]; i < start[column + 1]; i++) {
                    int k = order[i];
                    if (sortedCount > columnStart[column] && sortedRows[sortedCount - 1] == rows[k]) {
                        sortedValues[sortedCount - 1] += values[k];
                    } else {
                        sortedRows[sortedCount] = rows[k];
                        sortedValues[sortedCount++] = values[k];
                    }
                    elementIndexes[k] = sortedCount - 1;
                }
            }
            columnStart[size] = sortedCount;
            return elementIndexes;
        }

        /**
         * @return the position of each sorted entry in a pattern of the same order (compressed sparse columns, rows
         * sorted in each column), or null if an entry is not in it
         */
        private int[] locateIn(int[] otherColumnStart, int[] otherRows) {
            int[] positions = new int[columnStart[size]];
            for (int column = 0; column < size; column++) {
                for (int e = columnStart[column]; e < columnStart[column + 1]; e++) {
                    int position = Arrays.binarySearch(otherRows, otherColumnStart[column], otherColumnStart[column + 1], sortedRows[e]);
                    if (position < 0) {
                        return null;
                    }
                    positions[e] = position;
                }
            }
            return positions;
        }

        /**
         * @return true if the sorted entries have an entry at (row, column)
         */
        private boolean hasEntry(int row, int column) {
            return Arrays.binarySearch(sortedRows, columnStart[column], columnStart[column + 1], row) >= 0;
        }
    }

    /**
     * Layout of the reference structure, built at its first use, in the numbering of the matrix given to its LU
     * decomposition: with a solver layout, the columns, rows and element indexes are the ones of its solver matrix,
     * and the dead columns of a mapped structure are preferably paired on its diagonal (the pairs of the reference
     * structure, see {@link JacobianReferenceLayout#pairDeadSlots}).
     */
    private JacobianReferenceLayout getReferenceLayout() {
        MatrixStructure s = referenceStructure;
        if (s.layout == null) {
            s.layout = createReferenceLayout(s, referenceSolverLayout, referenceModelElementIndexes);
        }
        return s.layout;
    }

    private static JacobianReferenceLayout createReferenceLayout(MatrixStructure s, JacobianSolverLayout solverLayout, int[] modelElementIndexes) {
        StructureKeys keys = s.keys;
        int elementCount = s.elementIndexes.size();
        if (solverLayout == null) {
            if (!s.entryIndexes) {
                // the model matrix has been filled directly: the recorded element indexes are its own
                return new JacobianReferenceLayout(s.columnCount, keys.columnKeys, keys.pairedRowKeys, keys.rowKeys, s.rows, s.columns, s.elementIndexes);
            }
            // entries recorded, but the model matrix decomposed: element indexes of the model matrix
            TIntArrayList indexes = new TIntArrayList(elementCount);
            for (int k = 0; k < elementCount; k++) {
                indexes.add(modelElementIndexes[s.elementIndexes.getQuick(k)]);
            }
            return new JacobianReferenceLayout(s.columnCount, keys.columnKeys, keys.pairedRowKeys, keys.rowKeys, s.rows, s.columns, indexes);
        }

        // keys, rows, columns and element indexes in the solver numbering
        int size = s.columnCount;
        int[] columnPositions = solverLayout.getColumnPositions();
        int[] rowPositions = solverLayout.getRowPositions();
        long[] columnKeys = new long[size];
        long[] rowKeys = new long[size];
        long[] pairedRowKeys = new long[size];
        for (int row = 0; row < size; row++) {
            rowKeys[rowPositions[row]] = keys.rowKeys[row];
        }
        int pairCount = solverLayout.getPairCount();
        for (int column = 0; column < size; column++) {
            int position = columnPositions[column];
            columnKeys[position] = keys.columnKeys[column];
            // the pairs take the first positions, each one on the diagonal
            pairedRowKeys[position] = position < pairCount ? rowKeys[position] : keys.pairedRowKeys[column];
        }
        TIntArrayList rows = new TIntArrayList(elementCount);
        TIntArrayList columns = new TIntArrayList(elementCount);
        TIntArrayList indexes = new TIntArrayList(elementCount);
        for (int k = 0; k < elementCount; k++) {
            rows.add(rowPositions[s.rows.getQuick(k)]);
            columns.add(columnPositions[s.columns.getQuick(k)]);
            indexes.add(solverLayout.getSolverElementIndex(s.elementIndexes.getQuick(k)));
        }
        return new JacobianReferenceLayout(size, columnKeys, pairedRowKeys, rowKeys, rows, columns, indexes);
    }

    /**
     * Fills the reference matrix with the derivatives of the current structure, each one at its element of the
     * reference structure, which the equations cache as their matrix element index. A single pass over the
     * derivatives, which both checks that the structure fits in the reference one and gives the values.
     *
     * @return false if a derivative is not an element of the reference structure
     */
    private boolean fillReferenceMatrix(JacobianReferenceLayout referenceLayout, int[] columnMap, int[] rowMap) {
        Matrix m = referenceSolverLayout != null ? referenceSolverLayout.getSolverMatrix() : referenceMatrix;
        m.reset();
        boolean[] inReference = {true};
        for (SingleEquation<V, E> eq : equationSystem.getIndex().getSortedSingleEquationsToSolve()) {
            int physicalColumn = columnMap[eq.getColumn()];
            eq.der((variable, value, matrixElementIndex) -> {
                int elementIndex = referenceLayout.findElementIndex(rowMap[variable.getRow()], physicalColumn);
                if (elementIndex != -1) {
                    m.addAtIndex(elementIndex, value);
                } else {
                    inReference[0] = false;
                }
                return elementIndex;
            });
        }
        for (EquationArray<V, E> eqArray : equationSystem.getIndex().getSortedEquationArraysToSolve()) {
            eqArray.der((column, row, value, matrixElementIndex) -> {
                int elementIndex = referenceLayout.findElementIndex(rowMap[row], columnMap[column]);
                if (elementIndex != -1) {
                    m.addAtIndex(elementIndex, value);
                } else {
                    inReference[0] = false;
                }
                return elementIndex;
            });
        }
        return inReference[0];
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
     * <p>
     * When the structure is preserved and the current structure is mapped onto the reference one, the matrix of the
     * current structure itself is built at once and becomes the reference one (the mapped reference matrix and LU
     * decomposition being released), at the cost of one full LU decomposition at the next solve: the structures
     * restored later are then solved without mapping, and the structures mapped onto the reference one only depend
     * on the state chosen, not on the structures that preceded it. With a decomposition implementing
     * {@link StructuredLuDecomposition}, the mapped structure is kept instead (no new symbolic analysis): the reference
     * structure stays the one already built, which depends only on the equation system it was built from, not on the
     * structures that followed it, so that mapped structures only depend on the state chosen too.
     * <p>
     * With a {@link StructuredLuDecomposition}, the current values are also factorized as the reference of the
     * factorizations after a change of values and zeros (contingencies), which are then partial: now if the structure
     * has not changed (the derivatives being evaluated if needed), otherwise at the next update.
     */
    public void useCurrentStructureAsReference() {
        if (status == Status.STRUCTURE_INVALID) {
            // also when nothing has been built yet, the first structure built being the reference one anyway
            nextStructureIsReference = true;
        } else if (mapping != null && !(lu instanceof StructuredLuDecomposition)) {
            // the structure has not changed since it was mapped: the state vector has its size, so that the
            // derivatives can be evaluated now, and the matrix built has the current values
            clearLu(); // the LU decomposition of the mapped reference matrix
            mapped = false;
            mapping = null;
            initDer();
            createSolverLayout();
            structure.keys = computeStructureKeys(structure.rowCount, structure.columnCount);
            status = Status.VALID;
        } else if (!currentIsReference && structure != null) {
            releaseReference();
            currentIsReference = true;
        }
        captureReferenceFactorization();
    }

    /**
     * With a {@link StructuredLuDecomposition}, factorizes the current values as the reference of the factorizations
     * after a change of values and zeros (contingencies), which are then partial: the
     * derivatives are evaluated and factorized now if the structure has not changed, otherwise at the next update.
     * Other decompositions are not affected.
     */
    private void captureReferenceFactorization() {
        if (status == Status.STRUCTURE_INVALID || lu == null) {
            // the decomposition of the next structure built (or of the current one, not decomposed yet)
            referenceFactorizationPending = true;
            return;
        }
        if (lu instanceof StructuredLuDecomposition structuredLu) {
            if (status != Status.VALID) {
                updateDer();
            }
            try {
                factorizeReference(structuredLu);
            } catch (MatrixException e) {
                // no reference: the next update factorizes the values again, and reports the failure if it persists
                LOGGER.debug("Reference factorization failed: {}", e.getMessage());
            }
        }
    }

    private void factorizeReference(StructuredLuDecomposition structuredLu) {
        referenceFactorizationPending = false;
        referenceRemapped = null;
        try {
            structuredLu.factorizeReference();
        } catch (MatrixException e) {
            // no valid factorization: the next update factorizes the values again
            status = Status.VALUES_INVALID;
            throw e;
        }
        status = Status.VALID;
        referenceRemapped = remapped;
    }

    protected void updateDer() {
        Stopwatch stopwatch = Stopwatch.createStarted();

        if (mapped) {
            // the equations keep the element indexes of the matrix of the reference structure, filled directly
            Matrix m = getLuMatrix();
            m.reset();
            if (remapped != null) {
                int[] elementIndexes = remapped.elementIndexes();
                forEachDerivative((derivative, value) -> m.addAtIndex(elementIndexes[derivative], value));
            } else {
                forEachDerivative(m::addAtIndex);
            }
            if (mapping != null) {
                mapping.addUnitPivots(m);
            }
        } else {
            if (matrix != null) {
                matrix.reset();
            }
            if (layout != null) {
                layout.getSolverMatrix().reset();
            }
            forEachDerivative(this::updateEntry);
        }

        LOGGER.debug(PERFORMANCE_MARKER, "Jacobian matrix values updated in {} us", stopwatch.elapsed(TimeUnit.MICROSECONDS));
    }

    /**
     * Consumer of the value of a derivative and of the matrix element index kept by its equation.
     */
    @FunctionalInterface
    private interface DerivativeConsumer {
        void accept(int matrixElementIndex, double value);
    }

    private void forEachDerivative(DerivativeConsumer consumer) {
        for (SingleEquation<V, E> eq : equationSystem.getIndex().getSortedSingleEquationsToSolve()) {
            eq.der((variable, value, matrixElementIndex) -> {
                consumer.accept(matrixElementIndex, value);
                return matrixElementIndex; // don't change element index
            });
        }
        for (var eq : equationSystem.getIndex().getSortedEquationArraysToSolve()) {
            eq.der((column, row, value, matrixElementIndex) -> {
                consumer.accept(matrixElementIndex, value);
                return matrixElementIndex; // don't change element index
            });
        }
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
                    // when the reference matrix is reused, never update(true): pivots chosen for other values (and for
                    // another structure when mapped) must not be reused. On failure, the status stays invalid and the
                    // next update goes through this path again
                    MatrixInit matrixInit = initMatrix();
                    if (matrixInit == MatrixInit.REFERENCE_MATRIX) {
                        updateValues(false);
                    } else if (matrixInit == MatrixInit.MAPPED_REFERENCE_MATRIX) {
                        updateLu(false);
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

    /**
     * Get the Jacobian matrix in model numbering (columns are equations, rows are variables). With a solver layout,
     * it is built at the first call after a structure change, and then kept up to date with the values.
     *
     * @throws IllegalStateException if the structure is preserved and the current structure is mapped onto the
     * reference one with another numbering: the matrix is then the one of the reference structure, or, with a
     * {@link StructuredLuDecomposition}, a matrix in the numbering of the reference structure
     */
    public Matrix getMatrix() {
        update();
        if (mapped) {
            if (mapping != null) {
                throw new IllegalStateException("The Jacobian matrix of the current structure is mapped onto the one of the reference structure");
            }
            // mapped with the same numbering: the matrix of the reference structure is the one of the current structure
            return getLuMatrix();
        }
        if (matrix == null) {
            buildModelMatrix(entries);
        }
        return matrix;
    }

    /**
     * @return the layout of the matrix given to the LU decomposition, or null if it is {@link #getMatrix()} itself or
     * if the current structure is mapped onto the reference one
     */
    JacobianSolverLayout getSolverLayout() {
        update();
        return mapped ? null : layout;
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
        Matrix m = getLuMatrix();
        if (lu == null) {
            Stopwatch stopwatch = Stopwatch.createStarted();

            lu = m.decomposeLU();

            LOGGER.debug(PERFORMANCE_MARKER, "LU decomposition done in {} us", stopwatch.elapsed(TimeUnit.MICROSECONDS));
        }
        if (referenceFactorizationPending && lu instanceof StructuredLuDecomposition structuredLu) {
            // asked for while the structure was invalid: the values just factorized become the reference (a failure is
            // reported as by any factorization)
            factorizeReference(structuredLu);
        }
        return lu;
    }

    /** Requires a square equation system. */
    public void solve(double[] b) {
        LUDecomposition decomposition = getLUDecomposition();
        if (mapping != null) {
            solveMapped(decomposition, b, false);
        } else if (layout != null && !mapped) {
            layout.solve(decomposition, b);
        } else {
            decomposition.solve(b);
        }
    }

    /** Requires a square equation system. */
    public void solveTransposed(double[] b) {
        LUDecomposition decomposition = getLUDecomposition();
        if (mapping != null) {
            solveMapped(decomposition, b, true);
        } else if (layout != null && !mapped) {
            layout.solveTransposed(decomposition, b);
        } else {
            decomposition.solveTransposed(b);
        }
    }

    /** Requires a square equation system. */
    public void solve(DenseMatrix b) {
        LUDecomposition decomposition = getLUDecomposition();
        if (decomposition instanceof StructuredLuDecomposition structuredLu && b instanceof BufferedDenseMatrix bufferedB) {
            solveBuffered(structuredLu, bufferedB, false);
        } else if (mapping != null) {
            solveMapped(decomposition, b, false);
        } else if (layout != null && !mapped) {
            layout.solve(decomposition, b);
        } else {
            decomposition.solve(b);
        }
    }

    /** Requires a square equation system. */
    public void solveTransposed(DenseMatrix b) {
        LUDecomposition decomposition = getLUDecomposition();
        if (decomposition instanceof StructuredLuDecomposition structuredLu && b instanceof BufferedDenseMatrix bufferedB) {
            solveBuffered(structuredLu, bufferedB, true);
        } else if (mapping != null) {
            solveMapped(decomposition, b, true);
        } else if (layout != null && !mapped) {
            layout.solveTransposed(decomposition, b);
        } else {
            decomposition.solveTransposed(b);
        }
    }

    /**
     * Whether {@link #solveTransposedSelected} is available: the LU decomposition of the current structure supports
     * sparse right-hand sides with selected outputs ({@link StructuredLuDecomposition}). Requires a square equation
     * system; updates the decomposition if needed, as a solve would.
     */
    public boolean supportsSelectedSolves() {
        return getLUDecomposition() instanceof StructuredLuDecomposition;
    }

    /**
     * Solves {@code A^T X = B} (the system of {@link #solveTransposed(DenseMatrix)}) for sparse right-hand sides indexed
     * by equation column and returns the requested rows (variables) of the solutions only:
     * only the parts of the factors on the paths from the non-zeros and from the requested rows are used. The returned
     * values are bitwise those of {@link #solveTransposed(DenseMatrix)}.
     *
     * @param rhsStart start of each right-hand side in {@code rhsIndex} and {@code rhsValue} ({@code rhsColumns + 1}
     *                 values)
     * @param rhsIndex equation columns of the non-zeros (duplicates are summed)
     * @param rhsValue values of the non-zeros
     * @param rhsColumns number of right-hand sides
     * @param outRows variable rows to return
     * @param outCount number of rows to return
     * @param out receives row {@code outRows[k]} of solution {@code r} at {@code out[r * outCount + k]}
     * @throws IllegalStateException if the decomposition does not support it (see {@link #supportsSelectedSolves()})
     * @throws IllegalArgumentException if an index is out of range, a count is negative or an array is shorter than its
     *                                  count requires
     */
    public void solveTransposedSelected(int[] rhsStart, int[] rhsIndex, double[] rhsValue, int rhsColumns, int[] outRows, int outCount, double[] out) {
        if (!(getLUDecomposition() instanceof StructuredLuDecomposition decomposition)) {
            throw new IllegalStateException("The LU decomposition does not support selected solves");
        }
        checkSelectedSolveArguments(rhsStart, rhsIndex, rhsValue, rhsColumns, outRows, outCount, out);
        int[] columnPositions;
        int[] rowPositions;
        if (mapping != null) {
            columnPositions = mapping.columnMap;
            rowPositions = mapping.rowMap;
        } else if (layout != null && !mapped) {
            columnPositions = layout.getColumnPositions();
            rowPositions = layout.getRowPositionsOrNull();
        } else {
            columnPositions = null;
            rowPositions = null;
        }
        int n = equationSystem.getIndex().getColumnCount();
        int nonZeroCount = rhsColumns > 0 ? rhsStart[rhsColumns] : 0;
        int[] physicalRhsIndex = new int[nonZeroCount];
        for (int q = 0; q < nonZeroCount; q++) {
            physicalRhsIndex[q] = position(rhsIndex[q], columnPositions, n);
        }
        int[] physicalOutIndex = new int[outCount];
        for (int k = 0; k < outCount; k++) {
            physicalOutIndex[k] = position(outRows[k], rowPositions, n);
        }
        decomposition.solveSparse(rhsStart, physicalRhsIndex, rhsValue, rhsColumns, physicalOutIndex, outCount, out, true);
    }

    /** Checks the counts and array lengths of {@link #solveTransposedSelected} (the indexes are checked when mapped). */
    private static void checkSelectedSolveArguments(int[] rhsStart, int[] rhsIndex, double[] rhsValue, int rhsColumns, int[] outRows, int outCount,
                                                    double[] out) {
        if (rhsColumns < 0 || outCount < 0) {
            throw new IllegalArgumentException("Negative count: " + rhsColumns + " right-hand sides, " + outCount + " rows");
        }
        if (rhsColumns > 0 && rhsStart.length < rhsColumns + 1) {
            throw new IllegalArgumentException("Right-hand side start array too short: " + rhsStart.length + " < " + (rhsColumns + 1));
        }
        int nonZeroCount = rhsColumns > 0 ? rhsStart[rhsColumns] : 0;
        if (nonZeroCount < 0 || rhsIndex.length < nonZeroCount || rhsValue.length < nonZeroCount) {
            throw new IllegalArgumentException("Right-hand side arrays too short for " + nonZeroCount + " non-zeros");
        }
        if (outRows.length < outCount) {
            throw new IllegalArgumentException("Row array too short: " + outRows.length + " < " + outCount);
        }
        if (out.length < (long) rhsColumns * outCount) {
            throw new IllegalArgumentException("Output array too short: " + out.length + " < " + (long) rhsColumns * outCount);
        }
    }

    private static int position(int index, int[] positions, int n) {
        if (index < 0 || index >= n) {
            throw new IllegalArgumentException("Index out of range: " + index);
        }
        return positions != null ? positions[index] : index;
    }

    // The matrix is J^T (rows are variables, columns are equations): a transposed solve takes a right-hand side indexed
    // by equations and gives a solution indexed by variables, a solve the other way around.

    private static void checkRightHandSideSize(int size, int expectedSize) {
        if (size != expectedSize) {
            throw new IllegalArgumentException("Incorrect right-hand side size: " + size + ", expected " + expectedSize);
        }
    }

    /**
     * Solves with the mapped physical matrix: the right-hand side is copied to its physical slots, with zeros in the
     * dead ones, and the solution is copied from its physical slots, the dead ones being ignored. Any finite value in
     * dead slots would give the same solution in the live ones; zeros give zero dead solutions and avoid propagating
     * stale non-finite values (0 * NaN is not 0).
     */
    private void solveMapped(LUDecomposition decomposition, double[] b, boolean transposed) {
        int[] rhsMap = transposed ? mapping.columnMap : mapping.rowMap;
        int[] deadRhsSlots = transposed ? mapping.deadColumns : mapping.deadRows;
        int[] solutionMap = transposed ? mapping.rowMap : mapping.columnMap;
        checkRightHandSideSize(b.length, rhsMap.length);
        double[] x = getWorkVector();
        for (int slot : deadRhsSlots) {
            x[slot] = 0;
        }
        for (int i = 0; i < rhsMap.length; i++) {
            x[rhsMap[i]] = b[i];
        }
        if (transposed) {
            decomposition.solveTransposed(x);
        } else {
            decomposition.solve(x);
        }
        for (int i = 0; i < solutionMap.length; i++) {
            b[i] = x[solutionMap[i]];
        }
    }

    private double[] getWorkVector() {
        if (workVector == null || workVector.length != mapping.size) {
            workVector = new double[mapping.size];
        }
        return workVector;
    }

    /**
     * Solves a matrix of right-hand sides with the mapped physical matrix, by blocks of columns so that the memory
     * needed for the physical right-hand sides is bounded. Columns are evenly split between blocks, the last block
     * being padded with zero columns, so that at most one padding column per block is solved for nothing.
     * <p>
     * Each column is mapped in a work vector, copied to and from the physical right-hand sides as a whole: only the
     * accesses to the given matrix, which has no bulk access, are made value by value.
     */
    private void solveMapped(LUDecomposition decomposition, DenseMatrix b, boolean transposed) {
        int[] rhsMap = transposed ? mapping.columnMap : mapping.rowMap;
        int[] deadRhsSlots = transposed ? mapping.deadColumns : mapping.deadRows;
        int[] solutionMap = transposed ? mapping.rowMap : mapping.columnMap;
        checkRightHandSideSize(b.getRowCount(), rhsMap.length);
        int columnCount = b.getColumnCount();
        if (columnCount == 0) {
            return;
        }
        int size = mapping.size;
        int blockCount = Math.ceilDiv(columnCount, Math.max(MIN_WORK_BLOCK_COLUMN_COUNT, MAX_WORK_BLOCK_VALUE_COUNT / size));
        int blockColumnCount = Math.ceilDiv(columnCount, blockCount);
        ByteBuffer buffer = getWorkBuffer(size * blockColumnCount);
        DenseMatrix x = new DenseMatrix(size, blockColumnCount, () -> buffer);
        DoubleBuffer xValues = buffer.asDoubleBuffer(); // column major, as the values of a dense matrix
        double[] column = getWorkVector();
        for (int firstColumn = 0; firstColumn < columnCount; firstColumn += blockColumnCount) {
            int blockColumnUsed = Math.min(blockColumnCount, columnCount - firstColumn);
            for (int j = 0; j < blockColumnUsed; j++) {
                for (int slot : deadRhsSlots) {
                    column[slot] = 0;
                }
                for (int i = 0; i < rhsMap.length; i++) {
                    column[rhsMap[i]] = b.get(i, firstColumn + j);
                }
                xValues.put(j * size, column);
            }
            if (blockColumnUsed < blockColumnCount) {
                Arrays.fill(column, 0);
                for (int j = blockColumnUsed; j < blockColumnCount; j++) {
                    xValues.put(j * size, column);
                }
            }
            if (transposed) {
                decomposition.solveTransposed(x);
            } else {
                decomposition.solve(x);
            }
            for (int j = 0; j < blockColumnUsed; j++) {
                xValues.get(j * size, column);
                for (int i = 0; i < solutionMap.length; i++) {
                    b.set(i, firstColumn + j, column[solutionMap[i]]);
                }
            }
        }
    }

    /**
     * Maximum number of values of a block of right-hand sides solved at once by {@link #solveBuffered} (8 MB): large
     * enough for the multiple right-hand side solves of the structured decomposition to run on full panels, and bounded
     * whatever the number of right-hand sides.
     */
    private static final int MAX_BUFFERED_BLOCK_VALUE_COUNT = 1 << 20;

    /**
     * Solves a matrix of right-hand sides held in a buffer with a structured decomposition: each block of columns is
     * copied in bulk from the buffer, permuted to the numbering of the decomposition (solver layout or mapping onto the
     * reference structure, zeros in the dead slots) in an array, solved in place, and copied back; no element by element
     * access to the matrix. Same solutions as the other solve paths.
     */
    private void solveBuffered(StructuredLuDecomposition decomposition, BufferedDenseMatrix b, boolean transposed) {
        int n = b.getRowCount();
        int size;
        int[] rhsPositions; // position in the numbering of the decomposition of each right-hand side row, null for the identity
        int[] solutionPositions; // position of each solution row
        if (mapping != null) {
            size = mapping.size;
            rhsPositions = transposed ? mapping.columnMap : mapping.rowMap;
            solutionPositions = transposed ? mapping.rowMap : mapping.columnMap;
        } else if (layout != null && !mapped) {
            size = n;
            rhsPositions = transposed ? layout.getColumnPositions() : layout.getRowPositionsOrNull();
            solutionPositions = transposed ? layout.getRowPositionsOrNull() : layout.getColumnPositions();
        } else {
            size = n;
            rhsPositions = null;
            solutionPositions = null;
        }
        // the order of the system, not the size of the buffer: without positions, a buffer of the wrong size would be
        // read with its own stride
        checkRightHandSideSize(n, equationSystem.getIndex().getColumnCount());
        int columnCount = b.getColumnCount();
        if (columnCount == 0) {
            return;
        }
        int blockColumnCount = Math.clamp(MAX_BUFFERED_BLOCK_VALUE_COUNT / Math.max(size, 1), 1, columnCount);
        double[] work = new double[size * blockColumnCount];
        double[] column = rhsPositions != null || solutionPositions != null ? new double[n] : null;
        DoubleBuffer values = b.getValues();
        for (int firstColumn = 0; firstColumn < columnCount; firstColumn += blockColumnCount) {
            int blockColumnUsed = Math.min(blockColumnCount, columnCount - firstColumn);
            for (int k = 0; k < blockColumnUsed; k++) {
                int offset = k * size;
                if (rhsPositions == null) {
                    values.get((firstColumn + k) * n, work, offset, n);
                } else {
                    values.get((firstColumn + k) * n, column, 0, n);
                    Arrays.fill(work, offset, offset + size, 0); // dead slots of a mapping
                    for (int i = 0; i < n; i++) {
                        work[offset + rhsPositions[i]] = column[i];
                    }
                }
            }
            decomposition.solve(work, blockColumnUsed, transposed);
            for (int k = 0; k < blockColumnUsed; k++) {
                int offset = k * size;
                if (solutionPositions == null) {
                    values.put((firstColumn + k) * n, work, offset, n);
                } else {
                    for (int i = 0; i < n; i++) {
                        column[i] = work[offset + solutionPositions[i]];
                    }
                    values.put((firstColumn + k) * n, column, 0, n);
                }
            }
        }
    }

    /**
     * Reused direct buffer of the given number of values (as needed by native LU decompositions), little endian as the
     * buffers of {@link DenseMatrix}.
     */
    private ByteBuffer getWorkBuffer(int valueCount) {
        int capacity = valueCount * Double.BYTES;
        if (workBuffer == null || workBuffer.capacity() < capacity) {
            workBuffer = ByteBuffer.allocateDirect(capacity).order(ByteOrder.LITTLE_ENDIAN);
        }
        return workBuffer.slice(0, capacity).order(ByteOrder.LITTLE_ENDIAN);
    }

    @Override
    public void close() {
        equationSystem.getIndex().removeListener(this);
        equationSystem.getStateVector().removeListener(this);
        matrix = null;
        modelElementIndexes = null;
        entries = null;
        layout = null;
        structure = null;
        currentIsReference = false;
        nextStructureIsReference = false;
        mapped = false;
        mapping = null;
        remapped = null;
        referenceRemapped = null;
        referenceFactorizationPending = false;
        workVector = null;
        workBuffer = null;
        clearLu();
        releaseReference();
    }

    /**
     * @return why the current structure is not mapped onto the reference one at the last structure change, null if it
     * is, if the structure is not preserved, or if there was no reference structure to map onto
     */
    LayoutMismatch getLayoutMismatch() {
        return layoutMismatch;
    }

    /**
     * Tests: whether the mapped structures whose entries are in the pattern of the remapped matrix of the reference
     * factorization are located in it directly (true by default) or go through the general path.
     */
    void setRemapInsideReferencePattern(boolean remapInsideReferencePattern) {
        this.remapInsideReferencePattern = remapInsideReferencePattern;
    }

    /**
     * @return the number of mapped structures located directly in the pattern of the remapped matrix of the reference
     * factorization (tests)
     */
    int getRemapsInsideReferencePattern() {
        return remapsInsideReferencePattern;
    }
}
