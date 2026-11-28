/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.equations;

import com.powsybl.ieeecdf.converter.IeeeCdfNetworkFactory;
import com.powsybl.math.matrix.DenseMatrix;
import com.powsybl.math.matrix.DenseMatrixFactory;
import com.powsybl.math.matrix.LUDecomposition;
import com.powsybl.math.matrix.Matrix;
import com.powsybl.math.matrix.MatrixException;
import com.powsybl.math.matrix.MatrixFactory;
import com.powsybl.math.matrix.SparseMatrix;
import com.powsybl.math.matrix.SparseMatrixFactory;
import com.powsybl.openloadflow.ac.equations.AcEquationType;
import com.powsybl.openloadflow.ac.equations.AcVariableType;
import com.powsybl.openloadflow.network.FirstSlackBusSelector;
import com.powsybl.openloadflow.network.LfNetwork;
import com.powsybl.openloadflow.network.impl.Networks;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Randomized tests of the solver layout: consistency of the
 * solver matrix with the model matrix through random sequences of value changes, term deactivations, structure
 * changes and pairings, and solves against a dense reference.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class JacobianSolverLayoutFuzzTest {

    private static LfNetwork network;

    @BeforeAll
    static void setUp() {
        network = Networks.load(IeeeCdfNetworkFactory.create14(), new FirstSlackBusSelector()).get(0);
    }

    private static final AcEquationType[] EQ_TYPES = {AcEquationType.BUS_TARGET_P, AcEquationType.BUS_TARGET_Q};
    private static final AcEquationType[] ALT_EQ_TYPES = {AcEquationType.BUS_TARGET_PHI, AcEquationType.BUS_TARGET_V};
    private static final AcVariableType[] VAR_TYPES = {AcVariableType.BUS_PHI, AcVariableType.BUS_V};

    /**
     * A random linear system on m buses: 2 equations and 2 variables per bus.
     */
    private static final class RandomSystem {
        final int m;
        final EquationSystem<AcVariableType, AcEquationType> equationSystem;
        final List<double[]> coefs = new ArrayList<>();
        final List<EquationTerm<AcVariableType, AcEquationType>> offDiagonalTerms = new ArrayList<>();
        final List<EquationTerm<AcVariableType, AcEquationType>> diagonalTerms = new ArrayList<>();
        final Random random;
        /**
         * True to let the model pairings randomly declare the identity, see {@link #setRandomPairing}.
         */
        boolean randomIdentity = false;

        RandomSystem(int m, Random random) {
            this.m = m;
            this.random = random;
            equationSystem = new EquationSystem<>(AcEquationType.class, network);
            for (int b = 0; b < m; b++) {
                for (int t = 0; t < 2; t++) {
                    fill(equationSystem.createEquation(b, EQ_TYPES[t]), b, t);
                    Equation<AcVariableType, AcEquationType> alt = equationSystem.createEquation(b, ALT_EQ_TYPES[t]);
                    fill(alt, b, t);
                    alt.setActive(false);
                }
            }
        }

        private void addTerm(Equation<AcVariableType, AcEquationType> equation, int b, int t, double value,
                             List<EquationTerm<AcVariableType, AcEquationType>> terms) {
            double[] coef = {value};
            coefs.add(coef);
            EquationTerm<AcVariableType, AcEquationType> term = equationSystem.getVariable(b, VAR_TYPES[t])
                    .<AcEquationType>createTerm().multiply(() -> coef[0]);
            equation.addTerm(term);
            terms.add(term);
        }

        private void fill(Equation<AcVariableType, AcEquationType> equation, int b, int t) {
            // strong coefficient on the natural variable, to keep the system non singular
            addTerm(equation, b, t, 10 + random.nextDouble(), diagonalTerms);
            int count = random.nextInt(5);
            for (int k = 0; k < count; k++) {
                int b2 = random.nextInt(m);
                int t2 = random.nextInt(2);
                if (b2 != b || t2 != t) {
                    addTerm(equation, b2, t2, random.nextDouble() - 0.5, offDiagonalTerms);
                }
            }
        }

        void setRandomPairing() {
            int proposals = random.nextInt(4 * m + 1);
            int[][] p = new int[proposals][4];
            for (int[] q : p) {
                q[0] = random.nextInt(4);
                q[1] = random.nextInt(m + 2) - 1; // also invalid element numbers
                q[2] = random.nextInt(2);
                q[3] = random.nextBoolean() ? q[1] : random.nextInt(m + 2) - 1;
            }
            boolean none = random.nextInt(5) == 0;
            EquationVariablePairing<AcVariableType, AcEquationType> pairing = context -> {
                for (int[] q : p) {
                    AcEquationType type = q[0] < 2 ? EQ_TYPES[q[0]] : ALT_EQ_TYPES[q[0] - 2];
                    context.pair(type, q[1], VAR_TYPES[q[2]], q[3]);
                }
            };
            if (none) {
                equationSystem.setVariablePairing(null);
            } else if (randomIdentity) {
                // a wrong identity answer is harmless for the results (the model matrix is then decomposed as it is),
                // and makes the Jacobian matrix switch between its direct fill, layout and lazy model matrix states
                // at structure changes
                Random identityRandom = new Random(random.nextLong());
                equationSystem.setVariablePairing(new EquationVariablePairing<>() {
                    @Override
                    public void pair(Context<AcVariableType, AcEquationType> context) {
                        pairing.pair(context);
                    }

                    @Override
                    public boolean isIdentity(EquationSystemIndex<AcVariableType, AcEquationType> index) {
                        return identityRandom.nextInt(3) == 0;
                    }
                });
            } else {
                equationSystem.setVariablePairing(pairing);
            }
        }
    }

    private static double[] column(DenseMatrix m, int j) {
        double[] values = new double[m.getRowCount()];
        for (int i = 0; i < values.length; i++) {
            values[i] = m.get(i, j);
        }
        return values;
    }

    /**
     * Normwise backward error check of x as the solution of A x = b (or A^T x = b).
     */
    private static void assertSolution(DenseMatrix a, double[] x, double[] b, boolean transposed, String message) {
        // KLU (threshold pivoting 1e-3) is much less accurate than the dense LU on random matrices
        double tolerance = message.contains("Sparse") ? 1e-6 : 1e-11;
        int n = b.length;
        double maxA = 0;
        double maxX = 0;
        double maxB = 0;
        double maxR = 0;
        for (int i = 0; i < n; i++) {
            double r = b[i];
            for (int k = 0; k < n; k++) {
                double v = transposed ? a.get(k, i) : a.get(i, k);
                maxA = Math.max(maxA, Math.abs(v));
                r -= v * x[k];
            }
            maxX = Math.max(maxX, Math.abs(x[i]));
            maxB = Math.max(maxB, Math.abs(b[i]));
            maxR = Math.max(maxR, Math.abs(r));
        }
        assertTrue(maxR <= tolerance * (n * maxA * maxX + maxB), message + ": residual " + maxR + " (max x " + maxX + ")");
    }

    private static DenseMatrix randomMatrix(int n, int k, Random random) {
        DenseMatrix b = new DenseMatrix(n, k);
        for (int j = 0; j < k; j++) {
            for (int i = 0; i < n; i++) {
                b.set(i, j, random.nextDouble() - 0.5);
            }
        }
        return b;
    }

    private static DenseMatrix copy(DenseMatrix m) {
        DenseMatrix c = new DenseMatrix(m.getRowCount(), m.getColumnCount());
        for (int j = 0; j < m.getColumnCount(); j++) {
            for (int i = 0; i < m.getRowCount(); i++) {
                c.set(i, j, m.get(i, j));
            }
        }
        return c;
    }

    private static void checkLayout(JacobianMatrix<AcVariableType, AcEquationType> j, DenseMatrix a, boolean structureChanged, String message) {
        JacobianSolverLayout layout = j.getSolverLayout();
        if (layout == null) {
            return;
        }
        DenseMatrix s = layout.getSolverMatrix().toDense();
        int n = a.getRowCount();
        int[] columnPositions = layout.getColumnPositions();
        int[] rowPositions = layout.getRowPositions();
        boolean[] seenColumns = new boolean[n];
        boolean[] seenRows = new boolean[n];
        for (int i = 0; i < n; i++) {
            assertFalse(seenColumns[columnPositions[i]], message);
            assertFalse(seenRows[rowPositions[i]], message);
            seenColumns[columnPositions[i]] = true;
            seenRows[rowPositions[i]] = true;
        }
        for (int c = 0; c < n; c++) {
            for (int i = 0; i < n; i++) {
                assertEquals(a.get(i, c), s.get(rowPositions[i], columnPositions[c]), 0, message);
            }
        }
        if (structureChanged) {
            // pairs are accepted only on entries with an active term, whose random coefficients are nonzero: right
            // after a structure change, no paired diagonal is zero (term deactivations afterwards may zero them)
            for (int position = 0; position < layout.getPairCount(); position++) {
                assertNotEquals(0, s.get(position, position), message + ": zero pivot proposed at position " + position);
            }
        }
        if (layout.getSolverMatrix() instanceof SparseMatrix sparse) {
            int[] columnStart = sparse.getColumnStart();
            int[] rowIndices = sparse.getRowIndices();
            for (int column = 0; column < n; column++) {
                boolean hasDiagonal = false;
                for (int i = columnStart[column]; i < columnStart[column + 1]; i++) {
                    if (i > columnStart[column]) {
                        assertTrue(rowIndices[i] > rowIndices[i - 1], message + ": rows not sorted in column " + column);
                    }
                    hasDiagonal |= rowIndices[i] == column;
                }
                if (column < layout.getPairCount()) {
                    assertTrue(hasDiagonal, message + ": no diagonal entry at paired position " + column);
                }
            }
        }
    }

    /**
     * @return false if the model matrix is too close to singular to compare solutions
     */
    private static boolean checkSolves(JacobianMatrix<AcVariableType, AcEquationType> j, DenseMatrix a, Random random, String message) {
        int n = a.getRowCount();
        if (n == 0) {
            return true;
        }
        if (isNearlySingular(a)) {
            try {
                j.solve(new double[n]);
            } catch (MatrixException e) {
                // allowed
            }
            return false;
        }
        int k = 1 + random.nextInt(3);
        DenseMatrix rhs = randomMatrix(n, k, random);
        DenseMatrix actual = copy(rhs);
        j.solve(actual);
        DenseMatrix actualTransposed = copy(rhs);
        j.solveTransposed(actualTransposed);
        for (int c = 0; c < k; c++) {
            assertSolution(a, column(actual, c), column(rhs, c), false, message + " solve(DenseMatrix)");
            assertSolution(a, column(actualTransposed, c), column(rhs, c), true, message + " solveTransposed(DenseMatrix)");
        }
        double[] b = column(rhs, 0);
        j.solve(b);
        assertSolution(a, b, column(rhs, 0), false, message + " solve(double[])");
        b = column(rhs, 0);
        j.solveTransposed(b);
        assertSolution(a, b, column(rhs, 0), true, message + " solveTransposed(double[])");
        return true;
    }

    private static boolean isNearlySingular(DenseMatrix a) {
        int n = a.getRowCount();
        try (LUDecomposition reference = copy(a).decomposeLU()) {
            DenseMatrix identity = new DenseMatrix(n, n);
            for (int i = 0; i < n; i++) {
                identity.set(i, i, 1);
            }
            reference.solve(identity);
            for (int c = 0; c < n; c++) {
                for (double v : column(identity, c)) {
                    if (!(Math.abs(v) < 1e3)) {
                        return true;
                    }
                }
            }
            return false;
        } catch (MatrixException e) {
            return true;
        }
    }

    /**
     * Records the structure changes of an equation system (a term activation can also change it, by adding or removing
     * a variable).
     */
    private static final class StructureChangeListener implements EquationSystemIndexListener<AcVariableType, AcEquationType> {
        boolean changed = false;

        @Override
        public void onVariableChange(Variable<AcVariableType> variable, ChangeType changeType) {
            changed = true;
        }

        @Override
        public void onEquationChange(SingleEquation<AcVariableType, AcEquationType> equation, ChangeType changeType) {
            changed = true;
        }

        @Override
        public void onEquationTermChange(SingleEquationTerm<AcVariableType, AcEquationType> term) {
            // values only
        }

        @Override
        public void onEquationArrayChange(EquationArray<AcVariableType, AcEquationType> equationArray, ChangeType changeType) {
            changed = true;
        }

        @Override
        public void onEquationTermArrayChange(EquationTermArray<AcVariableType, AcEquationType> equationTermArray, int termNum, ChangeType changeType) {
            // values only
        }

        @Override
        public void onEquationIndexOrderChanged() {
            changed = true;
        }

        @Override
        public void onEquationTermConstantsChanged() {
            // values only
        }
    }

    /**
     * Model matrix computed from the equations, independently of any Jacobian matrix. A second Jacobian matrix on the
     * same equation system would not be an independent reference: the equations keep a single matrix element index per
     * derivative (see {@link JacobianMatrix}).
     */
    private static DenseMatrix modelMatrix(EquationSystem<AcVariableType, AcEquationType> equationSystem) {
        DenseMatrix a = new DenseMatrix(equationSystem.getIndex().getRowCount(), equationSystem.getIndex().getColumnCount());
        for (SingleEquation<AcVariableType, AcEquationType> equation : equationSystem.getIndex().getSortedSingleEquationsToSolve()) {
            equation.der((variable, value, matrixElementIndex) -> {
                a.add(variable.getRow(), equation.getColumn(), value);
                return matrixElementIndex; // keeps the element index of the Jacobian matrix
            });
        }
        return a;
    }

    /**
     * @param modeSwitch true to let the model pairings randomly declare the identity, and to hold the model matrix
     *                   across value updates (as Kinsol does) at random steps
     */
    private static void runSequence(long seed, MatrixFactory matrixFactory, int[] stats, boolean modeSwitch) {
        Random random = new Random(seed);
        int m = 1 + random.nextInt(14);
        RandomSystem system = new RandomSystem(m, random);
        system.randomIdentity = modeSwitch;
        system.setRandomPairing();
        EquationSystem<AcVariableType, AcEquationType> equationSystem = system.equationSystem;
        Random holdRandom = new Random(seed + 12345);
        Matrix held = null; // model matrix held by a consumer, valid until the next structure change
        StructureChangeListener structureListener = new StructureChangeListener();
        equationSystem.getIndex().addListener(structureListener);
        try (var j = new JacobianMatrix<>(equationSystem, matrixFactory, true, true)) {
            for (int step = 0; step < 12; step++) {
                String message = "seed " + seed + " step " + step + " " + matrixFactory.getClass().getSimpleName();
                int op = step == 0 ? -1 : random.nextInt(6);
                switch (op) {
                    case 0 -> { // values
                        for (double[] coef : system.coefs) {
                            coef[0] *= 1 + 0.2 * (random.nextDouble() - 0.5);
                        }
                        equationSystem.getStateVector().set(new double[equationSystem.getIndex().getRowCount()]);
                    }
                    case 1 -> { // off diagonal term toggle: values and zeros
                        if (!system.offDiagonalTerms.isEmpty()) {
                            var term = system.offDiagonalTerms.get(random.nextInt(system.offDiagonalTerms.size()));
                            term.setActive(!term.isActive());
                        }
                    }
                    case 2 -> { // diagonal term toggle: a paired entry becomes zero
                        var term = system.diagonalTerms.get(random.nextInt(system.diagonalTerms.size()));
                        term.setActive(!term.isActive());
                    }
                    case 3 -> { // structure change, square
                        int b = random.nextInt(m);
                        int t = random.nextInt(2);
                        var eq = equationSystem.getEquation(b, EQ_TYPES[t]).orElseThrow();
                        var alt = equationSystem.getEquation(b, ALT_EQ_TYPES[t]).orElseThrow();
                        boolean active = eq.isActive();
                        eq.setActive(!active);
                        alt.setActive(active);
                    }
                    case 4 -> system.setRandomPairing(); // taken into account at next structure change only
                    case 5 -> { // non square for a while
                        int b = random.nextInt(m);
                        var eq = equationSystem.getEquation(b, EQ_TYPES[0]).orElseThrow();
                        var alt = equationSystem.getEquation(b, ALT_EQ_TYPES[0]).orElseThrow();
                        boolean both = eq.isActive() && alt.isActive();
                        if (both) {
                            alt.setActive(false);
                        } else if (eq.isActive() || alt.isActive()) {
                            eq.setActive(true);
                            alt.setActive(true);
                        }
                    }
                    default -> {
                    }
                }
                boolean square = equationSystem.getIndex().getRowCount() == equationSystem.getIndex().getColumnCount();
                if (equationSystem.getIndex().getRowCount() == 0) {
                    continue; // matrix factories reject empty matrices
                }
                if (!square) {
                    assertNull(j.getSolverLayout(), message);
                    j.getMatrix();
                    continue;
                }
                DenseMatrix a = modelMatrix(equationSystem);
                boolean checked = false;
                try {
                    if (modeSwitch) {
                        if (structureListener.changed) {
                            held = null;
                            structureListener.changed = false;
                        }
                        if (held != null) {
                            // updated in place by the value updates
                            j.forceUpdate();
                            assertSame(held, j.getMatrix(), message);
                            assertEquals(a, copy(held.toDense()), message + ": held model matrix not up to date");
                            stats[4]++;
                        }
                        if (holdRandom.nextBoolean()) {
                            held = j.getMatrix();
                            assertEquals(a, copy(held.toDense()), message + ": model matrix differs from the reference");
                        }
                    }
                    checkLayout(j, a, step == 0 || op == 3 || op == 5, message);
                    if (j.getSolverLayout() != null) {
                        stats[0]++;
                        if (j.getSolverLayout().getPairCount() < equationSystem.getIndex().getColumnCount()) {
                            stats[1]++;
                        }
                    }
                    checked = checkSolves(j, a, random, message);
                } catch (MatrixException e) {
                    // singular for the solver: must be nearly singular for the dense reference too
                    assertTrue(isNearlySingular(a), message + ": solver failed on a regular matrix: " + e.getMessage());
                    stats[3]++;
                }
                if (checked) {
                    stats[2]++;
                }
            }
        }
    }

    @Test
    void testRandomSequences() {
        int[] stats = new int[5];
        for (long seed = 0; seed < 1000; seed++) {
            runSequence(seed, new SparseMatrixFactory(), stats, false);
            runSequence(seed, new DenseMatrixFactory(), stats, false);
        }
        // the fuzz must exercise layouts, partial pairings and compared solves
        assertTrue(stats[0] > 3000, "layouts: " + stats[0]);
        assertTrue(stats[1] > 300, "partial layouts: " + stats[1]);
        assertTrue(stats[2] > 3000, "compared solves: " + stats[2]);
    }

    /**
     * Same sequences with model pairings that randomly declare the identity, so that the Jacobian matrix switches between
     * the direct fill of the model matrix and the solver layout at structure changes, and a consumer holding the model
     * matrix across value updates.
     */
    @Test
    void testRandomSequencesWithModeSwitches() {
        int[] stats = new int[5];
        for (long seed = 0; seed < 500; seed++) {
            runSequence(seed, new SparseMatrixFactory(), stats, true);
            runSequence(seed, new DenseMatrixFactory(), stats, true);
        }
        assertTrue(stats[0] > 1500, "layouts: " + stats[0]);
        assertTrue(stats[2] > 2000, "compared solves: " + stats[2]);
        assertTrue(stats[4] > 800, "held model matrix checks: " + stats[4]);
    }

    /**
     * Direct fuzz of the layout construction with duplicated and unsorted entries (as equation arrays with
     * additional terms may emit).
     */
    @Test
    void testRandomEntries() {
        int layouts = 0;
        for (long seed = 0; seed < 1500; seed++) {
            Random random = new Random(seed);
            int m = 1 + random.nextInt(10);
            int n = 2 * m;
            RandomSystem system = new RandomSystem(m, random);
            // entries: column order, random rows with duplicates, natural diagonal always present
            List<int[]> entries = new ArrayList<>();
            List<Double> values = new ArrayList<>();
            int[] naturalRow = new int[n];
            for (int i = 0; i < n; i++) {
                naturalRow[i] = i;
            }
            boolean shuffled = random.nextBoolean();
            if (shuffled) {
                for (int i = n - 1; i > 0; i--) {
                    int k = random.nextInt(i + 1);
                    int tmp = naturalRow[i];
                    naturalRow[i] = naturalRow[k];
                    naturalRow[k] = tmp;
                }
            }
            for (int c = 0; c < n; c++) {
                int count = random.nextInt(6);
                int diagonalAt = random.nextInt(count + 1);
                for (int k = 0; k <= count; k++) {
                    if (k == diagonalAt) {
                        entries.add(new int[] {naturalRow[c], c});
                        values.add(10 + random.nextDouble());
                    } else {
                        entries.add(new int[] {random.nextInt(n), c});
                        values.add(random.nextDouble() - 0.5);
                    }
                }
            }
            int entryCount = entries.size();
            int[] rows = new int[entryCount];
            int[] columns = new int[entryCount];
            double[] vals = new double[entryCount];
            boolean[] active = new boolean[entryCount];
            JacobianEntries jacobianEntries = new JacobianEntries(n, 1 + random.nextInt(entryCount)); // also grows
            for (int e = 0; e < entryCount; e++) {
                rows[e] = entries.get(e)[0];
                columns[e] = entries.get(e)[1];
                vals[e] = values.get(e);
                active[e] = random.nextInt(8) != 0; // some entries with only inactive terms
                assertEquals(e, jacobianEntries.add(rows[e], columns[e], vals[e], active[e]));
            }
            int proposals = random.nextInt(2 * n + 1);
            int[][] p = new int[proposals][2];
            for (int[] q : p) {
                q[0] = random.nextInt(n + 2) - 1;
                q[1] = random.nextBoolean() && q[0] >= 0 && q[0] < n ? naturalRow[q[0]] : random.nextInt(n + 2) - 1;
            }
            system.equationSystem.setVariablePairing(random.nextInt(4) == 0 ? null : context -> {
                for (int[] q : p) {
                    context.pair(q[0], q[1]);
                }
            });
            for (MatrixFactory matrixFactory : new MatrixFactory[] {new SparseMatrixFactory(), new DenseMatrixFactory()}) {
                String message = "seed " + seed + " " + matrixFactory.getClass().getSimpleName();
                JacobianSolverLayout layout = JacobianSolverLayout.create(system.equationSystem, jacobianEntries, matrixFactory);
                DenseMatrix a = new DenseMatrix(n, n);
                for (int e = 0; e < entryCount; e++) {
                    a.add(rows[e], columns[e], vals[e]);
                }
                if (layout == null) {
                    continue;
                }
                layouts++;
                int[] columnPositions = layout.getColumnPositions();
                int[] rowPositions = layout.getRowPositions();
                DenseMatrix s = layout.getSolverMatrix().toDense();
                for (int c = 0; c < n; c++) {
                    for (int i = 0; i < n; i++) {
                        assertEquals(a.get(i, c), s.get(rowPositions[i], columnPositions[c]), 1e-13, message);
                    }
                }
                // each paired diagonal holds an entry with an active term
                boolean[] activeDiagonal = new boolean[n];
                for (int e = 0; e < entryCount; e++) {
                    if (active[e] && rowPositions[rows[e]] == columnPositions[columns[e]]) {
                        activeDiagonal[columnPositions[columns[e]]] = true;
                    }
                }
                for (int position = 0; position < layout.getPairCount(); position++) {
                    assertTrue(activeDiagonal[position], message + ": pair without active entry at position " + position);
                }
                // update path: reset then add every entry again, with new values
                layout.getSolverMatrix().reset();
                DenseMatrix a2 = new DenseMatrix(n, n);
                for (int e = 0; e < entryCount; e++) {
                    double v = vals[e] * (1 + 0.1 * random.nextDouble());
                    layout.addValue(e, v);
                    a2.add(rows[e], columns[e], v);
                }
                s = layout.getSolverMatrix().toDense();
                for (int c = 0; c < n; c++) {
                    for (int i = 0; i < n; i++) {
                        assertEquals(a2.get(i, c), s.get(rowPositions[i], columnPositions[c]), 1e-13, message);
                    }
                }
                if (layout.getSolverMatrix() instanceof SparseMatrix sparse) {
                    int[] columnStart = sparse.getColumnStart();
                    int[] rowIndices = sparse.getRowIndices();
                    for (int column = 0; column < n; column++) {
                        boolean hasDiagonal = false;
                        for (int i = columnStart[column]; i < columnStart[column + 1]; i++) {
                            if (i > columnStart[column]) {
                                assertTrue(rowIndices[i] > rowIndices[i - 1], message + ": rows not sorted in column " + column);
                            }
                            hasDiagonal |= rowIndices[i] == column;
                        }
                        if (column < layout.getPairCount()) {
                            assertTrue(hasDiagonal, message + ": no diagonal entry at paired position " + column);
                        }
                    }
                }
                // solves
                if (isNearlySingular(a2)) {
                    continue;
                }
                DenseMatrix rhs = randomMatrix(n, 2, random);
                try (LUDecomposition lu = layout.getSolverMatrix().decomposeLU()) {
                    DenseMatrix actual = copy(rhs);
                    layout.solve(lu, actual);
                    DenseMatrix actualTransposed = copy(rhs);
                    layout.solveTransposed(lu, actualTransposed);
                    for (int c = 0; c < 2; c++) {
                        assertSolution(a2, column(actual, c), column(rhs, c), false, message + " solve(DenseMatrix)");
                        assertSolution(a2, column(actualTransposed, c), column(rhs, c), true, message + " solveTransposed(DenseMatrix)");
                    }
                    double[] b = column(rhs, 1);
                    layout.solve(lu, b);
                    assertSolution(a2, b, column(rhs, 1), false, message + " solve(double[])");
                    b = column(rhs, 1);
                    layout.solveTransposed(lu, b);
                    assertSolution(a2, b, column(rhs, 1), true, message + " solveTransposed(double[])");
                }
            }
        }
        assertTrue(layouts > 1500, "layouts: " + layouts);
    }
}
