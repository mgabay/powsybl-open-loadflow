/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.equations;

import com.powsybl.math.matrix.DenseMatrix;
import com.powsybl.math.matrix.SparseMatrix;
import com.powsybl.openloadflow.lu.CscPattern;
import com.powsybl.openloadflow.lu.LuAnalysis;
import com.powsybl.openloadflow.lu.LuOptions;
import com.powsybl.openloadflow.util.lu.BlockLuMatrix;

import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

import static org.junit.jupiter.api.Assertions.assertNotEquals;

/**
 * Access to the pairs of the solver layout of a {@link JacobianMatrix} for tests outside this package.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
public final class JacobianSolverLayoutTestUtil {

    /**
     * Pairs and unpaired equations of the current structure, with equation and variable names as given by
     * {@link EquationSystem#getColumnNames()} and {@link EquationSystem#getRowNames()} ("elementId/TYPE").
     *
     * @param pairs paired variable name by equation name, sorted by equation name
     * @param unpairedEquations names of the unpaired equations, in column order
     * @param unpairedVariables names of the unpaired variables, in row order
     * @param completedEquations names of the equations whose pair comes from the structural completion (augmenting
     *                           paths) rather than from the model pairing or the structural rules S1 and S2, in column
     *                           order
     */
    public record Pairing(Map<String, String> pairs, List<String> unpairedEquations, List<String> unpairedVariables,
                          List<String> completedEquations) {
    }

    private JacobianSolverLayoutTestUtil() {
    }

    /**
     * @return true if the model pairing of the equation system declares the identity for its current structure (see
     * {@link EquationVariablePairing#isIdentity})
     */
    public static <V extends Enum<V> & Quantity, E extends Enum<E> & Quantity> boolean isIdentityModelPairing(EquationSystem<V, E> equationSystem) {
        EquationVariablePairing<V, E> pairing = equationSystem.getVariablePairing();
        return pairing != null && pairing.isIdentity(equationSystem.getIndex());
    }

    /**
     * Get the names of the variables at each position of the solver matrix of a Jacobian matrix with a solver layout.
     */
    public static <V extends Enum<V> & Quantity, E extends Enum<E> & Quantity> List<String> getSolverVariableOrder(JacobianMatrix<V, E> j,
                                                                                                                   EquationSystem<V, E> equationSystem) {
        int[] rowPositions = j.getSolverLayout().getRowPositions();
        List<String> rowNames = equationSystem.getRowNames();
        String[] variables = new String[rowNames.size()];
        for (int row = 0; row < variables.length; row++) {
            variables[rowPositions[row]] = rowNames.get(row);
        }
        return List.of(variables);
    }

    /**
     * Get the block of each variable, by name, in the block structure of the block LU solver matrix of a Jacobian
     * matrix with a solver layout (blocks numbered from 0, unpaired positions are blocks of their own).
     */
    public static <V extends Enum<V> & Quantity, E extends Enum<E> & Quantity> Map<String, Integer> getSolverBlocks(JacobianMatrix<V, E> j,
                                                                                                                    EquationSystem<V, E> equationSystem) {
        BlockLuMatrix solverMatrix = (BlockLuMatrix) j.getSolverLayout().getSolverMatrix();
        List<String> variables = getSolverVariableOrder(j, equationSystem);
        Map<String, Integer> blocks = new HashMap<>();
        for (int position = 0; position < variables.size(); position++) {
            blocks.put(variables.get(position), solverMatrix.getBlockStructure().item(position));
        }
        return blocks;
    }

    /**
     * Get the analysis of the block LU solver matrix of a Jacobian matrix with a solver layout, with its block
     * structure, as computed by its LU decomposition.
     */
    public static LuAnalysis analyzeSolverMatrix(JacobianMatrix<?, ?> j) {
        BlockLuMatrix solverMatrix = (BlockLuMatrix) j.getSolverLayout().getSolverMatrix();
        SparseMatrix sparse = solverMatrix.toSparse();
        int n = sparse.getColumnCount();
        CscPattern pattern = new CscPattern(n, sparse.getColumnStart(), sparse.getRowIndices());
        return LuAnalysis.analyze(pattern, solverMatrix.getBlockStructure(), LuOptions.DEFAULT);
    }

    /**
     * Get the pairing of the current structure of a Jacobian matrix, and check that every paired diagonal entry of
     * the solver matrix is a nonzero value (a structurally present entry with a nonzero derivative at the current
     * state).
     */
    public static <V extends Enum<V> & Quantity, E extends Enum<E> & Quantity> Pairing getPairing(JacobianMatrix<V, E> j,
                                                                                                  EquationSystem<V, E> equationSystem) {
        JacobianSolverLayout layout = j.getSolverLayout();
        List<String> columnNames = equationSystem.getColumnNames();
        List<String> rowNames = equationSystem.getRowNames();
        int n = columnNames.size();
        int[] columnPositions;
        int[] rowPositions;
        int pairCount;
        int[] completedColumns;
        DenseMatrix solverMatrix;
        if (layout == null) {
            // identity layout: every column paired with the row of the same number (or nothing paired at all, which
            // the tests using this method do not expect)
            columnPositions = new int[n];
            rowPositions = new int[n];
            for (int i = 0; i < n; i++) {
                columnPositions[i] = i;
                rowPositions[i] = i;
            }
            pairCount = n;
            completedColumns = new int[0];
            solverMatrix = j.getMatrix().toDense();
        } else {
            columnPositions = layout.getColumnPositions();
            rowPositions = layout.getRowPositions();
            pairCount = layout.getPairCount();
            completedColumns = layout.getCompletedColumns();
            solverMatrix = layout.getSolverMatrix().toDense();
        }
        String[] columnNameAtPosition = new String[n];
        String[] rowNameAtPosition = new String[n];
        for (int i = 0; i < n; i++) {
            columnNameAtPosition[columnPositions[i]] = columnNames.get(i);
            rowNameAtPosition[rowPositions[i]] = rowNames.get(i);
        }
        Map<String, String> pairs = new TreeMap<>();
        for (int position = 0; position < pairCount; position++) {
            assertNotEquals(0, solverMatrix.get(position, position), "zero pivot proposed for " + columnNameAtPosition[position]);
            pairs.put(columnNameAtPosition[position], rowNameAtPosition[position]);
        }
        List<String> unpairedEquations = List.of(columnNameAtPosition).subList(pairCount, n);
        List<String> unpairedVariables = List.of(rowNameAtPosition).subList(pairCount, n);
        List<String> completedEquations = Arrays.stream(completedColumns).mapToObj(columnNames::get).toList();
        return new Pairing(pairs, unpairedEquations, unpairedVariables, completedEquations);
    }
}
