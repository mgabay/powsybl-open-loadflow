/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.equations;

/**
 * Natural pairing of equations with the variables they mainly determine (e.g. the active power balance of a bus
 * with its voltage angle), provided by the creator of an equation system from its knowledge of the model.
 * <p>
 * The pairing is only a hint for the linear solver: {@link JacobianMatrix} gives the LU decomposition a permuted copy
 * of the Jacobian with each accepted pair on the diagonal, so that the solver starts from physically meaningful
 * pivots. It never changes the equations, the variables, the model numbering or the solution. The pairing may be
 * partial: equations left unpaired get the structural pairing of {@code JacobianPairing} and, failing that, are
 * left to the solver's own pivoting.
 * <p>
 * The pairing is recomputed at each change of the equation system structure, by calling {@link #pair} with a
 * {@link Context} describing the current active equations, variables and Jacobian structure. Term deactivations
 * (e.g. a branch outage) only change values: a pair whose entry becomes zero that way is kept until the next
 * structure change, and the solver's pivoting repairs it.
 * <p>
 * This interface is internal to Open Load Flow: it is public only so that equation system creators of other packages
 * can provide their pairing.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
@FunctionalInterface
public interface EquationVariablePairing<V extends Enum<V> & Quantity, E extends Enum<E> & Quantity> {

    /**
     * Current structure of the equation system, and the pairing being built. Columns are the active equations and
     * rows the variables of the {@link EquationSystemIndex}.
     */
    interface Context<V extends Enum<V> & Quantity, E extends Enum<E> & Quantity> {

        /**
         * Get the column of an active equation.
         *
         * @return the column, or -1 if the equation does not exist or is not active
         */
        int getColumn(E type, int elementNum);

        /**
         * Get the element numbers of the active equations of a type, so that a pairing can go through the active
         * equations instead of all the network elements (the cost is linear in the largest element number of the type).
         *
         * @return the element numbers, in increasing order (a new array)
         */
        int[] getEquationElementNums(E type);

        /**
         * Get the row of a variable.
         *
         * @return the row, or -1 if the variable is not part of the equation system index
         */
        int getRow(V type, int elementNum);

        /**
         * @return true if the Jacobian has a structural entry at (row, column), i.e. the equation of the column
         * depends on the variable of the row through at least one active term in the current structure (an entry
         * whose terms are all inactive, e.g. those of a disabled branch, is kept in the matrix with a zero value but
         * is not structural)
         */
        boolean hasDerivative(int column, int row);

        /**
         * Get the current value of a Jacobian entry: the derivative of the equation of the column with respect to the
         * variable of the row, at the state of the pairing computation. For a model pairing whose choice within a
         * group of equations and variables depends on the state (e.g. which derivatives of a 2x2 block dominate).
         * It scans the entries of the column: meant for a few lookups, not for every entry of the Jacobian.
         *
         * @return the value, 0 if the Jacobian has no entry at (row, column), or if the column or the row is invalid
         * (e.g. -1 for a missing equation or variable)
         * @throws IllegalStateException if the values are not available
         */
        double getValue(int column, int row);

        /**
         * Propose a pair. It is accepted only if the column and the row are valid and not paired yet, and the
         * Jacobian has a structural entry at (row, column). Proposals are processed in call order, so the first
         * accepted proposal wins.
         *
         * @return true if the pair has been accepted
         */
        boolean pair(int column, int row);

        /**
         * Propose to pair an equation with a variable, see {@link #pair(int, int)}.
         *
         * @return true if the pair has been accepted
         */
        default boolean pair(E type, int elementNum, V variableType, int variableElementNum) {
            return pair(getColumn(type, elementNum), getRow(variableType, variableElementNum));
        }
    }

    /**
     * Propose the natural pairs of the current structure, in decreasing priority order, through
     * {@link Context#pair}.
     */
    void pair(Context<V, E> context);

    /**
     * Tell, before any pairing computation, whether the model guarantees that the pairing of the current structure is
     * the identity: each active equation paired with the variable of the same index (column i with row i). The
     * Jacobian is then given to the solver as it is, without recording its entries nor computing a pairing or a
     * layout, so that systems already paired by their numbering (e.g. DC systems without zero impedance branch) cost
     * nothing more than without pairing. The check must be cheap (linear in the system size at most), and must return
     * false if in doubt.
     *
     * @param index the index of the equation system, up to date with the current structure
     * @return true if the pairing is known to be the identity, false to compute the pairing and its layout
     */
    default boolean isIdentity(EquationSystemIndex<V, E> index) {
        return false;
    }

    /**
     * Group of a variable type in the block structure given to solvers that factorize small dense blocks (see
     * {@link com.powsybl.openloadflow.util.lu.BlockLuMatrixFactory}): the variables of the same element whose types
     * have the same group form a block, e.g. the voltage angle and magnitude of a bus. The solver layout gives each
     * pair the block of its variable, so that the block of a bus holds its two equations whatever they are (active and
     * reactive power balances, or active power balance and voltage target). Other solvers ignore it.
     *
     * @return a non-negative group, or -1 if variables of this type form their own block
     */
    default int getBlockGroup(V variableType) {
        return -1;
    }
}
