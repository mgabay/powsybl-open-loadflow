/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.lu;

/**
 * Thrown at analysis when the pattern is structurally singular given the caller's pairing: the columns the caller did
 * not pair cannot all be assigned distinct rows among the structural entries of the rows the caller did not pair, so
 * the matrix (with these pairs) is singular whatever its values.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
public class StructurallySingularException extends LuException {

    private final int deficiency;

    /**
     * Creates the exception.
     *
     * @param deficiency structural rank deficiency given the caller's pairs: the number of columns left unmatched by a
     *                   maximum matching that extends them
     * @param firstUnmatchedColumn the first column for which no augmenting path was found
     */
    public StructurallySingularException(int deficiency, int firstUnmatchedColumn) {
        super("Structurally singular matrix: structural rank deficiency " + deficiency + " (e.g. column " + firstUnmatchedColumn + " cannot be matched with a row)");
        this.deficiency = deficiency;
    }

    /**
     * Returns the structural rank deficiency given the caller's pairs (columns left unmatched by a maximum matching
     * that extends them).
     */
    public int getDeficiency() {
        return deficiency;
    }
}
