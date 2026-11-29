/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.lu;

/**
 * Thrown by {@link LuAnalysis#mapEntries(CscPattern)} when an entry of the new pattern falls outside the block pattern
 * of the factors of the analysis (no storage for it): the caller must analyse the new pattern.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
public class PatternOutsideAnalysisException extends LuException {

    private final int row;

    private final int column;

    /**
     * Creates the exception.
     *
     * @param row the row of the first entry found outside the analysed block pattern
     * @param column its column
     */
    public PatternOutsideAnalysisException(int row, int column) {
        super("Entry (" + row + ", " + column + ") outside the block pattern of the analysis: a new analysis is needed");
        this.row = row;
        this.column = column;
    }

    /**
     * Returns the row of the first entry found outside the analysed block pattern.
     */
    public int getRow() {
        return row;
    }

    /**
     * Returns the column of the first entry found outside the analysed block pattern.
     */
    public int getColumn() {
        return column;
    }
}
