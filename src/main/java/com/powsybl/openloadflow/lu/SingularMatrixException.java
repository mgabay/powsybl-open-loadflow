/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.lu;

/**
 * Thrown by a factorization when the matrix is numerically singular. The factorization is then unusable until the
 * next successful factorization. The indicators that led to the verdict are part of the message.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
public class SingularMatrixException extends LuException {

    /**
     * Creates the exception.
     *
     * @param message the verdict and its indicators
     */
    public SingularMatrixException(String message) {
        super(message);
    }
}
