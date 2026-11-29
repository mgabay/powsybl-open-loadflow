/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.lu;

/**
 * Thrown by a factorization when a value of the matrix is not finite (NaN or infinite), or when the elimination
 * produces one (overflow). The factorization is then unusable until the next successful factorization.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
public class NonFiniteValueException extends LuException {

    /**
     * Creates the exception.
     *
     * @param message description of where the non-finite value was found
     */
    public NonFiniteValueException(String message) {
        super(message);
    }
}
