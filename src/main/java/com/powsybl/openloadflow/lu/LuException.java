/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.lu;

/**
 * Base class of the exceptions thrown by the solver when a matrix cannot be analysed or factorized (for instance
 * structurally or numerically singular matrices, non-finite values). Unchecked; adapters map it to their own
 * exception type.
 * <p>
 * Misuse of the API (invalid arguments, use of a closed or never factorized object) raises the standard
 * {@link IllegalArgumentException} and {@link IllegalStateException} instead.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
public class LuException extends RuntimeException {

    /**
     * Creates an exception with a message.
     */
    public LuException(String message) {
        super(message);
    }
}
