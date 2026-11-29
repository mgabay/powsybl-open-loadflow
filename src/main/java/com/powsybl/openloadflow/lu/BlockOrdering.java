/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.lu;

/**
 * Fill-reducing elimination order of the nodes of a {@link BlockGraph}. Implementations must be deterministic: the
 * order only depends on the graph and the options.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
interface BlockOrdering {

    /**
     * Result of an ordering.
     *
     * @param order node eliminated at each position, a permutation of the nodes
     * @param denseNodeCount number of dense nodes, eliminated after all other nodes before the final postorder
     * @param workCapReached whether the ordering gave up and used the natural order (dense nodes still after the
     *                       others, before the final postorder)
     */
    record Result(int[] order, int denseNodeCount, boolean workCapReached) {
    }

    /**
     * Computes an elimination order.
     */
    Result order(BlockGraph graph, LuOptions options);
}
