/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.network.impl;

import com.powsybl.contingency.BranchContingency;
import com.powsybl.contingency.BusbarSectionContingency;
import com.powsybl.contingency.Contingency;
import com.powsybl.contingency.ContingencyElement;
import com.powsybl.ieeecdf.converter.IeeeCdfNetworkFactory;
import com.powsybl.iidm.network.Identifiable;
import com.powsybl.iidm.network.Network;
import com.powsybl.iidm.network.test.FourSubstationsNodeBreakerFactory;
import com.powsybl.openloadflow.network.LfTopoConfig;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The branches to open of a {@link PropagatedContingency} are listed in a deterministic order (the order of the
 * contingency elements and of their propagation), independent of the identity hash codes of the network objects:
 * the fast DC computations (Woodbury) use this order for their contingency elements.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class PropagatedContingencyTest {

    private static final int RUNS = 20;

    private static List<String> branchIdsToOpen(Network network, Contingency contingency) {
        List<PropagatedContingency> propagatedContingencies = PropagatedContingency.createList(network, List.of(contingency),
                new LfTopoConfig(), new PropagatedContingencyCreationParameters());
        return new ArrayList<>(propagatedContingencies.getFirst().getBranchIdsToOpen().keySet());
    }

    @Test
    void testBranchesToOpenInContingencyElementOrder() {
        Network network = IeeeCdfNetworkFactory.create14();
        // all the lines, in an order that is neither their creation order nor alphabetical
        List<String> lineIds = network.getLineStream()
                .map(Identifiable::getId)
                .sorted(Comparator.reverseOrder())
                .toList();
        Contingency contingency = new Contingency("lines", lineIds.stream().<ContingencyElement>map(BranchContingency::new).toList());
        assertEquals(lineIds, branchIdsToOpen(network, contingency));
    }

    @Test
    void testPropagatedBranchesToOpenOrderIsRepeatable() {
        // the propagation from a busbar section reaches several branches and switches through the node/breaker topology
        Contingency contingency = new Contingency("S3VL1_BBS", new BusbarSectionContingency("S3VL1_BBS"));
        List<String> reference = branchIdsToOpen(FourSubstationsNodeBreakerFactory.create(), contingency);
        assertTrue(reference.size() > 2, reference::toString);
        for (int i = 1; i < RUNS; i++) {
            // a fresh network at each run: its terminals and switches have new identity hash codes
            assertEquals(reference, branchIdsToOpen(FourSubstationsNodeBreakerFactory.create(), contingency), "run " + i);
        }
    }
}
