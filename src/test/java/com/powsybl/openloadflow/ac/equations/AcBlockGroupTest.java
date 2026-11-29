/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.ac.equations;

import com.powsybl.ieeecdf.converter.IeeeCdfNetworkFactory;
import com.powsybl.openloadflow.equations.EquationVariablePairing;
import com.powsybl.openloadflow.network.FirstSlackBusSelector;
import com.powsybl.openloadflow.network.LfNetwork;
import com.powsybl.openloadflow.network.impl.Networks;
import org.junit.jupiter.api.Test;

import java.util.HashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Block groups of the AC variables (see {@link EquationVariablePairing#getBlockGroup}): the two variables of a bus, of a
 * zero impedance branch and of a converter go together, the other variables are blocks of their own.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class AcBlockGroupTest {

    @Test
    void testBlockGroups() {
        LfNetwork network = Networks.load(IeeeCdfNetworkFactory.create14(), new FirstSlackBusSelector()).get(0);
        EquationVariablePairing<AcVariableType, AcEquationType> pairing = new AcEquationVariablePairing(network);
        Map<AcVariableType, Integer> groups = new HashMap<>();
        for (AcVariableType type : AcVariableType.values()) {
            groups.put(type, pairing.getBlockGroup(type));
        }
        assertTrue(groups.get(AcVariableType.BUS_PHI) >= 0);
        assertEquals(groups.get(AcVariableType.BUS_PHI), groups.get(AcVariableType.BUS_V));
        assertTrue(groups.get(AcVariableType.DUMMY_P) >= 0);
        assertEquals(groups.get(AcVariableType.DUMMY_P), groups.get(AcVariableType.DUMMY_Q));
        assertTrue(groups.get(AcVariableType.CONV_P_AC) >= 0);
        assertEquals(groups.get(AcVariableType.CONV_P_AC), groups.get(AcVariableType.CONV_Q_AC));
        assertEquals(3, groups.values().stream().filter(g -> g >= 0).distinct().count());
        for (AcVariableType type : new AcVariableType[] {AcVariableType.SHUNT_B, AcVariableType.BRANCH_ALPHA1, AcVariableType.BRANCH_RHO1,
            AcVariableType.DC_BUS_V, AcVariableType.BUS_V_ZERO, AcVariableType.BUS_PHI_ZERO, AcVariableType.BUS_V_NEGATIVE,
            AcVariableType.BUS_PHI_NEGATIVE}) {
            assertEquals(-1, groups.get(type), type.name());
        }
    }
}
