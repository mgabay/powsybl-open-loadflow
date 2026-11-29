/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.ac;

import com.powsybl.iidm.network.Network;
import com.powsybl.loadflow.LoadFlowParameters;
import com.powsybl.math.matrix.DenseMatrixFactory;
import com.powsybl.openloadflow.OpenLoadFlowParameters;
import com.powsybl.openloadflow.ac.equations.AcStateVectorUtil;
import com.powsybl.openloadflow.ac.solver.AcSolverStatus;
import com.powsybl.openloadflow.equations.JacobianSolverLayoutTestUtil;
import com.powsybl.openloadflow.graph.EvenShiloachGraphDecrementalConnectivityFactory;
import com.powsybl.openloadflow.network.LfNetwork;
import com.powsybl.openloadflow.network.SlackBusSelectionMode;
import com.powsybl.openloadflow.network.impl.Networks;
import com.powsybl.openloadflow.network.util.UniformValueVoltageInitializer;
import com.powsybl.openloadflow.test.networks.ZeroImpedanceNetworkFactory;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Branch outages on a network with a zero impedance subnetwork: the entries of the inactive terms of a disabled
 * branch are kept in the Jacobian with a zero value, and no pair must be accepted on them when the pairing is
 * computed, so that no paired diagonal given to the solver is zero.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class AcPairingBranchOutageTest {

    private static Network createNetwork() {
        // same network as OpenSecurityAnalysisTest.testZeroImpedanceBranchViolations
        Network network = ZeroImpedanceNetworkFactory.createWith3BusesNonImpedantSubNetwork();
        network.newLine()
                .setId("l54")
                .setBus1("b5")
                .setConnectableBus1("b5")
                .setBus2("b4")
                .setConnectableBus2("b4")
                .setR(0)
                .setX(0.1)
                .add();
        return network;
    }

    private static AcLoadFlowParameters createParameters(Network network) {
        LoadFlowParameters parameters = new LoadFlowParameters().setUseReactiveLimits(false).setDistributedSlack(false);
        OpenLoadFlowParameters parametersExt = OpenLoadFlowParameters.create(parameters)
                .setJacobianNaturalPairing(OpenLoadFlowParameters.JacobianNaturalPairingMode.ENABLED)
                // the pairing of each structure is observed: not replaced by the mapping onto the reference structure
                .setPreserveJacobianStructure(false)
                .setSlackBusSelectionMode(SlackBusSelectionMode.NAME)
                .setSlackBusId("b6_vl_0")
                .setLowImpedanceBranchMode(OpenLoadFlowParameters.LowImpedanceBranchMode.REPLACE_BY_ZERO_IMPEDANCE_LINE);
        return OpenLoadFlowParameters.createAcParameters(network, parameters, parametersExt,
                new DenseMatrixFactory(), new EvenShiloachGraphDecrementalConnectivityFactory<>());
    }

    /**
     * Branch disabled before the first structure: the pairing is computed with the entries of its inactive terms.
     */
    @Test
    void testBranchDisabledBeforeFirstStructure() {
        Network network = createNetwork();
        AcLoadFlowParameters acParameters = createParameters(network);
        LfNetwork lfNetwork = Networks.load(network, acParameters.getNetworkParameters()).get(0);
        lfNetwork.getBranchById("l54").setDisabled(true);
        try (AcLoadFlowContext context = new AcLoadFlowContext(lfNetwork, acParameters)) {
            var equationSystem = context.getEquationSystem();
            AcStateVectorUtil.initStateVector(lfNetwork, equationSystem, new UniformValueVoltageInitializer());
            // getPairing fails with "zero pivot proposed for ..." if a paired diagonal entry is zero
            assertNotNull(JacobianSolverLayoutTestUtil.getPairing(context.getJacobianMatrix(), equationSystem));
        }
    }

    /**
     * Contingency (branch disabled: values change only) followed by a structure change (PV to PQ switch of a
     * generator bus, as the reactive limits outer loop does): the pairing is recomputed with the dead entries.
     */
    @Test
    void testStructureChangeAfterBranchOutage() {
        Network network = createNetwork();
        AcLoadFlowParameters acParameters = createParameters(network);
        LfNetwork lfNetwork = Networks.load(network, acParameters.getNetworkParameters()).get(0);
        try (AcLoadFlowContext context = new AcLoadFlowContext(lfNetwork, acParameters)) {
            var equationSystem = context.getEquationSystem();
            assertEquals(AcSolverStatus.CONVERGED, new AcloadFlowEngine(context).run().getSolverStatus());
            assertNotNull(JacobianSolverLayoutTestUtil.getPairing(context.getJacobianMatrix(), equationSystem));
            lfNetwork.getBranchById("l54").setDisabled(true);
            assertEquals(AcSolverStatus.CONVERGED, new AcloadFlowEngine(context).run().getSolverStatus());
            assertNotNull(JacobianSolverLayoutTestUtil.getPairing(context.getJacobianMatrix(), equationSystem), "after outage of l54");
            // remedial action of the security analysis test: l12 opened
            lfNetwork.getBranchById("l12").setDisabled(true);
            lfNetwork.getBusById("b1_vl_0").setDisabled(true); // b1 is lost
            assertEquals(AcSolverStatus.CONVERGED, new AcloadFlowEngine(context).run().getSolverStatus());
            assertNotNull(JacobianSolverLayoutTestUtil.getPairing(context.getJacobianMatrix(), equationSystem));
        }
    }
}
