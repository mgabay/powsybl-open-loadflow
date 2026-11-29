/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.sa;

import com.powsybl.computation.ComputationManager;
import com.powsybl.contingency.BranchContingency;
import com.powsybl.contingency.Contingency;
import com.powsybl.contingency.ContingencyContext;
import com.powsybl.ieeecdf.converter.IeeeCdfNetworkFactory;
import com.powsybl.iidm.network.Network;
import com.powsybl.iidm.network.VoltageLevel;
import com.powsybl.math.matrix.DenseMatrixFactory;
import com.powsybl.openloadflow.OpenLoadFlowParameters;
import com.powsybl.openloadflow.graph.EvenShiloachGraphDecrementalConnectivityFactory;
import com.powsybl.security.SecurityAnalysisParameters;
import com.powsybl.security.SecurityAnalysisResult;
import com.powsybl.security.SecurityAnalysisRunParameters;
import com.powsybl.security.monitor.StateMonitor;
import com.powsybl.security.results.BranchResult;
import com.powsybl.security.results.BusResult;
import com.powsybl.security.results.PostContingencyResult;
import org.junit.jupiter.api.Test;
import org.mockito.Mockito;

import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.concurrent.ForkJoinPool;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Two identical security analyses (same network data, same parameters, same JVM) must give bit for bit the same
 * results, in particular for contingencies that isolate several buses (their lost active power is a sum over a set of
 * buses).
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class ContingencyDeterminismTest {

    private static final int RUNS = 20;

    private static Contingency busLoss(String id, String... lines) {
        return new Contingency(id, Stream.of(lines).map(BranchContingency::new).collect(Collectors.toList()));
    }

    private static SecurityAnalysisResult run(Contingency contingency, boolean dc) {
        Network network = IeeeCdfNetworkFactory.create14();
        SecurityAnalysisParameters parameters = new SecurityAnalysisParameters();
        parameters.getLoadFlowParameters().setDc(dc);
        OpenLoadFlowParameters.create(parameters.getLoadFlowParameters());
        ComputationManager computationManager = Mockito.mock(ComputationManager.class);
        Mockito.when(computationManager.getExecutor()).thenReturn(ForkJoinPool.commonPool());
        Set<String> branchIds = new HashSet<>();
        network.getBranchStream().forEach(b -> branchIds.add(b.getId()));
        Set<String> voltageLevelIds = network.getVoltageLevelStream().map(VoltageLevel::getId).collect(Collectors.toSet());
        SecurityAnalysisRunParameters runParameters = new SecurityAnalysisRunParameters()
                .setComputationManager(computationManager)
                .setSecurityAnalysisParameters(parameters)
                .setMonitors(List.of(new StateMonitor(ContingencyContext.all(), branchIds, voltageLevelIds, Collections.emptySet())));
        return new OpenSecurityAnalysisProvider(new DenseMatrixFactory(), new EvenShiloachGraphDecrementalConnectivityFactory<>())
                .run(network, network.getVariantManager().getWorkingVariantId(), n -> List.of(contingency), runParameters)
                .join()
                .getResult();
    }

    private static void assertIdentical(PostContingencyResult expected, PostContingencyResult actual, String context) {
        assertEquals(expected.getStatus(), actual.getStatus(), context);
        for (BusResult e : expected.getNetworkResult().getBusResults()) {
            BusResult a = actual.getNetworkResult().getBusResult(e.getBusId());
            // exact comparison: same inputs and same algorithm must give the same bits
            assertEquals(e.getV(), a.getV(), 0.0, context + " v " + e.getBusId());
            assertEquals(e.getAngle(), a.getAngle(), 0.0, context + " angle " + e.getBusId());
        }
        for (BranchResult e : expected.getNetworkResult().getBranchResults()) {
            BranchResult a = actual.getNetworkResult().getBranchResult(e.getBranchId());
            assertEquals(e.getP1(), a.getP1(), 0.0, context + " p1 " + e.getBranchId());
            assertEquals(e.getQ1(), a.getQ1(), 0.0, context + " q1 " + e.getBranchId());
            assertEquals(e.getP2(), a.getP2(), 0.0, context + " p2 " + e.getBranchId());
        }
    }

    private static void assertRepeatable(Contingency contingency, boolean dc) {
        PostContingencyResult reference = run(contingency, dc).getPostContingencyResults().get(0);
        for (int i = 1; i < RUNS; i++) {
            assertIdentical(reference, run(contingency, dc).getPostContingencyResults().get(0), contingency.getId() + " run " + i);
        }
    }

    /**
     * Control: a contingency isolating two buses is repeatable.
     */
    @Test
    void testTwoBusesIsolatedAc() {
        assertRepeatable(busLoss("Island1314", "L6-13-1", "L12-13-1", "L9-14-1"), false);
    }

    /**
     * The contingency isolates three load buses (12, 13 and 14).
     */
    @Test
    void testThreeBusesIsolatedAc() {
        assertRepeatable(busLoss("Island121314", "L6-12-1", "L6-13-1", "L9-14-1"), false);
    }

    @Test
    void testThreeBusesIsolatedDc() {
        assertRepeatable(busLoss("Island121314", "L6-12-1", "L6-13-1", "L9-14-1"), true);
    }
}
