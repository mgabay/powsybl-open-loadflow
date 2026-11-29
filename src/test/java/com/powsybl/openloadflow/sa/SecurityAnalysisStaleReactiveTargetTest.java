/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.sa;

import com.powsybl.computation.local.LocalComputationManager;
import com.powsybl.contingency.Contingency;
import com.powsybl.contingency.ContingencyContext;
import com.powsybl.contingency.GeneratorContingency;
import com.powsybl.contingency.violations.LimitViolationFilter;
import com.powsybl.ieeecdf.converter.IeeeCdfNetworkFactory;
import com.powsybl.iidm.network.Network;
import com.powsybl.loadflow.LoadFlow;
import com.powsybl.loadflow.LoadFlowParameters;
import com.powsybl.math.matrix.DenseMatrixFactory;
import com.powsybl.math.matrix.MatrixFactory;
import com.powsybl.math.matrix.SparseMatrixFactory;
import com.powsybl.openloadflow.OpenLoadFlowProvider;
import com.powsybl.openloadflow.graph.EvenShiloachGraphDecrementalConnectivityFactory;
import com.powsybl.security.SecurityAnalysisParameters;
import com.powsybl.security.SecurityAnalysisRunParameters;
import com.powsybl.security.monitor.StateMonitor;
import com.powsybl.security.results.BusResult;
import com.powsybl.security.results.PostContingencyResult;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * IEEE 118, reactive limits on. In the base case generators B32-G (-14 Mvar) and B34-G (-8 Mvar) are switched PV -> PQ
 * at their minimum reactive power (frozen as a fixed reactive injection on their bus). Losing such a generator must remove this reactive injection.
 * It does not when the contingency is the first one simulated after the base case, but it does when another
 * contingency was simulated before: the result of a contingency depends on the contingencies simulated before it.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class SecurityAnalysisStaleReactiveTargetTest {

    // Expected agreement between two independent load flow convergences (observed 1.9e-3 kV for B32-G); the defect is 4.8e-1 kV, two orders of magnitude above.
    private static final double TOLERANCE_KV = 1e-2;

    private static Map<String, Double> runSa(MatrixFactory matrixFactory, List<Contingency> contingencies, String contingencyId) {
        Network network = IeeeCdfNetworkFactory.create118();
        LoadFlowParameters lfParameters = new LoadFlowParameters().setUseReactiveLimits(true).setDistributedSlack(true);
        SecurityAnalysisParameters parameters = new SecurityAnalysisParameters().setLoadFlowParameters(lfParameters);
        Set<String> voltageLevelIds = new HashSet<>();
        network.getVoltageLevels().forEach(vl -> voltageLevelIds.add(vl.getId()));
        SecurityAnalysisRunParameters runParameters = new SecurityAnalysisRunParameters()
                .setFilter(new LimitViolationFilter())
                .setComputationManager(LocalComputationManager.getDefault())
                .setSecurityAnalysisParameters(parameters)
                .setMonitors(List.of(new StateMonitor(ContingencyContext.all(), Set.of(), voltageLevelIds, Set.of())));
        var result = new OpenSecurityAnalysisProvider(matrixFactory, new EvenShiloachGraphDecrementalConnectivityFactory<>())
                .run(network, network.getVariantManager().getWorkingVariantId(), n -> contingencies, runParameters)
                .join().getResult();
        PostContingencyResult postContingencyResult = result.getPostContingencyResults().stream()
                .filter(r -> r.getContingency().getId().equals(contingencyId))
                .findFirst().orElseThrow();
        Map<String, Double> v = new HashMap<>();
        for (BusResult busResult : postContingencyResult.getNetworkResult().getBusResults()) {
            v.put(busResult.getBusId(), busResult.getV());
        }
        return v;
    }

    /** Independent reference: plain load flow on the network without the generator (no security analysis). */
    private static Map<String, Double> runPlainLoadFlowWithoutGenerator(String generatorId) {
        Network network = IeeeCdfNetworkFactory.create118();
        network.getGenerator(generatorId).remove();
        LoadFlowParameters lfParameters = new LoadFlowParameters().setUseReactiveLimits(true).setDistributedSlack(true);
        LoadFlow.find(new OpenLoadFlowProvider(new DenseMatrixFactory()).getName()).run(network, lfParameters);
        Map<String, Double> v = new HashMap<>();
        network.getBusBreakerView().getBuses().forEach(b -> v.put(b.getId(), b.getV()));
        return v;
    }

    private static void assertSameVoltages(Map<String, Double> expected, Map<String, Double> actual) {
        assertEquals(expected.keySet(), actual.keySet());
        for (Map.Entry<String, Double> e : expected.entrySet()) {
            assertEquals(e.getValue(), actual.get(e.getKey()), TOLERANCE_KV, "voltage at bus " + e.getKey());
        }
    }

    private void check(MatrixFactory matrixFactory, String generatorId) {
        Contingency lostGenerator = new Contingency("G_" + generatorId, new GeneratorContingency(generatorId));
        Contingency otherContingency = Contingency.branch("L1-3-1");

        Map<String, Double> reference = runPlainLoadFlowWithoutGenerator(generatorId);
        Map<String, Double> afterOtherContingency = runSa(matrixFactory, List.of(otherContingency, lostGenerator), lostGenerator.getId());
        Map<String, Double> alone = runSa(matrixFactory, List.of(lostGenerator), lostGenerator.getId());

        // control: simulated second, the result is the one of a plain load flow (the reactive injection is removed)
        assertSameVoltages(reference, afterOtherContingency);
        // fails on main: simulated first, 0.48 kV difference (voltage of B32 unchanged from the base case, 132.975 kV,
        // instead of 133.457 kV): the lost generator's frozen reactive injection (-14 Mvar) is still in the system
        assertSameVoltages(reference, alone);
        assertSameVoltages(afterOtherContingency, alone);
    }

    // B32-G and B34-G are both at their minimum reactive power (PQ, frozen) in the base case
    @ParameterizedTest
    @ValueSource(strings = {"B32-G", "B34-G"})
    void testDenseLu(String generatorId) {
        check(new DenseMatrixFactory(), generatorId);
    }

    @ParameterizedTest
    @ValueSource(strings = {"B32-G", "B34-G"})
    void testKlu(String generatorId) {
        check(new SparseMatrixFactory(), generatorId);
    }
}
