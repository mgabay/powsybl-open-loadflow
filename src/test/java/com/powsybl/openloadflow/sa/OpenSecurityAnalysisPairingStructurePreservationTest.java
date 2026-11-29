/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.sa;

import com.powsybl.computation.ComputationManager;
import com.powsybl.contingency.Contingency;
import com.powsybl.contingency.ContingencyContext;
import com.powsybl.ieeecdf.converter.IeeeCdfNetworkFactory;
import com.powsybl.iidm.network.Bus;
import com.powsybl.iidm.network.Identifiable;
import com.powsybl.iidm.network.Network;
import com.powsybl.loadflow.LoadFlowParameters;
import com.powsybl.math.matrix.SparseMatrixFactory;
import com.powsybl.openloadflow.OpenLoadFlowParameters;
import com.powsybl.openloadflow.OpenLoadFlowParameters.JacobianNaturalPairingMode;
import com.powsybl.openloadflow.graph.EvenShiloachGraphDecrementalConnectivityFactory;
import com.powsybl.openloadflow.test.CountingMatrixFactory;
import com.powsybl.security.SecurityAnalysisParameters;
import com.powsybl.security.SecurityAnalysisResult;
import com.powsybl.security.SecurityAnalysisRunParameters;
import com.powsybl.security.monitor.StateMonitor;
import com.powsybl.security.results.BranchResult;
import com.powsybl.security.results.BusResult;
import com.powsybl.security.results.NetworkResult;
import com.powsybl.security.results.PostContingencyResult;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.mockito.Mockito;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ForkJoinPool;
import java.util.function.Function;
import java.util.function.Supplier;
import java.util.stream.Collectors;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Security analyses with KLU, the Jacobian structure preservation and the natural pairing in AUTO mode (the configuration
 * used for experiments), compared with the analyses without both: same statuses and results within rounding tolerances,
 * with fewer full LU decompositions, the contingencies losing buses being mapped onto the paired base case structure.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class OpenSecurityAnalysisPairingStructurePreservationTest {

    // 1e-6 pu, 1e-6 rad and 1e-4 MW: 100 times below the default Newton-Raphson stopping criterion, while the pairing and
    // the mapping only change the Newton-Raphson steps by rounding errors (other pivot sequences)
    private static final double V_TOLERANCE = 1e-6;
    private static final double ANGLE_TOLERANCE = Math.toDegrees(1e-6);
    private static final double POWER_TOLERANCE = 1e-4;

    private static SecurityAnalysisResult run(Network network, List<Contingency> contingencies, CountingMatrixFactory matrixFactory,
                                              boolean preserveJacobianStructure, JacobianNaturalPairingMode pairingMode) {
        LoadFlowParameters loadFlowParameters = new LoadFlowParameters();
        OpenLoadFlowParameters.create(loadFlowParameters)
                .setPreserveJacobianStructure(preserveJacobianStructure)
                .setJacobianNaturalPairing(pairingMode);
        SecurityAnalysisParameters parameters = new SecurityAnalysisParameters();
        parameters.setLoadFlowParameters(loadFlowParameters);
        Set<String> branchIds = network.getBranchStream().map(Identifiable::getId).collect(Collectors.toSet());
        Set<String> voltageLevelIds = network.getVoltageLevelStream().map(Identifiable::getId).collect(Collectors.toSet());
        ComputationManager computationManager = Mockito.mock(ComputationManager.class);
        Mockito.when(computationManager.getExecutor()).thenReturn(ForkJoinPool.commonPool());
        SecurityAnalysisRunParameters runParameters = new SecurityAnalysisRunParameters()
                .setComputationManager(computationManager)
                .setSecurityAnalysisParameters(parameters)
                .setMonitors(List.of(new StateMonitor(ContingencyContext.all(), branchIds, voltageLevelIds, Collections.emptySet())));
        return new OpenSecurityAnalysisProvider(matrixFactory, new EvenShiloachGraphDecrementalConnectivityFactory<>())
                .run(network, network.getVariantManager().getWorkingVariantId(), n -> contingencies, runParameters)
                .join()
                .getResult();
    }

    /**
     * Contingencies of the branches of the buses connected by a single branch, without generator (the bus is lost), and of
     * the first meshed branches (no structure change).
     */
    private static List<Contingency> createContingencies(Network network) {
        List<Contingency> contingencies = new ArrayList<>();
        for (Bus bus : network.getBusBreakerView().getBuses()) {
            List<String> branches = network.getBranchStream()
                    .filter(b -> b.getTerminal1().getBusBreakerView().getBus() == bus || b.getTerminal2().getBusBreakerView().getBus() == bus)
                    .map(Identifiable::getId)
                    .toList();
            if (branches.size() == 1 && bus.getGeneratorStream().findAny().isEmpty()) {
                contingencies.add(Contingency.branch(branches.getFirst()));
            }
        }
        assertFalse(contingencies.isEmpty());
        network.getLineStream().limit(5).forEach(line -> contingencies.add(Contingency.branch(line.getId())));
        return contingencies;
    }

    private static void assertCloseNetworkResults(NetworkResult expected, NetworkResult actual, String context) {
        assertEquals(expected.getBusResults().size(), actual.getBusResults().size(), context);
        for (BusResult expectedBus : expected.getBusResults()) {
            BusResult actualBus = actual.getBusResult(expectedBus.getBusId());
            assertNotNull(actualBus, context);
            // relative to the voltage itself, close to the per unit difference
            assertEquals(1, actualBus.getV() / expectedBus.getV(), V_TOLERANCE, context + " " + expectedBus.getBusId());
            assertEquals(expectedBus.getAngle(), actualBus.getAngle(), ANGLE_TOLERANCE, context + " " + expectedBus.getBusId());
        }
        assertEquals(expected.getBranchResults().size(), actual.getBranchResults().size(), context);
        for (BranchResult expectedBranch : expected.getBranchResults()) {
            BranchResult actualBranch = actual.getBranchResult(expectedBranch.getBranchId());
            assertNotNull(actualBranch, context);
            String message = context + " " + expectedBranch.getBranchId();
            assertEquals(expectedBranch.getP1(), actualBranch.getP1(), POWER_TOLERANCE, message);
            assertEquals(expectedBranch.getQ1(), actualBranch.getQ1(), POWER_TOLERANCE, message);
            assertEquals(expectedBranch.getP2(), actualBranch.getP2(), POWER_TOLERANCE, message);
            assertEquals(expectedBranch.getQ2(), actualBranch.getQ2(), POWER_TOLERANCE, message);
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"IEEE30", "IEEE118", "IEEE300"})
    void testSameResultsAsWithoutPreservationAndPairing(String networkName) {
        Supplier<Network> networkSupplier = switch (networkName) {
            case "IEEE30" -> IeeeCdfNetworkFactory::create30;
            case "IEEE118" -> IeeeCdfNetworkFactory::create118;
            default -> IeeeCdfNetworkFactory::create300;
        };
        Network network = networkSupplier.get();
        List<Contingency> contingencies = createContingencies(network);
        CountingMatrixFactory withoutFactory = new CountingMatrixFactory(new SparseMatrixFactory());
        SecurityAnalysisResult expected = run(network, contingencies, withoutFactory, false, JacobianNaturalPairingMode.DISABLED);
        CountingMatrixFactory withFactory = new CountingMatrixFactory(new SparseMatrixFactory());
        SecurityAnalysisResult actual = run(network, contingencies, withFactory, true, JacobianNaturalPairingMode.AUTO);

        assertEquals(expected.getPreContingencyResult().getStatus(), actual.getPreContingencyResult().getStatus());
        assertCloseNetworkResults(expected.getPreContingencyResult().getNetworkResult(), actual.getPreContingencyResult().getNetworkResult(), "pre-contingency");
        Map<String, PostContingencyResult> expectedById = expected.getPostContingencyResults().stream()
                .collect(Collectors.toMap(r -> r.getContingency().getId(), Function.identity()));
        assertEquals(contingencies.size(), actual.getPostContingencyResults().size());
        for (PostContingencyResult actualResult : actual.getPostContingencyResults()) {
            String id = actualResult.getContingency().getId();
            PostContingencyResult expectedResult = expectedById.get(id);
            assertEquals(expectedResult.getStatus(), actualResult.getStatus(), id);
            assertCloseNetworkResults(expectedResult.getNetworkResult(), actualResult.getNetworkResult(), id);
            assertEquals(expectedResult.getLimitViolationsResult().getLimitViolations().size(),
                    actualResult.getLimitViolationsResult().getLimitViolations().size(), id);
        }
        // the losses of buses are mapped onto the base case structure instead of fully decomposed
        assertTrue(withFactory.getDecompositions() < withoutFactory.getDecompositions(),
                withFactory.getDecompositions() + " decompositions with, " + withoutFactory.getDecompositions() + " without");
    }
}
