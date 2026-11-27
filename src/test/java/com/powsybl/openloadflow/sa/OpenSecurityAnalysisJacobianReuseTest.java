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
import com.powsybl.contingency.violations.LimitViolation;
import com.powsybl.ieeecdf.converter.IeeeCdfNetworkFactory;
import com.powsybl.iidm.network.Identifiable;
import com.powsybl.iidm.network.Network;
import com.powsybl.math.matrix.DenseMatrixFactory;
import com.powsybl.math.matrix.MatrixFactory;
import com.powsybl.math.matrix.SparseMatrixFactory;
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
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;
import org.mockito.Mockito;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ForkJoinPool;
import java.util.function.Function;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Security analysis results do not depend on the reuse of the base case Jacobian matrix and LU decomposition between
 * contingencies: a contingency gives exactly the same results whatever the contingencies simulated before it in the
 * same thread, i.e. alone (as without reuse), in another order, or with several threads.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class OpenSecurityAnalysisJacobianReuseTest {

    private static final String SPARSE = "sparse";

    /**
     * IEEE 14 with narrow reactive limits on the generator of bus 6, which switches to PQ during the base case load
     * flow: the converged base case structure, restored after each contingency, differs from the first one.
     */
    private static Network createNetwork() {
        Network network = IeeeCdfNetworkFactory.create14();
        network.getGenerator("B6-G").newMinMaxReactiveLimits().setMinQ(-6).setMaxQ(6).add();
        return network;
    }

    /**
     * Contingencies alternating losses of buses (8, 3 and 12) and outages of meshed branches (without reactive limit
     * switching), so that the base case structure is restored after each bus loss, including in each thread when they
     * are split between 3 threads.
     */
    private static List<Contingency> createContingencies() {
        return List.of(
                Contingency.line("L7-8-1"),
                Contingency.line("L2-5-1"),
                new Contingency("Bus3Loss", new BranchContingency("L2-3-1"), new BranchContingency("L3-4-1")),
                Contingency.line("L9-10-1"),
                new Contingency("Bus12Loss", new BranchContingency("L6-12-1"), new BranchContingency("L12-13-1")),
                Contingency.line("L13-14-1"));
    }

    private static List<Contingency> busLossContingencies() {
        List<Contingency> contingencies = createContingencies();
        return List.of(contingencies.get(0), contingencies.get(2), contingencies.get(4));
    }

    private static MatrixFactory createMatrixFactory(String name) {
        return SPARSE.equals(name) ? new SparseMatrixFactory() : new DenseMatrixFactory();
    }

    private static SecurityAnalysisResult runSecurityAnalysis(Network network, List<Contingency> contingencies, MatrixFactory matrixFactory,
                                                              boolean dc, int threadCount) {
        SecurityAnalysisParameters parameters = new SecurityAnalysisParameters();
        parameters.getLoadFlowParameters().setDc(dc);
        parameters.addExtension(OpenSecurityAnalysisParameters.class, new OpenSecurityAnalysisParameters().setThreadCount(threadCount));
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

    private static void assertSameNetworkResults(NetworkResult expected, NetworkResult actual) {
        assertEquals(expected.getBusResults().size(), actual.getBusResults().size());
        for (BusResult expectedBus : expected.getBusResults()) {
            BusResult actualBus = actual.getBusResult(expectedBus.getBusId());
            assertEquals(expectedBus.getV(), actualBus.getV(), 0);
            assertEquals(expectedBus.getAngle(), actualBus.getAngle(), 0);
        }
        assertEquals(expected.getBranchResults().size(), actual.getBranchResults().size());
        for (BranchResult expectedBranch : expected.getBranchResults()) {
            BranchResult actualBranch = actual.getBranchResult(expectedBranch.getBranchId());
            assertEquals(expectedBranch.getP1(), actualBranch.getP1(), 0);
            assertEquals(expectedBranch.getQ1(), actualBranch.getQ1(), 0);
            assertEquals(expectedBranch.getI1(), actualBranch.getI1(), 0);
            assertEquals(expectedBranch.getP2(), actualBranch.getP2(), 0);
            assertEquals(expectedBranch.getQ2(), actualBranch.getQ2(), 0);
            assertEquals(expectedBranch.getI2(), actualBranch.getI2(), 0);
        }
    }

    private static void assertSameViolations(List<LimitViolation> expected, List<LimitViolation> actual) {
        assertEquals(expected.size(), actual.size());
        for (int i = 0; i < expected.size(); i++) {
            assertEquals(expected.get(i).getSubjectId(), actual.get(i).getSubjectId());
            assertEquals(expected.get(i).getLimitType(), actual.get(i).getLimitType());
            assertEquals(expected.get(i).getValue(), actual.get(i).getValue(), 0);
        }
    }

    /**
     * Exact comparison of the post contingency results of the contingencies of {@code actual} with the ones of
     * {@code expected}.
     */
    private static void assertSamePostContingencyResults(SecurityAnalysisResult expected, SecurityAnalysisResult actual) {
        Map<String, PostContingencyResult> expectedById = expected.getPostContingencyResults().stream()
                .collect(Collectors.toMap(r -> r.getContingency().getId(), Function.identity()));
        assertFalse(actual.getPostContingencyResults().isEmpty());
        for (PostContingencyResult actualResult : actual.getPostContingencyResults()) {
            PostContingencyResult expectedResult = expectedById.get(actualResult.getContingency().getId());
            assertNotNull(expectedResult);
            assertEquals(expectedResult.getStatus(), actualResult.getStatus());
            assertSameNetworkResults(expectedResult.getNetworkResult(), actualResult.getNetworkResult());
            assertSameViolations(expectedResult.getLimitViolationsResult().getLimitViolations(), actualResult.getLimitViolationsResult().getLimitViolations());
        }
    }

    private static Stream<Arguments> factoriesAndModels() {
        return Stream.of(
                Arguments.of("dense", false),
                Arguments.of(SPARSE, false),
                Arguments.of("dense", true),
                Arguments.of(SPARSE, true));
    }

    @ParameterizedTest(name = "{0} dc={1}")
    @MethodSource("factoriesAndModels")
    void testSameResultsWhateverPreviousContingencies(String factoryName, boolean dc) {
        Network network = createNetwork();
        List<Contingency> contingencies = createContingencies();
        SecurityAnalysisResult result = runSecurityAnalysis(network, contingencies, createMatrixFactory(factoryName), dc, 1);
        assertEquals(contingencies.size(), result.getPostContingencyResults().size());

        // each contingency alone: no previous contingency, so no reuse of the base case after a structure change
        for (Contingency contingency : contingencies) {
            assertSamePostContingencyResults(result, runSecurityAnalysis(network, List.of(contingency), createMatrixFactory(factoryName), dc, 1));
        }

        // reverse order
        List<Contingency> reversed = new ArrayList<>(contingencies);
        Collections.reverse(reversed);
        assertSamePostContingencyResults(result, runSecurityAnalysis(network, reversed, createMatrixFactory(factoryName), dc, 1));

        // contingencies split between 3 threads, each one with a bus loss followed by a branch outage
        SecurityAnalysisResult multiThreadResult = runSecurityAnalysis(network, contingencies, createMatrixFactory(factoryName), dc, 3);
        assertEquals(contingencies.size(), multiThreadResult.getPostContingencyResults().size());
        assertSamePostContingencyResults(result, multiThreadResult);
        assertSameNetworkResults(result.getPreContingencyResult().getNetworkResult(), multiThreadResult.getPreContingencyResult().getNetworkResult());
    }

    /**
     * After a bus loss, the restoration of the base case followed by a branch outage reuses the base case LU
     * decomposition: the meshed branch outages cost no full decomposition, also in each thread of a multi-threaded
     * analysis. This requires the reference structure to be the converged base case one, not the first one, which has
     * been changed by the reactive limits during the base case load flow.
     */
    @ParameterizedTest
    @ValueSource(strings = {"dense", SPARSE})
    void testNoFullDecompositionAfterRestoration(String factoryName) {
        Network network = createNetwork();
        for (int threadCount : new int[] {1, 3}) {
            CountingMatrixFactory allContingencies = new CountingMatrixFactory(createMatrixFactory(factoryName));
            runSecurityAnalysis(network, createContingencies(), allContingencies, false, threadCount);
            CountingMatrixFactory busLossesOnly = new CountingMatrixFactory(createMatrixFactory(factoryName));
            runSecurityAnalysis(network, busLossContingencies(), busLossesOnly, false, threadCount);

            assertEquals(busLossesOnly.getDecompositions(), allContingencies.getDecompositions());
            // reuse after each bus loss, plus the meshed branch outages (values only)
            assertTrue(allContingencies.getUpdatesWithoutPivotReuse() >= busLossesOnly.getUpdatesWithoutPivotReuse() + 3);
            // all LU decompositions, kept or not, are released
            assertEquals(allContingencies.getDecompositions(), allContingencies.getCloses());
        }
    }
}
