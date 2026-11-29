/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow;

import com.powsybl.computation.local.LocalComputationManager;
import com.powsybl.contingency.Contingency;
import com.powsybl.contingency.ContingencyContext;
import com.powsybl.contingency.GeneratorContingency;
import com.powsybl.contingency.LoadContingency;
import com.powsybl.contingency.violations.LimitViolationFilter;
import com.powsybl.ieeecdf.converter.IeeeCdfNetworkFactory;
import com.powsybl.iidm.network.Branch;
import com.powsybl.iidm.network.Generator;
import com.powsybl.iidm.network.Network;
import com.powsybl.loadflow.LoadFlowParameters;
import com.powsybl.math.matrix.DenseMatrixFactory;
import com.powsybl.math.matrix.MatrixFactory;
import com.powsybl.openloadflow.graph.EvenShiloachGraphDecrementalConnectivityFactory;
import com.powsybl.openloadflow.lu.LuCounters;
import com.powsybl.openloadflow.sa.OpenSecurityAnalysisParameters;
import com.powsybl.openloadflow.sa.OpenSecurityAnalysisProvider;
import com.powsybl.openloadflow.sensi.OpenSensitivityAnalysisParameters;
import com.powsybl.openloadflow.sensi.OpenSensitivityAnalysisProvider;
import com.powsybl.openloadflow.util.lu.CountingBlockLuMatrixFactory;
import com.powsybl.security.SecurityAnalysisParameters;
import com.powsybl.security.SecurityAnalysisResult;
import com.powsybl.security.SecurityAnalysisRunParameters;
import com.powsybl.security.monitor.StateMonitor;
import com.powsybl.security.results.BusResult;
import com.powsybl.security.results.PostContingencyResult;
import com.powsybl.sensitivity.*;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.util.*;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Security and sensitivity analyses with the block LU solver and Jacobian structure preservation: the Jacobian of the
 * base state is factorized as the reference of the analysis (design decision D52), and the first factorization of each
 * contingency (branch outage: values and zeros changed, or a lost bus: structure mapped onto the reference one) is a
 * partial factorization relative to it. Results of the dense LU; bitwise independent of the contingency order and of
 * the thread count (requirement R17).
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class BlockLuPartialRefactorizationTest {

    /** Voltages in kV, angles in degrees: round-off of well-conditioned systems, as in BlockLuMatrixFactoryAnalysesTest. */
    private static final double STATE_TOLERANCE = 1e-10;

    /** Sensitivity values, absolute. */
    private static final double SENSITIVITY_TOLERANCE = 1e-11;

    private static LoadFlowParameters loadFlowParameters(boolean reactiveLimits) {
        LoadFlowParameters parameters = new LoadFlowParameters()
                .setUseReactiveLimits(reactiveLimits)
                .setDistributedSlack(true);
        OpenLoadFlowParameters.create(parameters).setPreserveJacobianStructure(true);
        return parameters;
    }

    private static List<Contingency> contingencies(Network network) {
        return network.getBranchStream().map(b -> Contingency.branch(b.getId())).toList();
    }

    private static SecurityAnalysisResult runSecurityAnalysis(Network network, List<Contingency> contingencies, MatrixFactory matrixFactory,
                                                              boolean reactiveLimits, int threadCount) {
        SecurityAnalysisParameters parameters = new SecurityAnalysisParameters().setLoadFlowParameters(loadFlowParameters(reactiveLimits));
        parameters.addExtension(OpenSecurityAnalysisParameters.class, new OpenSecurityAnalysisParameters().setThreadCount(threadCount));
        Set<String> voltageLevelIds = new HashSet<>();
        network.getVoltageLevels().forEach(vl -> voltageLevelIds.add(vl.getId()));
        SecurityAnalysisRunParameters runParameters = new SecurityAnalysisRunParameters()
                .setFilter(new LimitViolationFilter())
                .setComputationManager(LocalComputationManager.getDefault())
                .setSecurityAnalysisParameters(parameters)
                .setMonitors(List.of(new StateMonitor(ContingencyContext.all(), Set.of(), voltageLevelIds, Set.of())));
        return new OpenSecurityAnalysisProvider(matrixFactory, new EvenShiloachGraphDecrementalConnectivityFactory<>())
                .run(network, network.getVariantManager().getWorkingVariantId(), n -> contingencies, runParameters)
                .join()
                .getResult();
    }

    private static Map<String, BusResult> busResults(SecurityAnalysisResult result) {
        Map<String, BusResult> buses = new HashMap<>();
        result.getPostContingencyResults().forEach(r -> r.getNetworkResult().getBusResults()
                .forEach(bus -> buses.put(r.getContingency().getId() + "/" + bus.getBusId(), bus)));
        return buses;
    }

    /**
     * Every N-1 of IEEE 118 (bus losses included), with or without reactive limits: one analysis and one reference
     * factorization, a partial factorization per contingency starting from the base structure (at least 95%), the
     * results of the dense LU, and bitwise the same results in reverse order and on 3 and 8 threads.
     */
    @ParameterizedTest(name = "reactiveLimits={0}")
    @ValueSource(booleans = {false, true})
    void testSecurityAnalysis(boolean reactiveLimits) {
        Network network = IeeeCdfNetworkFactory.create118();
        List<Contingency> contingencies = contingencies(network);
        SecurityAnalysisResult expected = runSecurityAnalysis(IeeeCdfNetworkFactory.create118(), contingencies, new DenseMatrixFactory(), reactiveLimits, 1);
        CountingBlockLuMatrixFactory matrixFactory = new CountingBlockLuMatrixFactory();
        SecurityAnalysisResult actual = runSecurityAnalysis(network, contingencies, matrixFactory, reactiveLimits, 1);
        assertEquals(1, matrixFactory.getAnalyses());
        assertEquals(1, matrixFactory.sumCounters(LuCounters::getReferenceFactorizations));
        long partials = matrixFactory.sumCounters(LuCounters::getPartialFactorizations);
        assertTrue(partials >= 0.95 * contingencies.size(), partials + " partial factorizations for " + contingencies.size() + " contingencies");

        Map<String, BusResult> expectedBuses = busResults(expected);
        Map<String, BusResult> actualBuses = busResults(actual);
        assertEquals(expectedBuses.keySet(), actualBuses.keySet());
        expectedBuses.forEach((key, bus) -> {
            assertEquals(bus.getV(), actualBuses.get(key).getV(), STATE_TOLERANCE, key);
            assertEquals(bus.getAngle(), actualBuses.get(key).getAngle(), STATE_TOLERANCE, key);
        });
        Map<String, PostContingencyResult> actualById = new HashMap<>();
        actual.getPostContingencyResults().forEach(r -> actualById.put(r.getContingency().getId(), r));
        expected.getPostContingencyResults().forEach(e -> assertEquals(e.getStatus(), actualById.get(e.getContingency().getId()).getStatus()));

        List<Contingency> reversed = new ArrayList<>(contingencies);
        Collections.reverse(reversed);
        for (SecurityAnalysisResult other : List.of(runSecurityAnalysis(IeeeCdfNetworkFactory.create118(), reversed, new CountingBlockLuMatrixFactory(), reactiveLimits, 1),
                runSecurityAnalysis(IeeeCdfNetworkFactory.create118(), contingencies, new CountingBlockLuMatrixFactory(), reactiveLimits, 3),
                runSecurityAnalysis(IeeeCdfNetworkFactory.create118(), contingencies, new CountingBlockLuMatrixFactory(), reactiveLimits, 8))) {
            Map<String, BusResult> otherBuses = busResults(other);
            actualBuses.forEach((key, bus) -> {
                assertEquals(bus.getV(), otherBuses.get(key).getV(), 0, key);
                assertEquals(bus.getAngle(), otherBuses.get(key).getAngle(), 0, key);
            });
        }
    }

    /**
     * The loss of line L9-10 of IEEE 118 (and of bus 10) after the loss of line L23-24, a sequence that exposed stale
     * factors left by the previous partial factorization: its results are bitwise those of that contingency alone (the
     * blocks of U of the first path stored in the rows of the blocks below it are restored too).
     */
    @Test
    void testConsecutivePartialFactorizations() {
        Network network = IeeeCdfNetworkFactory.create118();
        Contingency first = Contingency.branch("L23-24-1");
        Contingency second = Contingency.branch("L9-10-1");
        Map<String, BusResult> alone = busResults(runSecurityAnalysis(network, List.of(second), new CountingBlockLuMatrixFactory(), false, 1));
        Map<String, BusResult> afterFirst = busResults(runSecurityAnalysis(IeeeCdfNetworkFactory.create118(), List.of(first, second),
                new CountingBlockLuMatrixFactory(), false, 1));
        assertFalse(alone.isEmpty());
        assertTrue(afterFirst.keySet().containsAll(alone.keySet()));
        alone.forEach((key, bus) -> {
            assertEquals(bus.getV(), afterFirst.get(key).getV(), 0, key);
            assertEquals(bus.getAngle(), afterFirst.get(key).getAngle(), 0, key);
        });
    }

    /**
     * Contingencies that do not change the zeros of the Jacobian (losses of generators and loads) reach the solver as
     * new values of the same matrix, while branch contingencies change its zeros: each injection contingency gives
     * bitwise the same results alone, interleaved with branch contingencies, and with 4 threads, with and without
     * reactive limits.
     */
    @ParameterizedTest(name = "reactiveLimits={0}")
    @ValueSource(booleans = {false, true})
    void testInjectionContingencies(boolean reactiveLimits) {
        Network network = IeeeCdfNetworkFactory.create118();
        List<Contingency> branches = network.getBranchStream().limit(30).map(b -> Contingency.branch(b.getId())).toList();
        List<Contingency> injections = new ArrayList<>();
        network.getGeneratorStream().forEach(g -> injections.add(new Contingency("G_" + g.getId(), new GeneratorContingency(g.getId()))));
        network.getLoadStream().limit(20).forEach(l -> injections.add(new Contingency("L_" + l.getId(), new LoadContingency(l.getId()))));
        List<Contingency> interleaved = new ArrayList<>();
        for (int k = 0; k < injections.size(); k++) {
            interleaved.add(branches.get(k % branches.size()));
            interleaved.add(injections.get(k));
        }
        Map<String, BusResult> sequence = busResults(runSecurityAnalysis(network, interleaved, new CountingBlockLuMatrixFactory(), reactiveLimits, 1));
        Map<String, BusResult> threads = busResults(runSecurityAnalysis(IeeeCdfNetworkFactory.create118(), interleaved, new CountingBlockLuMatrixFactory(), reactiveLimits, 4));
        assertEquals(sequence.keySet(), threads.keySet());
        for (Contingency injection : injections) {
            Map<String, BusResult> alone = busResults(runSecurityAnalysis(IeeeCdfNetworkFactory.create118(), List.of(injection), new CountingBlockLuMatrixFactory(), reactiveLimits, 1));
            assertFalse(alone.isEmpty(), injection.getId());
            alone.forEach((key, bus) -> {
                assertEquals(bus.getV(), sequence.get(key).getV(), 0, key);
                assertEquals(bus.getAngle(), sequence.get(key).getAngle(), 0, key);
            });
        }
        sequence.forEach((key, bus) -> {
            assertEquals(bus.getV(), threads.get(key).getV(), 0, key);
            assertEquals(bus.getAngle(), threads.get(key).getAngle(), 0, key);
        });
    }

    private static SensitivityAnalysisResult runSensitivityAnalysis(Network network, MatrixFactory matrixFactory) {
        return runSensitivityAnalysis(network, matrixFactory, contingencies(network), false, 1);
    }

    private static SensitivityAnalysisResult runSensitivityAnalysis(Network network, MatrixFactory matrixFactory, List<Contingency> contingencies,
                                                                    boolean reactiveLimits, int threadCount) {
        List<SensitivityFactor> factors = new ArrayList<>();
        for (Generator generator : network.getGeneratorStream().limit(10).toList()) {
            for (Branch<?> branch : network.getBranches()) {
                factors.add(new SensitivityFactor(SensitivityFunctionType.BRANCH_ACTIVE_POWER_1, branch.getId(), SensitivityVariableType.INJECTION_ACTIVE_POWER,
                        generator.getId(), false, ContingencyContext.all()));
            }
        }
        SensitivityAnalysisParameters parameters = new SensitivityAnalysisParameters().setLoadFlowParameters(loadFlowParameters(reactiveLimits));
        parameters.addExtension(OpenSensitivityAnalysisParameters.class, new OpenSensitivityAnalysisParameters().setThreadCount(threadCount));
        SensitivityAnalysisRunParameters runParameters = new SensitivityAnalysisRunParameters()
                .setParameters(parameters)
                .setContingencies(contingencies)
                .setComputationManager(LocalComputationManager.getDefault());
        return new SensitivityAnalysis.Runner(new OpenSensitivityAnalysisProvider(matrixFactory)).run(network, factors, runParameters);
    }

    /** Sensitivity values by factor and contingency id (pre-contingency: empty id). */
    private static Map<String, Double> sensitivityValues(SensitivityAnalysisResult result) {
        Map<String, Double> values = new HashMap<>();
        result.getValues().forEach(v -> values.put(v.getFactorIndex() + "/"
                + (v.getContingencyIndex() < 0 ? "" : result.getContingencyIds().get(v.getContingencyIndex())), v.getValue()));
        return values;
    }

    /**
     * AC sensitivity analysis with branch and generator contingencies of IEEE 118, with and without reactive limits:
     * bitwise the same values with the contingencies in reverse order and with 4 and 8 threads (requirement R17).
     */
    @ParameterizedTest(name = "reactiveLimits={0}")
    @ValueSource(booleans = {false, true})
    void testSensitivityAnalysisOrderAndThreads(boolean reactiveLimits) {
        Network network = IeeeCdfNetworkFactory.create118();
        List<Contingency> contingencies = new ArrayList<>(network.getBranchStream().limit(60).map(b -> Contingency.branch(b.getId())).toList());
        network.getGeneratorStream().limit(20).forEach(g -> contingencies.add(new Contingency("G_" + g.getId(), new GeneratorContingency(g.getId()))));
        Map<String, Double> expected = sensitivityValues(runSensitivityAnalysis(network, new CountingBlockLuMatrixFactory(), contingencies, reactiveLimits, 1));
        List<Contingency> reversed = new ArrayList<>(contingencies);
        Collections.reverse(reversed);
        List<SensitivityAnalysisResult> others = List.of(
                runSensitivityAnalysis(IeeeCdfNetworkFactory.create118(), new CountingBlockLuMatrixFactory(), reversed, reactiveLimits, 1),
                runSensitivityAnalysis(IeeeCdfNetworkFactory.create118(), new CountingBlockLuMatrixFactory(), contingencies, reactiveLimits, 4),
                runSensitivityAnalysis(IeeeCdfNetworkFactory.create118(), new CountingBlockLuMatrixFactory(), contingencies, reactiveLimits, 8));
        for (SensitivityAnalysisResult other : others) {
            Map<String, Double> values = sensitivityValues(other);
            assertEquals(expected.keySet(), values.keySet());
            expected.forEach((key, value) -> assertEquals(value, values.get(key), 0, key));
        }
    }

    /**
     * AC sensitivity analysis with every N-1 of IEEE 118: partial factorizations, values of the dense LU.
     */
    @Test
    void testSensitivityAnalysis() {
        SensitivityAnalysisResult expected = runSensitivityAnalysis(IeeeCdfNetworkFactory.create118(), new DenseMatrixFactory());
        CountingBlockLuMatrixFactory matrixFactory = new CountingBlockLuMatrixFactory();
        SensitivityAnalysisResult actual = runSensitivityAnalysis(IeeeCdfNetworkFactory.create118(), matrixFactory);
        assertEquals(1, matrixFactory.getAnalyses());
        assertTrue(matrixFactory.sumCounters(LuCounters::getPartialFactorizations) > 0);
        assertEquals(expected.getValues().size(), actual.getValues().size());
        for (int k = 0; k < expected.getValues().size(); k++) {
            SensitivityValue e = expected.getValues().get(k);
            SensitivityValue a = actual.getValues().get(k);
            assertEquals(e.getValue(), a.getValue(), SENSITIVITY_TOLERANCE, "factor " + e.getFactorIndex() + " contingency " + e.getContingencyIndex());
        }
    }
}
