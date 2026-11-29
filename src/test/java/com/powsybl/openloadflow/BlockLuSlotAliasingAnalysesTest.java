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
import com.powsybl.contingency.violations.LimitViolationFilter;
import com.powsybl.ieeecdf.converter.IeeeCdfNetworkFactory;
import com.powsybl.iidm.network.Branch;
import com.powsybl.iidm.network.Bus;
import com.powsybl.iidm.network.Generator;
import com.powsybl.iidm.network.Network;
import com.powsybl.loadflow.LoadFlow;
import com.powsybl.loadflow.LoadFlowParameters;
import com.powsybl.loadflow.LoadFlowResult;
import com.powsybl.math.matrix.DenseMatrixFactory;
import com.powsybl.math.matrix.MatrixFactory;
import com.powsybl.openloadflow.graph.EvenShiloachGraphDecrementalConnectivityFactory;
import com.powsybl.openloadflow.network.SlackBusSelectionMode;
import com.powsybl.openloadflow.sa.OpenSecurityAnalysisParameters;
import com.powsybl.openloadflow.sa.OpenSecurityAnalysisProvider;
import com.powsybl.openloadflow.sensi.OpenSensitivityAnalysisProvider;
import com.powsybl.openloadflow.test.networks.VoltageControlNetworkFactory;
import com.powsybl.openloadflow.util.lu.CountingBlockLuMatrixFactory;
import com.powsybl.security.SecurityAnalysisParameters;
import com.powsybl.security.SecurityAnalysisResult;
import com.powsybl.security.SecurityAnalysisRunParameters;
import com.powsybl.security.monitor.StateMonitor;
import com.powsybl.security.results.BusResult;
import com.powsybl.security.results.PostContingencyResult;
import com.powsybl.sensitivity.*;
import org.junit.jupiter.api.Test;

import java.util.*;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Whole analyses with the block LU solver and Jacobian structure preservation, where buses switch between voltage
 * control and reactive power balance (reactive limits of IEEE 118, also during contingencies, some of them losing a
 * bus): every structure is solved with the symbolic analysis of the first one (the reactive power balance of a bus
 * takes the column of its voltage target and conversely, C3), with the results of the dense LU.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class BlockLuSlotAliasingAnalysesTest {

    /** Voltages in kV, angles in degrees: round-off of well-conditioned systems, as in BlockLuMatrixFactoryAnalysesTest. */
    private static final double STATE_TOLERANCE = 1e-10;

    /** Sensitivity values, absolute. */
    private static final double SENSITIVITY_TOLERANCE = 1e-11;

    private static LoadFlowParameters loadFlowParameters(boolean preserveStructure) {
        LoadFlowParameters parameters = new LoadFlowParameters()
                .setUseReactiveLimits(true)
                .setDistributedSlack(true);
        OpenLoadFlowParameters.create(parameters).setPreserveJacobianStructure(preserveStructure);
        return parameters;
    }

    private static void assertSameBuses(Network expected, Network actual) {
        for (Bus bus : expected.getBusView().getBuses()) {
            Bus other = actual.getBusView().getBus(bus.getId());
            assertEquals(bus.getV(), other.getV(), STATE_TOLERANCE, bus.getId());
            assertEquals(bus.getAngle(), other.getAngle(), STATE_TOLERANCE, bus.getId());
        }
    }

    /**
     * Load flow: PV/PQ switches without a new analysis (several without structure preservation).
     */
    @Test
    void testLoadFlow() {
        Network expected = IeeeCdfNetworkFactory.create118();
        LoadFlowResult expectedResult = new LoadFlow.Runner(new OpenLoadFlowProvider(new DenseMatrixFactory())).run(expected, loadFlowParameters(false));

        CountingBlockLuMatrixFactory withoutPreservation = new CountingBlockLuMatrixFactory();
        new LoadFlow.Runner(new OpenLoadFlowProvider(withoutPreservation)).run(IeeeCdfNetworkFactory.create118(), loadFlowParameters(false));
        assertTrue(withoutPreservation.getAnalyses() > 1); // PV/PQ switches

        Network actual = IeeeCdfNetworkFactory.create118();
        CountingBlockLuMatrixFactory matrixFactory = new CountingBlockLuMatrixFactory();
        LoadFlowResult actualResult = new LoadFlow.Runner(new OpenLoadFlowProvider(matrixFactory)).run(actual, loadFlowParameters(true));
        assertEquals(1, matrixFactory.getAnalyses());
        assertTrue(matrixFactory.getMatrices() > 1); // a matrix per structure with an equation in the place of another
        LoadFlowResult.ComponentResult e = expectedResult.getComponentResults().getFirst();
        LoadFlowResult.ComponentResult a = actualResult.getComponentResults().getFirst();
        assertEquals(LoadFlowResult.ComponentResult.Status.CONVERGED, a.getStatus());
        assertEquals(e.getIterationCount(), a.getIterationCount());
        assertSameBuses(expected, actual);
    }

    private static int runRemoteVoltageControl(Network network, MatrixFactory matrixFactory) {
        LoadFlowParameters parameters = new LoadFlowParameters().setUseReactiveLimits(true).setDistributedSlack(false);
        OpenLoadFlowParameters.create(parameters)
                .setSlackBusSelectionMode(SlackBusSelectionMode.MOST_MESHED)
                .setVoltageRemoteControl(true)
                .setPreserveJacobianStructure(true);
        LoadFlowResult result = new LoadFlow.Runner(new OpenLoadFlowProvider(matrixFactory)).run(network, parameters);
        assertTrue(result.isFullyConverged());
        return result.getComponentResults().getFirst().getIterationCount();
    }

    /**
     * Shared remote voltage control of bus b4 by three generators (step-up transformers), one of them reaching its
     * reactive limit: the reactive power balance of its bus takes the column of its reactive power distribution, no
     * new analysis. When the generator reaching its limit is the first controller, the one whose voltage the
     * controlled bus is paired with, the remote control pairing changes: a new analysis (power-systems spec of C3,
     * cause SLOT_CONFLICT or EQUATION_ADDED), and the same results anyway.
     */
    @Test
    void testRemoteVoltageControlWithControllerAtLimit() {
        for (String limited : new String[] {"g3", "g1"}) {
            Network expected = VoltageControlNetworkFactory.createWithGeneratorRemoteControl();
            Network actual = VoltageControlNetworkFactory.createWithGeneratorRemoteControl();
            for (Network network : List.of(expected, actual)) {
                network.getGenerator(limited).newMinMaxReactiveLimits().setMinQ(-50).setMaxQ(50).add();
            }
            int expectedIterations = runRemoteVoltageControl(expected, new DenseMatrixFactory());
            CountingBlockLuMatrixFactory matrixFactory = new CountingBlockLuMatrixFactory();
            assertEquals(expectedIterations, runRemoteVoltageControl(actual, matrixFactory));
            assertEquals(-50, actual.getGenerator(limited).getTerminal().getQ(), 1e-6);
            assertSameBuses(expected, actual);
            assertEquals("g3".equals(limited) ? 1 : 2, matrixFactory.getAnalyses(), limited);
        }
    }

    private static SecurityAnalysisResult runSecurityAnalysis(Network network, MatrixFactory matrixFactory, boolean preserveStructure) {
        List<Contingency> contingencies = network.getBranchStream().map(b -> Contingency.branch(b.getId())).toList();
        return runSecurityAnalysis(network, contingencies, matrixFactory, preserveStructure, 1);
    }

    private static SecurityAnalysisResult runSecurityAnalysis(Network network, List<Contingency> contingencies, MatrixFactory matrixFactory,
                                                              boolean preserveStructure, int threadCount) {
        SecurityAnalysisParameters saParameters = new SecurityAnalysisParameters().setLoadFlowParameters(loadFlowParameters(preserveStructure));
        saParameters.addExtension(OpenSecurityAnalysisParameters.class, new OpenSecurityAnalysisParameters().setThreadCount(threadCount));
        Set<String> voltageLevelIds = new HashSet<>();
        network.getVoltageLevels().forEach(vl -> voltageLevelIds.add(vl.getId()));
        SecurityAnalysisRunParameters runParameters = new SecurityAnalysisRunParameters()
                .setFilter(new LimitViolationFilter())
                .setComputationManager(LocalComputationManager.getDefault())
                .setSecurityAnalysisParameters(saParameters)
                .setMonitors(List.of(new StateMonitor(ContingencyContext.all(), Set.of(), voltageLevelIds, Set.of())));
        return new OpenSecurityAnalysisProvider(matrixFactory, new EvenShiloachGraphDecrementalConnectivityFactory<>())
                .run(network, network.getVariantManager().getWorkingVariantId(), n -> contingencies, runParameters)
                .join()
                .getResult();
    }

    /**
     * Security analysis, every N-1 of IEEE 118 (bus losses included) with reactive limits: a single analysis for the
     * whole run, results of the dense LU.
     */
    @Test
    void testSecurityAnalysis() {
        SecurityAnalysisResult expected = runSecurityAnalysis(IeeeCdfNetworkFactory.create118(), new DenseMatrixFactory(), false);
        CountingBlockLuMatrixFactory withoutPreservation = new CountingBlockLuMatrixFactory();
        runSecurityAnalysis(IeeeCdfNetworkFactory.create118(), withoutPreservation, false);
        CountingBlockLuMatrixFactory matrixFactory = new CountingBlockLuMatrixFactory();
        SecurityAnalysisResult actual = runSecurityAnalysis(IeeeCdfNetworkFactory.create118(), matrixFactory, true);
        assertTrue(withoutPreservation.getAnalyses() > 1); // bus losses and PV/PQ switches
        assertEquals(1, matrixFactory.getAnalyses());

        assertEquals(expected.getPreContingencyResult().getStatus(), actual.getPreContingencyResult().getStatus());
        Map<String, PostContingencyResult> actualById = new HashMap<>();
        actual.getPostContingencyResults().forEach(r -> actualById.put(r.getContingency().getId(), r));
        assertEquals(expected.getPostContingencyResults().size(), actualById.size());
        for (PostContingencyResult e : expected.getPostContingencyResults()) {
            String id = e.getContingency().getId();
            PostContingencyResult a = actualById.get(id);
            assertEquals(e.getStatus(), a.getStatus(), id);
            assertEquals(e.getLimitViolationsResult().getLimitViolations().size(), a.getLimitViolationsResult().getLimitViolations().size(), id);
            Map<String, BusResult> actualBuses = new HashMap<>();
            a.getNetworkResult().getBusResults().forEach(r -> actualBuses.put(r.getBusId(), r));
            for (BusResult bus : e.getNetworkResult().getBusResults()) {
                BusResult other = actualBuses.get(bus.getBusId());
                assertEquals(bus.getV(), other.getV(), STATE_TOLERANCE, id + " " + bus.getBusId());
                assertEquals(bus.getAngle(), other.getAngle(), STATE_TOLERANCE, id + " " + bus.getBusId());
            }
        }
    }

    private static Map<String, BusResult> busResults(SecurityAnalysisResult result) {
        Map<String, BusResult> buses = new HashMap<>();
        result.getPostContingencyResults().forEach(r -> r.getNetworkResult().getBusResults()
                .forEach(bus -> buses.put(r.getContingency().getId() + "/" + bus.getBusId(), bus)));
        return buses;
    }

    /**
     * Requirement R17: the results of each contingency depend neither on the order of the contingencies nor on the
     * thread count (bitwise), with structures mapped with equations taking the place of others.
     */
    @Test
    void testSecurityAnalysisOrderAndThreadIndependence() {
        Network network = IeeeCdfNetworkFactory.create118();
        List<Contingency> contingencies = network.getBranchStream().map(b -> Contingency.branch(b.getId())).toList();
        List<Contingency> reversed = new ArrayList<>(contingencies);
        Collections.reverse(reversed);
        Map<String, BusResult> expected = busResults(runSecurityAnalysis(network, contingencies, new CountingBlockLuMatrixFactory(), true, 1));
        for (SecurityAnalysisResult other : List.of(runSecurityAnalysis(IeeeCdfNetworkFactory.create118(), reversed, new CountingBlockLuMatrixFactory(), true, 1),
                runSecurityAnalysis(IeeeCdfNetworkFactory.create118(), contingencies, new CountingBlockLuMatrixFactory(), true, 3))) {
            Map<String, BusResult> actual = busResults(other);
            assertEquals(expected.keySet(), actual.keySet());
            expected.forEach((key, bus) -> {
                assertEquals(bus.getV(), actual.get(key).getV(), 0, key);
                assertEquals(bus.getAngle(), actual.get(key).getAngle(), 0, key);
            });
        }
    }

    private static SensitivityAnalysisResult runSensitivityAnalysis(Network network, MatrixFactory matrixFactory, boolean preserveStructure) {
        List<SensitivityFactor> factors = new ArrayList<>();
        List<Generator> generators = network.getGeneratorStream().limit(10).toList();
        for (Generator generator : generators) {
            for (Branch<?> branch : network.getBranches()) {
                factors.add(new SensitivityFactor(SensitivityFunctionType.BRANCH_ACTIVE_POWER_1, branch.getId(), SensitivityVariableType.INJECTION_ACTIVE_POWER,
                        generator.getId(), false, ContingencyContext.all()));
                factors.add(new SensitivityFactor(SensitivityFunctionType.BRANCH_REACTIVE_POWER_1, branch.getId(), SensitivityVariableType.BUS_TARGET_VOLTAGE,
                        generator.getId(), false, ContingencyContext.all()));
            }
        }
        List<Contingency> contingencies = network.getBranchStream().map(b -> Contingency.branch(b.getId())).toList();
        SensitivityAnalysisRunParameters runParameters = new SensitivityAnalysisRunParameters()
                .setParameters(new SensitivityAnalysisParameters().setLoadFlowParameters(loadFlowParameters(preserveStructure)))
                .setContingencies(contingencies)
                .setComputationManager(LocalComputationManager.getDefault());
        return new SensitivityAnalysis.Runner(new OpenSensitivityAnalysisProvider(matrixFactory)).run(network, factors, runParameters);
    }

    /**
     * AC sensitivity analysis with every N-1 of IEEE 118 and reactive limits: the sensitivity solves go through the
     * matrices of structures with equations in the place of others; a single analysis, values of the dense LU.
     */
    @Test
    void testSensitivityAnalysis() {
        SensitivityAnalysisResult expected = runSensitivityAnalysis(IeeeCdfNetworkFactory.create118(), new DenseMatrixFactory(), false);
        CountingBlockLuMatrixFactory matrixFactory = new CountingBlockLuMatrixFactory();
        SensitivityAnalysisResult actual = runSensitivityAnalysis(IeeeCdfNetworkFactory.create118(), matrixFactory, true);
        assertEquals(1, matrixFactory.getAnalyses());
        assertEquals(expected.getValues().size(), actual.getValues().size());
        for (int k = 0; k < expected.getValues().size(); k++) {
            SensitivityValue e = expected.getValues().get(k);
            SensitivityValue a = actual.getValues().get(k);
            assertEquals(e.getFactorIndex(), a.getFactorIndex());
            assertEquals(e.getContingencyIndex(), a.getContingencyIndex());
            assertEquals(e.getValue(), a.getValue(), SENSITIVITY_TOLERANCE, "factor " + e.getFactorIndex() + " contingency " + e.getContingencyIndex());
        }
    }
}
