/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.sensi;

import com.powsybl.contingency.BranchContingency;
import com.powsybl.contingency.Contingency;
import com.powsybl.contingency.ContingencyContext;
import com.powsybl.ieeecdf.converter.IeeeCdfNetworkFactory;
import com.powsybl.iidm.network.Branch;
import com.powsybl.iidm.network.Network;
import com.powsybl.loadflow.LoadFlow;
import com.powsybl.loadflow.LoadFlowParameters;
import com.powsybl.loadflow.LoadFlowResult;
import com.powsybl.math.matrix.DenseMatrixFactory;
import com.powsybl.math.matrix.MatrixFactory;
import com.powsybl.math.matrix.SparseMatrixFactory;
import com.powsybl.openloadflow.NetworkCache;
import com.powsybl.openloadflow.OpenLoadFlowParameters;
import com.powsybl.openloadflow.OpenLoadFlowProvider;
import com.powsybl.openloadflow.ac.AcLoadFlowContext;
import com.powsybl.openloadflow.ac.AcLoadFlowResult;
import com.powsybl.openloadflow.ac.AcloadFlowEngine;
import com.powsybl.openloadflow.ac.JacobianStructurePreservationTestUtil;
import com.powsybl.openloadflow.ac.solver.AcSolverStatus;
import com.powsybl.openloadflow.network.LfContingency;
import com.powsybl.openloadflow.network.LfTopoConfig;
import com.powsybl.openloadflow.network.impl.PropagatedContingency;
import com.powsybl.openloadflow.network.impl.PropagatedContingencyCreationParameters;
import com.powsybl.openloadflow.test.CountingMatrixFactory;
import com.powsybl.openloadflow.test.networks.NodeBreakerNetworkFactory;
import com.powsybl.sensitivity.SensitivityAnalysis;
import com.powsybl.sensitivity.SensitivityAnalysisParameters;
import com.powsybl.sensitivity.SensitivityAnalysisResult;
import com.powsybl.sensitivity.SensitivityAnalysisRunParameters;
import com.powsybl.sensitivity.SensitivityFactor;
import com.powsybl.sensitivity.SensitivityFunctionType;
import com.powsybl.sensitivity.SensitivityVariableType;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Load flows and reverse-mode (adjoint) sensitivities on the network cache, after switch openings that make the cached
 * context lose buses (structure mapped onto the one of the first load flow with the preservation of the Jacobian matrix
 * structure): the adjoint solve of the Jacobian matrix, with several variables, runs on the mapped structure and must
 * give the values of the analysis without preservation and the forward sensitivities of a network in the same state.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class AcSensitivityAnalysisAdjointStructurePreservationTest {

    private static final String SPARSE = "sparse";

    private static final List<String> BRANCH_IDS = List.of("L1", "L2", "L3", "L4");

    private static final List<String> INJECTION_IDS = List.of("G", "LD", "LD2");

    /**
     * Newton-Raphson and slack distribution converged to 1e-8 p.u. (instead of 1e-4), so that results of the cached load
     * flows, which start from the previous solution, and of the fresh load flows, which start from a flat start, are
     * close to each other.
     */
    private static final double CONVERGENCE_EPSILON = 1e-8;

    /**
     * Tolerance on active and reactive powers (MW, MVar) between load flows with and without preservation: same
     * iterations, only rounding errors differ.
     */
    private static final double DELTA_POWER = 1e-6;

    /**
     * Tolerance on active and reactive powers (MW, MVar) between a cached and a fresh load flow: the criteria of
     * 1e-8 p.u. on 100 MVA gives 1e-6 MW, times a conditioning factor, below the 1e-3 tolerance of the tests of OLF.
     */
    private static final double DELTA_POWER_FRESH = 1e-3;

    /**
     * Relative tolerance on adjoint sensitivities between runs with and without preservation: same states (same iterations)
     * and a direct solve, only rounding errors differ, of the order of 1e-13.
     */
    private static final double SENSI_TOLERANCE = 1e-9;

    /**
     * Relative tolerance on adjoint sensitivities and forward sensitivities of a fresh network in the same state: sensitivities
     * are functions of the converged state, which differs by the convergence criteria (1e-8 p.u.) times the conditioning.
     */
    private static final double SENSI_FRESH_TOLERANCE = 1e-5;

    @BeforeEach
    void setUp() {
        NetworkCache.AC_LF_INSTANCE.clear();
    }

    private static MatrixFactory createMatrixFactory(String name) {
        return SPARSE.equals(name) ? new SparseMatrixFactory() : new DenseMatrixFactory();
    }

    private static LoadFlowParameters createParameters(boolean networkCacheEnabled) {
        LoadFlowParameters parameters = new LoadFlowParameters();
        OpenLoadFlowParameters.create(parameters)
                .setNetworkCacheEnabled(networkCacheEnabled)
                .setActionableSwitchesIds(Set.of("C", "B3"))
                .setSlackBusPMaxMismatch(CONVERGENCE_EPSILON)
                .setNewtonRaphsonConvEpsPerEq(CONVERGENCE_EPSILON);
        return parameters;
    }

    /**
     * Active and reactive powers at the terminals of the branches, in the order of the branch identifiers.
     */
    private static double[] flows(Network network) {
        List<Double> values = new ArrayList<>();
        for (String id : BRANCH_IDS) {
            Branch<?> branch = network.getBranch(id);
            values.add(branch.getTerminal1().getP());
            values.add(branch.getTerminal1().getQ());
            values.add(branch.getTerminal2().getP());
            values.add(branch.getTerminal2().getQ());
        }
        return values.stream().mapToDouble(Double::doubleValue).toArray();
    }

    private static void assertSameFlows(double[] expected, double[] actual, double delta, String context) {
        assertEquals(expected.length, actual.length, context);
        for (int i = 0; i < expected.length; i++) {
            // NaN for the terminals of elements lost by the switch openings, equal to NaN
            assertEquals(expected[i], actual[i], Double.isNaN(expected[i]) ? 0 : delta, context + " value " + i);
        }
    }

    private static Map<AcSensitivityAnalysis.FunctionRef, Double> unitCotangent(String branchId) {
        return Map.of(new AcSensitivityAnalysis.FunctionRef(SensitivityFunctionType.BRANCH_ACTIVE_POWER_1, branchId), 1.0);
    }

    private static List<AcSensitivityAnalysis.AdjointVariable> createVariables() {
        List<AcSensitivityAnalysis.AdjointVariable> variables = new ArrayList<>();
        for (String id : INJECTION_IDS) {
            variables.add(AcSensitivityAnalysis.AdjointVariable.of(SensitivityVariableType.INJECTION_ACTIVE_POWER, id));
        }
        variables.add(AcSensitivityAnalysis.AdjointVariable.of(SensitivityVariableType.BUS_TARGET_VOLTAGE, "G"));
        return variables;
    }

    /**
     * Cached load flows after each switch opening, then adjoint sensitivities on the cached context: flows after each
     * load flow and gradients, per branch cotangent.
     */
    private record CachedRun(List<double[]> flows, Map<String, Map<AcSensitivityAnalysis.VariableRef, Double>> gradients,
                             int decompositions, int updatesWithoutPivotReuse, int updatesWithPivotReuse) {
    }

    private static void runLoadFlowsAndAdjoint(Network network, LoadFlow.Runner runner, LoadFlowParameters parameters,
                                               SensitivityAnalysisParameters sensitivityParameters, CountingMatrixFactory matrixFactory,
                                               List<double[]> flows, Map<String, Map<AcSensitivityAnalysis.VariableRef, Double>> gradients) {
        // base case, then the opening of C and B3 which loses elements, then a change of the generation (structure unchanged)
        LoadFlowResult result = runner.run(network, parameters);
        assertTrue(result.isFullyConverged());
        flows.add(flows(network));
        network.getSwitch("C").setOpen(true);
        network.getSwitch("B3").setOpen(true);
        result = runner.run(network, parameters);
        assertTrue(result.isFullyConverged());
        flows.add(flows(network));
        network.getGenerator("G").setTargetP(network.getGenerator("G").getTargetP() + 10);
        network.getLoad("LD").setP0(network.getLoad("LD").getP0() + 10);
        result = runner.run(network, parameters);
        assertTrue(result.isFullyConverged());
        flows.add(flows(network));
        assertEquals(1, NetworkCache.AC_LF_INSTANCE.getEntryCount());

        OpenSensitivityAnalysisProvider provider = new OpenSensitivityAnalysisProvider(matrixFactory);
        for (String branchId : BRANCH_IDS) {
            gradients.put(branchId, provider.runAdjoint(network, network.getVariantManager().getWorkingVariantId(), unitCotangent(branchId),
                    createVariables(), List.of(), sensitivityParameters));
        }
    }

    private static CachedRun runCached(String factoryName, boolean preserveJacobianStructure) {
        NetworkCache.AC_LF_INSTANCE.clear();
        CountingMatrixFactory matrixFactory = new CountingMatrixFactory(createMatrixFactory(factoryName));
        LoadFlowParameters parameters = createParameters(true);
        SensitivityAnalysisParameters sensitivityParameters = new SensitivityAnalysisParameters();
        sensitivityParameters.setLoadFlowParameters(parameters);
        Network network = NodeBreakerNetworkFactory.createWith4Bars();
        LoadFlow.Runner runner = new LoadFlow.Runner(new OpenLoadFlowProvider(matrixFactory));
        List<double[]> flows = new ArrayList<>();
        Map<String, Map<AcSensitivityAnalysis.VariableRef, Double>> gradients = new LinkedHashMap<>();
        JacobianStructurePreservationTestUtil.run(preserveJacobianStructure, () -> {
            runLoadFlowsAndAdjoint(network, runner, parameters, sensitivityParameters, matrixFactory, flows, gradients);
            return null;
        });
        NetworkCache.AC_LF_INSTANCE.clear();
        assertEquals(matrixFactory.getDecompositions(), matrixFactory.getCloses());
        return new CachedRun(flows, gradients, matrixFactory.getDecompositions(), matrixFactory.getUpdatesWithoutPivotReuse(),
                matrixFactory.getUpdatesWithPivotReuse());
    }

    private static void assertSameGradients(Map<AcSensitivityAnalysis.VariableRef, Double> expected, Map<AcSensitivityAnalysis.VariableRef, Double> actual,
                                            double relativeTolerance, List<AcSensitivityAnalysis.VariableRef> variables, String context) {
        for (AcSensitivityAnalysis.VariableRef variable : variables) {
            double expectedValue = expected.get(variable);
            // sensitivities are of the order of 1 or lower: absolute tolerance of the same order as the relative one
            assertEquals(expectedValue, actual.get(variable), relativeTolerance * Math.max(1, Math.abs(expectedValue)), context + " " + variable);
        }
    }

    /**
     * Flows and adjoint gradients of the cached context after the loss of elements by the switch openings are the ones of
     * the analysis without preservation, and the ones of a fresh load flow and forward sensitivity analysis on a network
     * in the same state. Opening a switch adds the equations pinning the dummy variables of the disabled switch branch
     * (DUMMY_TARGET_P): such a structure is not mapped onto the first one (fallback to a full decomposition), the load flow
     * and the adjoint solve go through the usual path with the preservation enabled.
     */
    @ParameterizedTest
    @ValueSource(strings = {"dense", SPARSE})
    void testAdjointAfterSwitchOpening(String factoryName) {
        CachedRun withoutPreservation = runCached(factoryName, false);
        CachedRun withPreservation = runCached(factoryName, true);

        assertTrue(withPreservation.decompositions() <= withoutPreservation.decompositions());
        assertEquals(withoutPreservation.decompositions() + withoutPreservation.updatesWithoutPivotReuse() + withoutPreservation.updatesWithPivotReuse(),
                withPreservation.decompositions() + withPreservation.updatesWithoutPivotReuse() + withPreservation.updatesWithPivotReuse(),
                "LU factorizations");

        assertEquals(withoutPreservation.flows().size(), withPreservation.flows().size());
        for (int i = 0; i < withPreservation.flows().size(); i++) {
            assertSameFlows(withoutPreservation.flows().get(i), withPreservation.flows().get(i), DELTA_POWER, "load flow " + i);
        }
        // the switch openings are not without effect, and elements are lost at the last load flow
        assertTrue(Double.isNaN(withPreservation.flows().getLast()[0]) || Double.isNaN(withPreservation.flows().getLast()[2]));
        assertFalse(Double.isNaN(withPreservation.flows().getLast()[4]));

        List<AcSensitivityAnalysis.VariableRef> variables = createVariables().stream().map(AcSensitivityAnalysis.AdjointVariable::ref).toList();
        for (String branchId : BRANCH_IDS) {
            assertSameGradients(withoutPreservation.gradients().get(branchId), withPreservation.gradients().get(branchId), SENSI_TOLERANCE, variables, branchId);
        }

        // fresh network in the same state, without cache: load flow and forward sensitivity analysis as references
        Network fresh = NodeBreakerNetworkFactory.createWith4Bars();
        fresh.getSwitch("C").setOpen(true);
        fresh.getSwitch("B3").setOpen(true);
        fresh.getGenerator("G").setTargetP(fresh.getGenerator("G").getTargetP() + 10);
        fresh.getLoad("LD").setP0(fresh.getLoad("LD").getP0() + 10);
        LoadFlowParameters freshParameters = createParameters(false);
        assertTrue(new LoadFlow.Runner(new OpenLoadFlowProvider(new DenseMatrixFactory())).run(fresh, freshParameters).isFullyConverged());
        assertSameFlows(flows(fresh), withPreservation.flows().getLast(), DELTA_POWER_FRESH, "fresh load flow");

        SensitivityAnalysisParameters sensitivityParameters = new SensitivityAnalysisParameters();
        sensitivityParameters.setLoadFlowParameters(freshParameters);
        for (String branchId : BRANCH_IDS) {
            if (Double.isNaN(fresh.getBranch(branchId).getTerminal1().getP())) {
                continue; // branch lost: no forward sensitivity to compare with
            }
            List<SensitivityFactor> factors = new ArrayList<>();
            for (String injectionId : INJECTION_IDS) {
                factors.add(new SensitivityFactor(SensitivityFunctionType.BRANCH_ACTIVE_POWER_1, branchId,
                        SensitivityVariableType.INJECTION_ACTIVE_POWER, injectionId, false, ContingencyContext.all()));
            }
            SensitivityAnalysisResult forward = new SensitivityAnalysis.Runner(new OpenSensitivityAnalysisProvider(new DenseMatrixFactory()))
                    .run(fresh, factors, new SensitivityAnalysisRunParameters().setParameters(sensitivityParameters));
            for (String injectionId : INJECTION_IDS) {
                // active power function and injection variable: the sensitivity is the same in per unit and in MW/MW
                double expected = forward.getBranchFlow1SensitivityValue(injectionId, branchId, SensitivityVariableType.INJECTION_ACTIVE_POWER);
                double actual = withPreservation.gradients().get(branchId)
                        .get(new AcSensitivityAnalysis.VariableRef(SensitivityVariableType.INJECTION_ACTIVE_POWER, injectionId));
                assertEquals(expected, actual, SENSI_FRESH_TOLERANCE * Math.max(1, Math.abs(expected)), branchId + " " + injectionId);
            }
        }
    }

    /**
     * IEEE 14 without reactive limits and with a single slack bus, the load flow with the network cache enabled.
     */
    private static LoadFlowParameters createIeee14Parameters() {
        LoadFlowParameters parameters = new LoadFlowParameters().setDistributedSlack(false);
        OpenLoadFlowParameters.create(parameters)
                .setNetworkCacheEnabled(true)
                .setSlackBusPMaxMismatch(CONVERGENCE_EPSILON)
                .setNewtonRaphsonConvEpsPerEq(CONVERGENCE_EPSILON);
        return parameters;
    }

    private static final List<String> IEEE14_BRANCH_IDS = List.of("L1-2-1", "L2-5-1", "L4-5-1", "L6-11-1", "L9-10-1", "L7-9-1");

    private static final List<String> IEEE14_GENERATOR_IDS = List.of("B1-G", "B2-G", "B6-G", "B8-G");

    /**
     * Adjoint gradients on the cached context of the load flow, after the contingency was applied to it and a Newton-Raphson
     * run: per branch, with injection and target voltage variables, with the given preservation.
     */
    private static Map<String, Map<AcSensitivityAnalysis.VariableRef, Double>> runAdjointAfterContingency(String factoryName, boolean preserveJacobianStructure,
                                                                                                              Contingency contingency, CountingMatrixFactory matrixFactory) {
        NetworkCache.AC_LF_INSTANCE.clear();
        LoadFlowParameters parameters = createIeee14Parameters();
        SensitivityAnalysisParameters sensitivityParameters = new SensitivityAnalysisParameters();
        sensitivityParameters.setLoadFlowParameters(parameters);
        Network network = IeeeCdfNetworkFactory.create14();
        List<AcSensitivityAnalysis.AdjointVariable> variables = new ArrayList<>();
        for (String id : IEEE14_GENERATOR_IDS) {
            variables.add(AcSensitivityAnalysis.AdjointVariable.of(SensitivityVariableType.INJECTION_ACTIVE_POWER, id));
            variables.add(AcSensitivityAnalysis.AdjointVariable.of(SensitivityVariableType.BUS_TARGET_VOLTAGE, id));
        }
        Map<String, Map<AcSensitivityAnalysis.VariableRef, Double>> gradients = new LinkedHashMap<>();
        JacobianStructurePreservationTestUtil.run(preserveJacobianStructure, () -> {
            assertTrue(new LoadFlow.Runner(new OpenLoadFlowProvider(matrixFactory)).run(network, parameters).isFullyConverged());
            AcLoadFlowContext context = NetworkCache.AC_LF_INSTANCE.findEntry(network).orElseThrow().getValues().getFirst().getContext();
            // the contingency is applied to the cached network, as the analyses do, and the Newton-Raphson solved from the base case
            PropagatedContingency propagatedContingency = PropagatedContingency.createList(network, List.of(contingency), new LfTopoConfig(),
                    new PropagatedContingencyCreationParameters()).getFirst();
            LfContingency lfContingency = propagatedContingency.toLfContingency(context.getNetwork()).orElseThrow();
            lfContingency.apply(parameters.getBalanceType());
            AcLoadFlowResult result = new AcloadFlowEngine(context).run();
            assertEquals(AcSolverStatus.CONVERGED, result.getSolverStatus());
            OpenSensitivityAnalysisProvider provider = new OpenSensitivityAnalysisProvider(matrixFactory);
            for (String branchId : IEEE14_BRANCH_IDS) {
                gradients.put(branchId, provider.runAdjoint(network, network.getVariantManager().getWorkingVariantId(), unitCotangent(branchId),
                        variables, List.of(), sensitivityParameters));
            }
            return null;
        });
        NetworkCache.AC_LF_INSTANCE.clear();
        return gradients;
    }

    /**
     * The adjoint solve, with several right-hand sides, of a cached context whose structure is mapped onto the first one after
     * the loss of buses (the contingency was applied to it): gradients are the ones of the analysis without preservation, and
     * the ones of the forward sensitivity analysis of the contingency, an independent computation.
     */
    @ParameterizedTest
    @ValueSource(strings = {"dense", SPARSE})
    void testAdjointOnMappedStructure(String factoryName) {
        Contingency contingency = new Contingency("Bus3Loss", new BranchContingency("L2-3-1"), new BranchContingency("L3-4-1"));
        CountingMatrixFactory withoutPreservationFactory = new CountingMatrixFactory(createMatrixFactory(factoryName));
        Map<String, Map<AcSensitivityAnalysis.VariableRef, Double>> withoutPreservation = runAdjointAfterContingency(factoryName, false, contingency, withoutPreservationFactory);
        CountingMatrixFactory withPreservationFactory = new CountingMatrixFactory(createMatrixFactory(factoryName));
        Map<String, Map<AcSensitivityAnalysis.VariableRef, Double>> withPreservation = runAdjointAfterContingency(factoryName, true, contingency, withPreservationFactory);

        // the loss of the bus is mapped: one full decomposition (base case) instead of two
        assertEquals(1, withPreservationFactory.getDecompositions(), "full decompositions with preservation (base case only)");
        assertEquals(2, withoutPreservationFactory.getDecompositions(), "full decompositions without preservation (base case and contingency)");
        assertTrue(withPreservationFactory.getUpdatesWithoutPivotReuse() > withoutPreservationFactory.getUpdatesWithoutPivotReuse());
        assertEquals(withPreservationFactory.getDecompositions(), withPreservationFactory.getCloses());

        List<AcSensitivityAnalysis.VariableRef> variables = new ArrayList<>();
        for (String id : IEEE14_GENERATOR_IDS) {
            variables.add(new AcSensitivityAnalysis.VariableRef(SensitivityVariableType.INJECTION_ACTIVE_POWER, id));
            variables.add(new AcSensitivityAnalysis.VariableRef(SensitivityVariableType.BUS_TARGET_VOLTAGE, id));
        }
        for (String branchId : IEEE14_BRANCH_IDS) {
            assertSameGradients(withoutPreservation.get(branchId), withPreservation.get(branchId), SENSI_TOLERANCE, variables, branchId);
        }

        // forward sensitivities of the contingency, flows and injections in MW/MW: same unit as the adjoint gradients
        Network network = IeeeCdfNetworkFactory.create14();
        LoadFlowParameters parameters = createIeee14Parameters().setDistributedSlack(false);
        OpenLoadFlowParameters.create(parameters).setNetworkCacheEnabled(false);
        SensitivityAnalysisParameters sensitivityParameters = new SensitivityAnalysisParameters();
        sensitivityParameters.setLoadFlowParameters(parameters);
        List<SensitivityFactor> factors = new ArrayList<>();
        for (String branchId : IEEE14_BRANCH_IDS) {
            for (String generatorId : IEEE14_GENERATOR_IDS) {
                factors.add(new SensitivityFactor(SensitivityFunctionType.BRANCH_ACTIVE_POWER_1, branchId,
                        SensitivityVariableType.INJECTION_ACTIVE_POWER, generatorId, false, ContingencyContext.specificContingency("Bus3Loss")));
            }
        }
        SensitivityAnalysisResult forward = new SensitivityAnalysis.Runner(new OpenSensitivityAnalysisProvider(new DenseMatrixFactory()))
                .run(network, factors, new SensitivityAnalysisRunParameters().setParameters(sensitivityParameters).setContingencies(List.of(contingency)));
        for (String branchId : IEEE14_BRANCH_IDS) {
            for (String generatorId : IEEE14_GENERATOR_IDS) {
                double expected = forward.getBranchFlow1SensitivityValue("Bus3Loss", generatorId, branchId, SensitivityVariableType.INJECTION_ACTIVE_POWER);
                double actual = withPreservation.get(branchId).get(new AcSensitivityAnalysis.VariableRef(SensitivityVariableType.INJECTION_ACTIVE_POWER, generatorId));
                assertEquals(expected, actual, SENSI_FRESH_TOLERANCE * Math.max(1, Math.abs(expected)), branchId + " " + generatorId);
            }
        }
    }
}
