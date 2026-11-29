/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow;

import com.powsybl.contingency.Contingency;
import com.powsybl.contingency.ContingencyContext;
import com.powsybl.ieeecdf.converter.IeeeCdfNetworkFactory;
import com.powsybl.iidm.network.Bus;
import com.powsybl.iidm.network.Network;
import com.powsybl.loadflow.LoadFlow;
import com.powsybl.loadflow.LoadFlowParameters;
import com.powsybl.loadflow.LoadFlowResult;
import com.powsybl.math.matrix.DenseMatrixFactory;
import com.powsybl.math.matrix.Matrix;
import com.powsybl.math.matrix.MatrixFactory;
import com.powsybl.math.matrix.SparseMatrixFactory;
import com.powsybl.openloadflow.OpenLoadFlowParameters.LinearSolver;
import com.powsybl.openloadflow.graph.EvenShiloachGraphDecrementalConnectivityFactory;
import com.powsybl.openloadflow.sa.OpenSecurityAnalysisProvider;
import com.powsybl.openloadflow.sensi.OpenSensitivityAnalysisProvider;
import com.powsybl.openloadflow.util.lu.BlockLuMatrixFactory;
import com.powsybl.security.PostContingencyComputationStatus;
import com.powsybl.security.SecurityAnalysis;
import com.powsybl.security.SecurityAnalysisParameters;
import com.powsybl.security.SecurityAnalysisRunParameters;
import com.powsybl.sensitivity.SensitivityAnalysis;
import com.powsybl.sensitivity.SensitivityAnalysisParameters;
import com.powsybl.sensitivity.SensitivityAnalysisResult;
import com.powsybl.sensitivity.SensitivityFactor;
import com.powsybl.sensitivity.SensitivityFunctionType;
import com.powsybl.sensitivity.SensitivityValue;
import com.powsybl.sensitivity.SensitivityVariableType;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.function.Executable;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

/**
 * The {@code linearSolver} parameter: {@code DEFAULT} keeps the matrix factory given to the provider, {@code BLOCK_LU}
 * replaces it by the block LU solver for every linear system of the load flow (AC and DC), and so of security and
 * sensitivity analyses.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class LinearSolverParameterTest {

    @Test
    void testParameter() {
        OpenLoadFlowParameters parametersExt = new OpenLoadFlowParameters();
        assertSame(LinearSolver.DEFAULT, parametersExt.getLinearSolver());
        assertEquals(LinearSolver.DEFAULT, parametersExt.toMap().get(OpenLoadFlowParameters.LINEAR_SOLVER_PARAM_NAME));
        parametersExt.update(Map.of(OpenLoadFlowParameters.LINEAR_SOLVER_PARAM_NAME, "BLOCK_LU"));
        assertSame(LinearSolver.BLOCK_LU, parametersExt.getLinearSolver());
        assertThrows(NullPointerException.class, () -> parametersExt.setLinearSolver(null));
        assertThrows(IllegalArgumentException.class, () -> parametersExt.update(Map.of(OpenLoadFlowParameters.LINEAR_SOLVER_PARAM_NAME, "KLU")));

        SparseMatrixFactory sparse = new SparseMatrixFactory();
        assertSame(sparse, LinearSolver.DEFAULT.selectMatrixFactory(sparse));
        assertInstanceOf(BlockLuMatrixFactory.class, LinearSolver.BLOCK_LU.selectMatrixFactory(sparse));
        assertThrows(NullPointerException.class, () -> LinearSolver.DEFAULT.selectMatrixFactory(null));
    }

    @Test
    void testAcAndDcParameters() {
        LoadFlowParameters parameters = new LoadFlowParameters();
        OpenLoadFlowParameters parametersExt = OpenLoadFlowParameters.create(parameters);
        DenseMatrixFactory dense = new DenseMatrixFactory();
        assertSame(dense, OpenLoadFlowParameters.createAcParameters(parameters, parametersExt, dense,
                new EvenShiloachGraphDecrementalConnectivityFactory<>(), false, false).getMatrixFactory());
        parametersExt.setLinearSolver(LinearSolver.BLOCK_LU);
        var acParameters = OpenLoadFlowParameters.createAcParameters(parameters, parametersExt, dense,
                new EvenShiloachGraphDecrementalConnectivityFactory<>(), false, false);
        assertInstanceOf(BlockLuMatrixFactory.class, acParameters.getMatrixFactory());
        // the natural pairing (AUTO) treats the block LU as a sparse LU
        assertTrue(acParameters.isJacobianNaturalPairing());
        assertInstanceOf(BlockLuMatrixFactory.class, OpenLoadFlowParameters.createDcParameters(parameters, parametersExt, dense,
                new EvenShiloachGraphDecrementalConnectivityFactory<>(), false).getMatrixFactory());
    }

    /** A matrix factory that must not be used: with {@code BLOCK_LU}, the factory of the provider is never used. */
    private static final MatrixFactory UNUSED = new MatrixFactory() {
        @Override
        public Matrix create(int rowCount, int columnCount, int estimatedNonZeroValueCount) {
            throw new IllegalStateException("Matrix factory of the provider used");
        }
    };

    /**
     * With {@code BLOCK_LU}, no linear system of an AC or DC load flow, security analysis or sensitivity analysis uses
     * the matrix factory of the provider; with {@code DEFAULT}, they do.
     */
    @Test
    void testProviderFactoryNotUsed() {
        for (LinearSolver linearSolver : LinearSolver.values()) {
            for (boolean dc : new boolean[] {false, true}) {
                LoadFlowParameters loadFlowParameters = new LoadFlowParameters().setDc(dc);
                OpenLoadFlowParameters.create(loadFlowParameters).setLinearSolver(linearSolver);
                SensitivityAnalysisParameters sensitivityParameters = new SensitivityAnalysisParameters().setLoadFlowParameters(loadFlowParameters);
                SecurityAnalysisParameters securityParameters = new SecurityAnalysisParameters().setLoadFlowParameters(loadFlowParameters);
                List<Contingency> contingencies = List.of(Contingency.branch("L2-4-1"));
                List<SensitivityFactor> factors = List.of(new SensitivityFactor(SensitivityFunctionType.BRANCH_ACTIVE_POWER_1, "L1-2-1",
                        SensitivityVariableType.INJECTION_ACTIVE_POWER, "B2-G", false, ContingencyContext.all()));
                Executable[] runs = {
                    () -> assertTrue(new LoadFlow.Runner(new OpenLoadFlowProvider(UNUSED)).run(IeeeCdfNetworkFactory.create14(), loadFlowParameters).isFullyConverged()),
                    () -> new SensitivityAnalysis.Runner(new OpenSensitivityAnalysisProvider(UNUSED))
                            .run(IeeeCdfNetworkFactory.create14(), factors, contingencies, List.of(), sensitivityParameters),
                    () -> assertEquals(PostContingencyComputationStatus.CONVERGED, new SecurityAnalysis.Runner(
                            new OpenSecurityAnalysisProvider(UNUSED, new EvenShiloachGraphDecrementalConnectivityFactory<>()))
                            .run(IeeeCdfNetworkFactory.create14(), contingencies, new SecurityAnalysisRunParameters().setSecurityAnalysisParameters(securityParameters))
                            .getResult().getPostContingencyResults().getFirst().getStatus())};
                for (Executable run : runs) {
                    if (linearSolver == LinearSolver.BLOCK_LU) {
                        assertDoesNotThrow(run, "dc " + dc);
                    } else {
                        assertThrows(Exception.class, run, "dc " + dc);
                    }
                }
            }
        }
    }

    /** AC load flow with the block LU solver selected by the parameter: the results of the dense LU of the provider. */
    @Test
    void testLoadFlow() {
        Network expected = IeeeCdfNetworkFactory.create118();
        Network actual = IeeeCdfNetworkFactory.create118();
        LoadFlowParameters parameters = new LoadFlowParameters();
        LoadFlow.Runner runner = new LoadFlow.Runner(new OpenLoadFlowProvider(new DenseMatrixFactory()));
        LoadFlowResult expectedResult = runner.run(expected, parameters);
        OpenLoadFlowParameters.create(parameters).setLinearSolver(LinearSolver.BLOCK_LU);
        LoadFlowResult actualResult = runner.run(actual, parameters);
        assertTrue(actualResult.isFullyConverged());
        assertEquals(expectedResult.getComponentResults().getFirst().getIterationCount(), actualResult.getComponentResults().getFirst().getIterationCount());
        for (Bus bus : expected.getBusView().getBuses()) {
            assertEquals(bus.getV(), actual.getBusView().getBus(bus.getId()).getV(), 1e-10, bus.getId());
            assertEquals(bus.getAngle(), actual.getBusView().getBus(bus.getId()).getAngle(), 1e-10, bus.getId());
        }
    }

    /** DC sensitivity analysis with the block LU solver selected by the parameter, with contingencies. */
    @Test
    void testDcSensitivityAnalysis() {
        Network network = IeeeCdfNetworkFactory.create14();
        List<SensitivityFactor> factors = new ArrayList<>();
        for (String branch : List.of("L1-2-1", "L2-3-1", "L4-5-1", "L7-9-1")) {
            for (String generator : List.of("B2-G", "B3-G", "B6-G")) {
                factors.add(new SensitivityFactor(SensitivityFunctionType.BRANCH_ACTIVE_POWER_1, branch, SensitivityVariableType.INJECTION_ACTIVE_POWER,
                        generator, false, ContingencyContext.all()));
            }
        }
        List<Contingency> contingencies = List.of(Contingency.branch("L2-4-1"), Contingency.branch("L6-13-1"));
        SensitivityAnalysis.Runner runner = new SensitivityAnalysis.Runner(new OpenSensitivityAnalysisProvider(new DenseMatrixFactory()));
        SensitivityAnalysisParameters parameters = new SensitivityAnalysisParameters();
        parameters.getLoadFlowParameters().setDc(true);
        SensitivityAnalysisResult expected = runner.run(network, factors, contingencies, List.of(), parameters);
        OpenLoadFlowParameters.create(parameters.getLoadFlowParameters()).setLinearSolver(LinearSolver.BLOCK_LU);
        SensitivityAnalysisResult actual = runner.run(network, factors, contingencies, List.of(), parameters);
        assertEquals(expected.getValues().size(), actual.getValues().size());
        for (int k = 0; k < expected.getValues().size(); k++) {
            SensitivityValue e = expected.getValues().get(k);
            SensitivityValue a = actual.getValues().get(k);
            assertEquals(e.getValue(), a.getValue(), 1e-10 * Math.max(1, Math.abs(e.getValue())));
            assertEquals(e.getFunctionReference(), a.getFunctionReference(), 1e-9 * Math.max(1, Math.abs(e.getFunctionReference())));
        }
    }
}
