/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.ac;

import com.powsybl.ieeecdf.converter.IeeeCdfNetworkFactory;
import com.powsybl.iidm.network.Network;
import com.powsybl.iidm.network.test.EurostagTutorialExample1Factory;
import com.powsybl.math.matrix.MatrixException;
import com.powsybl.math.matrix.SparseMatrix;
import com.powsybl.math.matrix.SparseMatrixFactory;
import com.powsybl.openloadflow.ac.equations.AcEquationSystemCreator;
import com.powsybl.openloadflow.ac.equations.AcEquationType;
import com.powsybl.openloadflow.ac.equations.AcStateVectorUtil;
import com.powsybl.openloadflow.ac.equations.AcVariableType;
import com.powsybl.openloadflow.equations.EquationSystem;
import com.powsybl.openloadflow.equations.EquationVector;
import com.powsybl.openloadflow.equations.JacobianLayoutInvariants;
import com.powsybl.openloadflow.equations.JacobianMatrix;
import com.powsybl.openloadflow.equations.Vectors;
import com.powsybl.openloadflow.network.LfBranch;
import com.powsybl.openloadflow.network.LfBus;
import com.powsybl.openloadflow.network.LfNetwork;
import com.powsybl.openloadflow.network.MostMeshedSlackBusSelector;
import com.powsybl.openloadflow.network.impl.Networks;
import com.powsybl.openloadflow.network.util.UniformValueVoltageInitializer;
import com.powsybl.openloadflow.test.networks.EurostagFactory;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

import java.util.ArrayList;
import java.util.List;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * KLU (default settings, {@link SparseMatrixFactory}) accuracy with the natural pairing over networks, loading levels
 * and structure changes (componentwise backward error {@code <= 1e-12} over a decomposition and the
 * refactorizations reusing the pivots, which is also the case of a full Newton-Raphson run).
 * <p>
 * Each case runs 8 Newton iterations from a flat start; at iteration 3 the first PV bus is switched to PQ (structure
 * change: full pairing and decomposition again), and at iteration 5 a branch between two well connected buses is
 * disabled (terms deactivated: numeric values and zeros change, not the structure).
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class AcPairingKluAccuracyTest {

    /**
     * Componentwise backward error bound, as in the spec: the paired layout measures <= 1.6e-14 on RTE Jacobians and
     * 2.3e-14 on the stressed IEEE 300.
     */
    private static final double MAX_BACKWARD_ERROR = 1e-12;

    private static final int NEWTON_ITERATIONS = 8;

    private record Case(String name, Supplier<Network> supplier, double loadScale) {
        @Override
        public String toString() {
            return name + " x" + loadScale;
        }
    }

    static Stream<Case> cases() {
        List<Case> cases = new ArrayList<>();
        for (double scale : new double[] {1.0, 1.3}) {
            cases.add(new Case("IEEE14", IeeeCdfNetworkFactory::create14, scale));
            cases.add(new Case("IEEE30", IeeeCdfNetworkFactory::create30, scale));
            cases.add(new Case("IEEE57", IeeeCdfNetworkFactory::create57, scale));
            cases.add(new Case("IEEE118", IeeeCdfNetworkFactory::create118, scale));
            cases.add(new Case("IEEE300", IeeeCdfNetworkFactory::create300, scale));
            cases.add(new Case("Eurostag", () -> EurostagFactory.fix(EurostagTutorialExample1Factory.create()), scale));
        }
        return cases.stream();
    }

    /**
     * Componentwise backward error (Oettli-Prager) of x as a solution of A^T x = b, A in compressed sparse columns.
     */
    private static double backwardError(SparseMatrix a, double[] x, double[] b) {
        int[] columnStart = a.getColumnStart();
        int[] rowIndices = a.getRowIndices();
        double[] values = a.getValues();
        double error = 0;
        for (int c = 0; c < a.getColumnCount(); c++) {
            double residual = b[c];
            double scale = Math.abs(b[c]);
            for (int k = columnStart[c]; k < columnStart[c + 1]; k++) {
                residual -= values[k] * x[rowIndices[k]];
                scale += Math.abs(values[k] * x[rowIndices[k]]);
            }
            if (scale > 0) {
                error = Math.max(error, Math.abs(residual) / scale);
            }
        }
        return error;
    }

    /**
     * @return the backward errors of all the solves, and NaN for a solve that failed (singular matrix) or diverged
     */
    private static List<Double> newtonBackwardErrors(Case testCase, boolean modelPairing) {
        Network network = testCase.supplier().get();
        network.getLoadStream().forEach(load -> load.setP0(load.getP0() * testCase.loadScale()).setQ0(load.getQ0() * testCase.loadScale()));
        LfNetwork lfNetwork = Networks.load(network, new MostMeshedSlackBusSelector()).get(0);
        EquationSystem<AcVariableType, AcEquationType> equationSystem = new AcEquationSystemCreator(lfNetwork).create();
        if (!modelPairing) {
            equationSystem.setVariablePairing(null);
        }
        AcStateVectorUtil.initStateVector(lfNetwork, equationSystem, new UniformValueVoltageInitializer());
        LfBus pvBus = lfNetwork.getBuses().stream().filter(b -> b.isGeneratorVoltageControlled() && !b.isSlack()).findFirst().orElse(null);
        LfBranch branch = lfNetwork.getBranches().stream()
                .filter(b -> b.getBus1() != null && b.getBus2() != null && b.getBus1().getBranches().size() >= 3 && b.getBus2().getBranches().size() >= 3)
                .findFirst().orElse(null);
        List<Double> errors = new ArrayList<>();
        try (var targetVector = new AcTargetVector(lfNetwork, equationSystem);
             var equationVector = new EquationVector<>(equationSystem);
             var j = new JacobianMatrix<>(equationSystem, new SparseMatrixFactory(), true, true)) {
            for (int iteration = 0; iteration < NEWTON_ITERATIONS; iteration++) {
                if (iteration == 3 && pvBus != null) {
                    equationSystem.getEquation(pvBus.getNum(), AcEquationType.BUS_TARGET_V).orElseThrow().setActive(false);
                    equationSystem.getEquation(pvBus.getNum(), AcEquationType.BUS_TARGET_Q).orElseThrow().setActive(true);
                }
                if (iteration == 5 && branch != null) {
                    branch.setDisabled(true);
                }
                double[] mismatch = equationVector.getArray().clone();
                Vectors.minus(mismatch, targetVector.getArray());
                double[] dx = mismatch.clone();
                try {
                    j.solveTransposed(dx);
                } catch (MatrixException e) {
                    errors.add(Double.NaN);
                    break;
                }
                // the comparison is meaningless if the pairing silently did not apply
                assertTrue(!modelPairing || JacobianLayoutInvariants.hasSolverLayout(j), "solver layout of the paired run");
                double error = backwardError((SparseMatrix) j.getMatrix(), dx, mismatch);
                errors.add(error);
                if (!Double.isFinite(error)) {
                    break;
                }
                equationSystem.getStateVector().minus(dx);
            }
        }
        return errors;
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("cases")
    void testBackwardErrorOfNewtonSolves(Case testCase) {
        List<Double> paired = newtonBackwardErrors(testCase, true);
        List<Double> unpaired = newtonBackwardErrors(testCase, false);
        // a failure of the solver (singular matrix after the switch or the outage) must happen with and without pairing
        assertEquals(unpaired.size(), paired.size(), "solves done with and without pairing");
        for (int i = 0; i < paired.size(); i++) {
            assertEquals(Double.isNaN(unpaired.get(i)), Double.isNaN(paired.get(i)), "failure of solve " + i);
            if (!Double.isNaN(paired.get(i))) {
                assertTrue(paired.get(i) <= MAX_BACKWARD_ERROR, "solve " + i + " backward error " + paired.get(i) + " (structural pairing only: " + unpaired.get(i) + ")");
            }
        }
        assertTrue(paired.size() >= 4, "at least the solves before the structure changes");
    }
}
