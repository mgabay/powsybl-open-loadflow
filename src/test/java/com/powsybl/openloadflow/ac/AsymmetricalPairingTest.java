/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.ac;

import com.powsybl.iidm.network.Line;
import com.powsybl.iidm.network.Network;
import com.powsybl.iidm.network.extensions.LineFortescue;
import com.powsybl.iidm.network.extensions.LoadAsymmetricalAdder;
import com.powsybl.loadflow.LoadFlowParameters;
import com.powsybl.math.matrix.DenseMatrix;
import com.powsybl.math.matrix.DenseMatrixFactory;
import com.powsybl.math.matrix.MatrixFactory;
import com.powsybl.math.matrix.SparseMatrixFactory;
import com.powsybl.openloadflow.OpenLoadFlowParameters;
import com.powsybl.openloadflow.OpenLoadFlowParameters.JacobianNaturalPairingMode;
import com.powsybl.openloadflow.ac.equations.AcEquationType;
import com.powsybl.openloadflow.ac.equations.AcStateVectorUtil;
import com.powsybl.openloadflow.ac.equations.AcVariableType;
import com.powsybl.openloadflow.ac.solver.AcSolverStatus;
import com.powsybl.openloadflow.equations.EquationSystem;
import com.powsybl.openloadflow.equations.JacobianLayoutInvariants;
import com.powsybl.openloadflow.equations.JacobianSolverLayoutTestUtil;
import com.powsybl.openloadflow.equations.JacobianSolverLayoutTestUtil.Pairing;
import com.powsybl.openloadflow.equations.Vectors;
import com.powsybl.openloadflow.graph.EvenShiloachGraphDecrementalConnectivityFactory;
import com.powsybl.openloadflow.lu.LuAnalysis;
import com.powsybl.openloadflow.network.LfAsymBus;
import com.powsybl.openloadflow.network.LfBus;
import com.powsybl.openloadflow.network.LfNetwork;
import com.powsybl.openloadflow.network.SlackBusSelectionMode;
import com.powsybl.openloadflow.network.impl.Networks;
import com.powsybl.openloadflow.util.lu.BlockLuMatrixFactory;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.Supplier;
import java.util.stream.DoubleStream;
import java.util.stream.Stream;

import static com.powsybl.openloadflow.ac.equations.AcEquationType.*;
import static com.powsybl.openloadflow.ac.equations.AcVariableType.*;
import static org.junit.jupiter.api.Assertions.*;

/**
 * Natural pairing of the asymmetrical load flow (Fortescue sequences, polar sequence voltages): the positive sequence
 * equations are paired as in the balanced load flow, and the zero and negative sequence current balances of each bus
 * with the voltage angle (real part) and magnitude (imaginary part) of the same sequence and bus.
 * <p>
 * Scenarios: the four node network of {@link AsymmetricalLoadFlowTest} (an open phase on one of the two parallel
 * lines B2-B3, an unbalanced load at B4), and a sweep of unbalances of 20 MW or 20 MVar on phase a, b or c, with
 * reactive lines (R = 0, the network of the test) and with X/R = 10: the sequence voltage angles at the solution go
 * around the circle.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class AsymmetricalPairingTest {

    private static final AcVariableType[] BUS_VARIABLES = {BUS_V, BUS_PHI, BUS_V_ZERO, BUS_PHI_ZERO, BUS_V_NEGATIVE, BUS_PHI_NEGATIVE};

    /**
     * Normwise relative residual bound of each Newton solve with KLU: a backward stable solve gives about 1e-16 on
     * these 24 unknowns, KLU with its pivot threshold 1e-3 and refactorizations reusing the pivots a few orders of
     * magnitude more.
     */
    private static final double RESIDUAL_TOLERANCE = 1e-12;

    /**
     * Final states with KLU and with the dense LU: same Newton iterations, differences of round-off only.
     */
    private static final double STATE_TOLERANCE = 1e-9;

    private record NamedNetwork(String name, Supplier<Network> supplier) {
        @Override
        public String toString() {
            return name;
        }
    }

    private static Network withResistance(Network network) {
        for (Line line : network.getLines()) {
            line.setR(line.getX() / 10);
        }
        return network;
    }

    private static Network openPhaseB() {
        Network network = AsymmetricalLoadFlowTest.fourNodescreate();
        LineFortescue extension = network.getLine("B2_B3_fault").getExtension(LineFortescue.class);
        extension.setOpenPhaseA(false);
        extension.setOpenPhaseB(true);
        return network;
    }

    /**
     * Four node network without open phase, with a load unbalance of a given amount on one phase.
     */
    private static Network unbalanced(char phase, boolean active, boolean resistive) {
        Network network = AsymmetricalLoadFlowTest.fourNodescreate();
        network.getLine("B2_B3_fault").getExtension(LineFortescue.class).setOpenPhaseA(false);
        double[] delta = new double[6];
        delta[2 * (phase - 'a') + (active ? 0 : 1)] = 20;
        network.getLoad("LOAD_4").newExtension(LoadAsymmetricalAdder.class)
                .withDeltaPa(delta[0]).withDeltaQa(delta[1])
                .withDeltaPb(delta[2]).withDeltaQb(delta[3])
                .withDeltaPc(delta[4]).withDeltaQc(delta[5])
                .add();
        return resistive ? withResistance(network) : network;
    }

    /**
     * Four node network without any asymmetry, run as an asymmetrical load flow.
     */
    private static Network balanced() {
        Network network = AsymmetricalLoadFlowTest.fourNodescreate();
        network.getLine("B2_B3_fault").getExtension(LineFortescue.class).setOpenPhaseA(false);
        return network;
    }

    static Stream<NamedNetwork> fourNodeNetworks() {
        return Stream.of(
                new NamedNetwork("openPhaseA", AsymmetricalLoadFlowTest::fourNodescreate),
                new NamedNetwork("openPhaseB", AsymmetricalPairingTest::openPhaseB),
                new NamedNetwork("unbalancedLoad_R", () -> unbalanced('b', true, true)));
    }

    static Stream<NamedNetwork> sweep() {
        List<NamedNetwork> networks = new ArrayList<>();
        for (boolean resistive : new boolean[] {false, true}) {
            for (char phase : new char[] {'a', 'b', 'c'}) {
                for (boolean active : new boolean[] {true, false}) {
                    networks.add(new NamedNetwork("unbalanced_" + phase + (active ? "P" : "Q") + (resistive ? "_R" : ""),
                        () -> unbalanced(phase, active, resistive)));
                }
            }
        }
        return networks.stream();
    }

    private record Run(LfNetwork network, AcSolverStatus status, int iterations, Pairing pairing, List<String> variableOrder) {
    }

    private static AcLoadFlowParameters createParameters(Network network, MatrixFactory matrixFactory) {
        // pairing enabled for every matrix factory (AUTO would leave the dense LU unpaired)
        return createParameters(network, matrixFactory, JacobianNaturalPairingMode.ENABLED, false);
    }

    private static AcLoadFlowParameters createParameters(Network network, MatrixFactory matrixFactory, JacobianNaturalPairingMode mode,
                                                         boolean valueBased) {
        return createParameters(network, matrixFactory, mode, valueBased, AcLoadFlowParameters.PRESERVE_JACOBIAN_STRUCTURE_DEFAULT_VALUE);
    }

    private static AcLoadFlowParameters createParameters(Network network, MatrixFactory matrixFactory, JacobianNaturalPairingMode mode,
                                                         boolean valueBased, boolean preserveStructure) {
        LoadFlowParameters parameters = new LoadFlowParameters().setUseReactiveLimits(false).setDistributedSlack(false);
        OpenLoadFlowParameters parametersExt = OpenLoadFlowParameters.create(parameters)
                .setJacobianNaturalPairing(mode)
                .setAsymmetricalValueBasedSequencePairing(valueBased)
                .setPreserveJacobianStructure(preserveStructure)
                .setSlackBusSelectionMode(SlackBusSelectionMode.FIRST)
                .setAsymmetrical(true);
        return OpenLoadFlowParameters.createAcParameters(network, parameters, parametersExt, matrixFactory,
                new EvenShiloachGraphDecrementalConnectivityFactory<>());
    }

    /**
     * The {@code asymmetricalValueBasedSequencePairing} load flow parameter, off by default, reaches the creation
     * parameters of the AC equation system.
     */
    @Test
    void testValueBasedParameter() {
        OpenLoadFlowParameters parametersExt = new OpenLoadFlowParameters();
        assertFalse(parametersExt.isAsymmetricalValueBasedSequencePairing());
        assertFalse((boolean) parametersExt.toMap().get(OpenLoadFlowParameters.ASYMMETRICAL_VALUE_BASED_SEQUENCE_PAIRING_PARAM_NAME));
        LoadFlowParameters parameters = new LoadFlowParameters();
        assertFalse(OpenLoadFlowParameters.createAcParameters(parameters, parametersExt, new SparseMatrixFactory(),
                new EvenShiloachGraphDecrementalConnectivityFactory<>(), false, false).getEquationSystemCreationParameters().isValueBasedSequencePairing());
        parametersExt.update(Map.of(OpenLoadFlowParameters.ASYMMETRICAL_VALUE_BASED_SEQUENCE_PAIRING_PARAM_NAME, "true"));
        assertTrue(parametersExt.isAsymmetricalValueBasedSequencePairing());
        assertTrue(OpenLoadFlowParameters.createAcParameters(parameters, parametersExt, new SparseMatrixFactory(),
                new EvenShiloachGraphDecrementalConnectivityFactory<>(), false, false).getEquationSystemCreationParameters().isValueBasedSequencePairing());
    }

    /**
     * Pairing and solver order at the initial state, or after the load flow if {@code runLoadFlow}.
     */
    private static Run run(Network network, MatrixFactory matrixFactory, boolean runLoadFlow) {
        return run(network, matrixFactory, runLoadFlow, false);
    }

    private static Run run(Network network, MatrixFactory matrixFactory, boolean runLoadFlow, boolean valueBased) {
        AcLoadFlowParameters acParameters = createParameters(network, matrixFactory, JacobianNaturalPairingMode.ENABLED, valueBased);
        LfNetwork lfNetwork = Networks.load(network, acParameters.getNetworkParameters()).get(0);
        try (AcLoadFlowContext context = new AcLoadFlowContext(lfNetwork, acParameters)) {
            AcSolverStatus status = null;
            int iterations = 0;
            if (runLoadFlow) {
                AcLoadFlowResult result = new AcloadFlowEngine(context).run();
                status = result.getSolverStatus();
                iterations = result.getSolverIterations();
            } else {
                AcStateVectorUtil.initStateVector(lfNetwork, context.getEquationSystem(), acParameters.getVoltageInitializer());
            }
            var j = context.getJacobianMatrix();
            return new Run(lfNetwork, status, iterations, JacobianSolverLayoutTestUtil.getPairing(j, context.getEquationSystem()),
                    JacobianSolverLayoutTestUtil.getSolverVariableOrder(j, context.getEquationSystem()));
        }
    }

    private static String name(LfBus bus, AcEquationType type) {
        return bus.getId() + "/" + type;
    }

    private static String name(LfBus bus, AcVariableType type) {
        return bus.getId() + "/" + type;
    }

    private static void assertPair(Pairing pairing, LfBus bus, AcEquationType equationType, AcVariableType variableType) {
        assertEquals(name(bus, variableType), pairing.pairs().get(name(bus, equationType)), () -> "pairing " + pairing);
    }

    /**
     * Every equation paired; positive sequence pairs of the balanced load flow; sequence pairs inside their bus and
     * sequence, oriented (Ix, phi), (Iy, V) (at the initial state, sequence angles 0, dIx/dV is exactly zero on these
     * networks without resistance); the six items of each bus contiguous in the solver matrix.
     */
    private static void assertStructure(Run run) {
        Pairing pairing = run.pairing();
        assertEquals(List.of(), pairing.unpairedEquations(), () -> "pairing " + pairing);
        for (LfBus bus : run.network().getBuses()) {
            assertPair(pairing, bus, bus.isReference() ? BUS_TARGET_PHI : BUS_TARGET_P, BUS_PHI);
            assertPair(pairing, bus, bus.isGeneratorVoltageControlled() ? BUS_TARGET_V : BUS_TARGET_Q, BUS_V);
            assertPair(pairing, bus, BUS_TARGET_IX_ZERO, BUS_PHI_ZERO);
            assertPair(pairing, bus, BUS_TARGET_IY_ZERO, BUS_V_ZERO);
            assertPair(pairing, bus, BUS_TARGET_IX_NEGATIVE, BUS_PHI_NEGATIVE);
            assertPair(pairing, bus, BUS_TARGET_IY_NEGATIVE, BUS_V_NEGATIVE);

            int first = run.variableOrder().indexOf(name(bus, BUS_V));
            for (int k = 0; k < BUS_VARIABLES.length; k++) {
                assertEquals(name(bus, BUS_VARIABLES[k]), run.variableOrder().get(first + k), "bus items contiguous");
            }
        }
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("fourNodeNetworks")
    void testStructure(NamedNetwork network) {
        assertStructure(run(network.supplier().get(), new DenseMatrixFactory(), false));
        // at the initial state, the value-based orientation is the fixed one
        assertStructure(run(network.supplier().get(), new DenseMatrixFactory(), false, true));
        Run run = run(network.supplier().get(), new SparseMatrixFactory(), true);
        assertEquals(AcSolverStatus.CONVERGED, run.status());
        assertStructure(run);
    }

    private static double normInf(double[] vector) {
        double norm = 0;
        for (double value : vector) {
            norm = Math.max(norm, Math.abs(value));
        }
        return norm;
    }

    /**
     * Normwise relative residual of x as a solution of A^T x = b.
     */
    private static double residual(DenseMatrix a, double[] x, double[] b) {
        int n = b.length;
        double residual = 0;
        double norm = 0;
        for (int column = 0; column < n; column++) {
            double r = b[column];
            double rowNorm = 0;
            for (int row = 0; row < n; row++) {
                r -= a.get(row, column) * x[row];
                rowNorm += Math.abs(a.get(row, column));
            }
            residual = Math.max(residual, Math.abs(r));
            norm = Math.max(norm, rowNorm);
        }
        return residual / (norm * normInf(x) + normInf(b));
    }

    /**
     * Newton-Raphson iterations with KLU through the Jacobian matrix of the load flow (paired layout), checking the
     * residual of each solve on the model matrix.
     *
     * @return the number of solves
     */
    private static int checkNewtonSolves(Network network) {
        return checkNewtonSolves(network, new SparseMatrixFactory());
    }

    private static int checkNewtonSolves(Network network, MatrixFactory matrixFactory) {
        AcLoadFlowParameters acParameters = createParameters(network, matrixFactory);
        LfNetwork lfNetwork = Networks.load(network, acParameters.getNetworkParameters()).get(0);
        try (AcLoadFlowContext context = new AcLoadFlowContext(lfNetwork, acParameters)) {
            var equationSystem = context.getEquationSystem();
            AcStateVectorUtil.initStateVector(lfNetwork, equationSystem, acParameters.getVoltageInitializer());
            for (int iteration = 0; iteration < 20; iteration++) {
                double[] mismatch = context.getEquationVector().getArray().clone();
                Vectors.minus(mismatch, context.getTargetVector().getArray());
                if (normInf(mismatch) < 1e-12) {
                    return iteration;
                }
                double[] dx = mismatch.clone();
                context.getJacobianMatrix().solveTransposed(dx);
                double residual = residual(context.getJacobianMatrix().getMatrix().toDense(), dx, mismatch);
                assertTrue(residual <= RESIDUAL_TOLERANCE, "solve " + iteration + " residual " + residual);
                equationSystem.getStateVector().minus(dx);
            }
        }
        return fail("no convergence");
    }

    private static void assertPhasorEquals(double expectedV, double expectedAngle, double v, double angle, String message) {
        assertEquals(expectedV * Math.cos(expectedAngle), v * Math.cos(angle), STATE_TOLERANCE, message);
        assertEquals(expectedV * Math.sin(expectedAngle), v * Math.sin(angle), STATE_TOLERANCE, message);
    }

    /**
     * With KLU, convergence, residual of each Newton solve, and the same iterations and states as with the dense
     * LU.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("sweep")
    void testSweepWithKlu(NamedNetwork network) {
        assertTrue(checkNewtonSolves(network.supplier().get()) > 1);
        Run klu = run(network.supplier().get(), new SparseMatrixFactory(), true);
        Run dense = run(network.supplier().get(), new DenseMatrixFactory(), true);
        assertEquals(AcSolverStatus.CONVERGED, klu.status());
        assertEquals(AcSolverStatus.CONVERGED, dense.status());
        assertEquals(dense.iterations(), klu.iterations());
        for (LfBus bus : klu.network().getBuses()) {
            LfBus denseBus = dense.network().getBusById(bus.getId());
            LfAsymBus asym = bus.getAsym();
            LfAsymBus denseAsym = denseBus.getAsym();
            assertPhasorEquals(denseBus.getV(), denseBus.getAngle(), bus.getV(), bus.getAngle(), bus.getId() + " positive");
            assertPhasorEquals(denseAsym.getVz(), denseAsym.getAngleZ(), asym.getVz(), asym.getAngleZ(), bus.getId() + " zero");
            assertPhasorEquals(denseAsym.getVn(), denseAsym.getAngleN(), asym.getVn(), asym.getAngleN(), bus.getId() + " negative");
        }
    }

    /**
     * With the block LU solver: each bus is three 2x2 blocks (one per sequence, decision D7 of the solver design), with
     * the 2x2 kernel and no padding; residual of each Newton solve, and the same iterations and states as with the
     * dense LU, whatever the sequence angles of the unbalanced cases (requirement R56).
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("sweep")
    void testSweepWithBlockLu(NamedNetwork network) {
        assertTrue(checkNewtonSolves(network.supplier().get(), new BlockLuMatrixFactory()) > 1);
        Network iidm = network.supplier().get();
        AcLoadFlowParameters acParameters = createParameters(iidm, new BlockLuMatrixFactory());
        LfNetwork lfNetwork = Networks.load(iidm, acParameters.getNetworkParameters()).get(0);
        try (AcLoadFlowContext context = new AcLoadFlowContext(lfNetwork, acParameters)) {
            AcStateVectorUtil.initStateVector(lfNetwork, context.getEquationSystem(), acParameters.getVoltageInitializer());
            var j = context.getJacobianMatrix();
            Map<String, Integer> blocks = JacobianSolverLayoutTestUtil.getSolverBlocks(j, context.getEquationSystem());
            for (LfBus bus : lfNetwork.getBuses()) {
                int positive = blocks.get(name(bus, BUS_PHI));
                int zero = blocks.get(name(bus, BUS_PHI_ZERO));
                int negative = blocks.get(name(bus, BUS_PHI_NEGATIVE));
                assertEquals(positive, blocks.get(name(bus, BUS_V)));
                assertEquals(zero, blocks.get(name(bus, BUS_V_ZERO)));
                assertEquals(negative, blocks.get(name(bus, BUS_V_NEGATIVE)));
                assertEquals(3, Set.of(positive, zero, negative).size());
            }
            LuAnalysis analysis = JacobianSolverLayoutTestUtil.analyzeSolverMatrix(j);
            assertEquals(2, analysis.kernelBlockSize());
            assertEquals(0, analysis.paddingCount());
        }
        Run blockLu = run(network.supplier().get(), new BlockLuMatrixFactory(), true);
        Run dense = run(network.supplier().get(), new DenseMatrixFactory(), true);
        assertEquals(AcSolverStatus.CONVERGED, blockLu.status());
        assertEquals(dense.iterations(), blockLu.iterations());
        for (LfBus bus : blockLu.network().getBuses()) {
            LfBus denseBus = dense.network().getBusById(bus.getId());
            LfAsymBus asym = bus.getAsym();
            LfAsymBus denseAsym = denseBus.getAsym();
            assertPhasorEquals(denseBus.getV(), denseBus.getAngle(), bus.getV(), bus.getAngle(), bus.getId() + " positive");
            assertPhasorEquals(denseAsym.getVz(), denseAsym.getAngleZ(), asym.getVz(), asym.getAngleZ(), bus.getId() + " zero");
            assertPhasorEquals(denseAsym.getVn(), denseAsym.getAngleN(), asym.getVn(), asym.getAngleN(), bus.getId() + " negative");
        }
    }

    /**
     * Check the rotation of a sequence angle with respect to a reference, in degrees, modulo 180 degrees (a polar
     * Newton-Raphson may converge to a negative magnitude with the opposite angle).
     */
    private static void assertRotation(double expectedDegrees, double angle, double reference, String message) {
        double d = Math.toDegrees(angle - reference) - expectedDegrees;
        double error = Math.abs(((d % 180) + 270) % 180 - 90);
        assertTrue(error <= 3, message + ": rotation " + Math.toDegrees(angle - reference) + " degrees, expected " + expectedDegrees + " (mod 180)");
    }

    private static LfAsymBus loadBusAfterRun(Network network) {
        Run run = run(network, new DenseMatrixFactory(), true);
        assertEquals(AcSolverStatus.CONVERGED, run.status());
        return run.network().getBuses().stream().filter(bus -> bus.getId().startsWith("VL_4")).findFirst().orElseThrow().getAsym();
    }

    /**
     * A guard of the sequence model the sweep relies on (independent of the pairing): for the same power, a single
     * phase unbalance current on phase b is {@code a^2} times the one on phase a ({@code a = e^{j 120 deg}}), and on
     * phase c {@code a} times. With {@code I_0 = I_k / 3} and {@code I_2 = (I_a + a^2 I_b + a I_c) / 3}, moving the
     * unbalance from a to b rotates the zero sequence current, hence the zero sequence voltage at the load bus, by
     * -120 degrees and the negative sequence one by +120 degrees (a to c: +120 / -120). A reactive unbalance instead of
     * an active one rotates both by -90 degrees. Checked modulo 180 degrees, within 3 degrees (the network angles
     * between the slack bus and the load bus are about 1 degree).
     */
    @Test
    void testSequenceAngleRotations() {
        LfAsymBus aP = loadBusAfterRun(unbalanced('a', true, false));
        LfAsymBus bP = loadBusAfterRun(unbalanced('b', true, false));
        LfAsymBus cP = loadBusAfterRun(unbalanced('c', true, false));
        LfAsymBus aQ = loadBusAfterRun(unbalanced('a', false, false));
        assertRotation(-120, bP.getAngleZ(), aP.getAngleZ(), "zero sequence, a to b");
        assertRotation(120, bP.getAngleN(), aP.getAngleN(), "negative sequence, a to b");
        assertRotation(120, cP.getAngleZ(), aP.getAngleZ(), "zero sequence, a to c");
        assertRotation(-120, cP.getAngleN(), aP.getAngleN(), "negative sequence, a to c");
        assertRotation(-90, aQ.getAngleZ(), aP.getAngleZ(), "zero sequence, P to Q");
        assertRotation(-90, aQ.getAngleN(), aP.getAngleN(), "negative sequence, P to Q");
    }

    /**
     * A network without any asymmetry run as an asymmetrical load flow. The zero and negative sequence voltages
     * converge to zero, where the polar formulation is singular (the angle columns of the Jacobian are proportional to
     * the sequence magnitudes): KLU must still converge in the same iterations as the dense LU.
     */
    @Test
    void testBalancedNetwork() {
        Run klu = run(balanced(), new SparseMatrixFactory(), true);
        Run dense = run(balanced(), new DenseMatrixFactory(), true);
        assertEquals(AcSolverStatus.CONVERGED, klu.status());
        assertEquals(AcSolverStatus.CONVERGED, dense.status());
        assertEquals(dense.iterations(), klu.iterations());
        assertStructure(klu);
        for (LfBus bus : klu.network().getBuses()) {
            assertTrue(Math.abs(bus.getAsym().getVz()) <= 1e-6, bus.getId() + " zero sequence " + bus.getAsym().getVz());
            assertTrue(Math.abs(bus.getAsym().getVn()) <= 1e-6, bus.getId() + " negative sequence " + bus.getAsym().getVn());
        }
    }

    /**
     * Final state of a load flow with a given pairing mode, and whether its Jacobian has a solver layout.
     */
    private static double[] runWithMode(Network network, MatrixFactory matrixFactory, JacobianNaturalPairingMode mode, boolean[] hasLayout) {
        AcLoadFlowParameters acParameters = createParameters(network, matrixFactory, mode, false);
        LfNetwork lfNetwork = Networks.load(network, acParameters.getNetworkParameters()).get(0);
        try (AcLoadFlowContext context = new AcLoadFlowContext(lfNetwork, acParameters)) {
            assertEquals(AcSolverStatus.CONVERGED, new AcloadFlowEngine(context).run().getSolverStatus());
            hasLayout[0] = JacobianLayoutInvariants.hasSolverLayout(context.getJacobianMatrix());
            return lfNetwork.getBuses().stream()
                    .flatMapToDouble(bus -> DoubleStream.of(bus.getV(), bus.getAngle(), bus.getAsym().getVz(), bus.getAsym().getAngleZ(),
                            bus.getAsym().getVn(), bus.getAsym().getAngleN()))
                    .toArray();
        }
    }

    /**
     * The asymmetrical load flow follows the {@code jacobianNaturalPairing} parameter as the balanced AC load flow:
     * paired with AUTO and KLU, not paired when disabled nor with AUTO and the dense LU. The pairing does not change
     * the solution (same Newton iterates up to round-off).
     */
    @Test
    void testPairingMode() {
        boolean[] hasLayout = new boolean[1];
        double[] paired = runWithMode(unbalanced('a', true, true), new SparseMatrixFactory(), JacobianNaturalPairingMode.AUTO, hasLayout);
        assertTrue(hasLayout[0]);
        double[] disabled = runWithMode(unbalanced('a', true, true), new SparseMatrixFactory(), JacobianNaturalPairingMode.DISABLED, hasLayout);
        assertFalse(hasLayout[0]);
        assertArrayEquals(paired, disabled, STATE_TOLERANCE);
        runWithMode(unbalanced('a', true, true), new DenseMatrixFactory(), JacobianNaturalPairingMode.AUTO, hasLayout);
        assertFalse(hasLayout[0]);
    }

    private record StructureChangeRun(Pairing pairingAfterChange, int flippedPairs, double[] state, int iterations) {
    }

    /**
     * Newton-Raphson iterations with KLU, with a structure change at a given iteration (a sequence current balance
     * deactivated and reactivated), checking the residual of each solve on the model matrix and the orientation of
     * each sequence pair after the change: without structure preservation, the pairing is computed again at the
     * current state, and for the value-based orientation each sequence pair is on the diagonal of its 2x2 block with
     * the larger product of entries (read from the model matrix); with structure preservation, the structure restored
     * keeps the pairing of the reference structure, computed at the initial state.
     */
    private static StructureChangeRun runWithStructureChange(Network network, boolean valueBased, boolean preserveStructure, int changeIteration) {
        AcLoadFlowParameters acParameters = createParameters(network, new SparseMatrixFactory(), JacobianNaturalPairingMode.ENABLED, valueBased,
                preserveStructure);
        LfNetwork lfNetwork = Networks.load(network, acParameters.getNetworkParameters()).get(0);
        try (AcLoadFlowContext context = new AcLoadFlowContext(lfNetwork, acParameters)) {
            var equationSystem = context.getEquationSystem();
            var j = context.getJacobianMatrix();
            AcStateVectorUtil.initStateVector(lfNetwork, equationSystem, acParameters.getVoltageInitializer());
            Pairing pairingAfterChange = null;
            int flippedPairs = 0;
            for (int iteration = 0; iteration < 30; iteration++) {
                double[] mismatch = context.getEquationVector().getArray().clone();
                Vectors.minus(mismatch, context.getTargetVector().getArray());
                if (normInf(mismatch) < 1e-12) {
                    assertNotNull(pairingAfterChange, "structure change done");
                    return new StructureChangeRun(pairingAfterChange, flippedPairs, equationSystem.getStateVector().get().clone(), iteration);
                }
                if (iteration == changeIteration) {
                    var equation = equationSystem.getEquation(lfNetwork.getBus(0).getNum(), BUS_TARGET_IX_ZERO).orElseThrow();
                    equation.setActive(false);
                    equation.setActive(true);
                    pairingAfterChange = JacobianSolverLayoutTestUtil.getPairing(j, equationSystem);
                    // a preserved structure restored keeps the pairing computed at the initial state: no value-based orientation
                    boolean orientedByValues = valueBased && !preserveStructure;
                    flippedPairs = checkSequenceOrientation(pairingAfterChange, j.getMatrix().toDense(), equationSystem, lfNetwork, orientedByValues);
                }
                double[] dx = mismatch.clone();
                j.solveTransposed(dx);
                double residual = residual(j.getMatrix().toDense(), dx, mismatch);
                assertTrue(residual <= RESIDUAL_TOLERANCE, "solve " + iteration + " residual " + residual);
                equationSystem.getStateVector().minus(dx);
            }
        }
        return fail("no convergence");
    }

    /**
     * @return the number of sequence pairs oriented (Ix, V), (Iy, phi)
     */
    private static int checkSequenceOrientation(Pairing pairing, DenseMatrix a, EquationSystem<AcVariableType, AcEquationType> equationSystem,
                                                LfNetwork network, boolean valueBased) {
        AcEquationType[][] equations = {{BUS_TARGET_IX_ZERO, BUS_TARGET_IY_ZERO}, {BUS_TARGET_IX_NEGATIVE, BUS_TARGET_IY_NEGATIVE}};
        AcVariableType[][] variables = {{BUS_V_ZERO, BUS_PHI_ZERO}, {BUS_V_NEGATIVE, BUS_PHI_NEGATIVE}};
        int flipped = 0;
        for (LfBus bus : network.getBuses()) {
            for (int s = 0; s < 2; s++) {
                int ix = equationSystem.getEquation(bus.getNum(), equations[s][0]).orElseThrow().getColumn();
                int iy = equationSystem.getEquation(bus.getNum(), equations[s][1]).orElseThrow().getColumn();
                int v = equationSystem.getVariable(bus.getNum(), variables[s][0]).getRow();
                int phi = equationSystem.getVariable(bus.getNum(), variables[s][1]).getRow();
                boolean ixWithMagnitude = name(bus, variables[s][0]).equals(pairing.pairs().get(name(bus, equations[s][0])));
                if (ixWithMagnitude) {
                    flipped++;
                    assertPair(pairing, bus, equations[s][1], variables[s][1]);
                } else {
                    assertPair(pairing, bus, equations[s][0], variables[s][1]);
                    assertPair(pairing, bus, equations[s][1], variables[s][0]);
                }
                boolean expected = valueBased && Math.abs(a.get(v, ix) * a.get(phi, iy)) > Math.abs(a.get(phi, ix) * a.get(v, iy));
                assertEquals(expected, ixWithMagnitude, bus.getId() + " " + equations[s][0]);
            }
        }
        return flipped;
    }

    /**
     * Orientation of the sequence pairs after a structure change at a state where the sequence angles have rotated
     * (active power unbalance with X/R = 10, whose sequence voltage angles turn by about 90 degrees during the Newton
     * iterations): the value-based orientation follows the rotation, the fixed one does not, and both give the same
     * solution in the same number of iterations. With structure preservation, the structure restored after the change
     * keeps the pairing of the reference structure, computed at the initial state where both orientations are the
     * same: no pair is flipped, and the solution is the same.
     */
    @Test
    void testValueBasedOrientationAfterRotation() {
        // at iteration 8, 7 of the 8 sequence blocks have rotated past 45 degrees
        StructureChangeRun fixed = runWithStructureChange(unbalanced('a', true, true), false, false, 8);
        StructureChangeRun valueBased = runWithStructureChange(unbalanced('a', true, true), true, false, 8);
        assertEquals(0, fixed.flippedPairs());
        assertTrue(valueBased.flippedPairs() > 0);
        assertEquals(fixed.iterations(), valueBased.iterations());
        assertArrayEquals(fixed.state(), valueBased.state(), STATE_TOLERANCE);
        StructureChangeRun preserved = runWithStructureChange(unbalanced('a', true, true), true, true, 8);
        assertEquals(0, preserved.flippedPairs());
        assertEquals(fixed.iterations(), preserved.iterations());
        assertArrayEquals(fixed.state(), preserved.state(), STATE_TOLERANCE);
    }
}
