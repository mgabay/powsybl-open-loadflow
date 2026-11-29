/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.dc;

import com.powsybl.ieeecdf.converter.IeeeCdfNetworkFactory;
import com.powsybl.iidm.network.Generator;
import com.powsybl.iidm.network.Injection;
import com.powsybl.iidm.network.Network;
import com.powsybl.iidm.network.TopologyKind;
import com.powsybl.iidm.network.VoltageLevel;
import com.powsybl.iidm.network.extensions.ReferencePriority;
import com.powsybl.math.matrix.DenseMatrix;
import com.powsybl.math.matrix.DenseMatrixFactory;
import com.powsybl.math.matrix.MatrixFactory;
import com.powsybl.math.matrix.SparseMatrixFactory;
import com.powsybl.openloadflow.dc.equations.DcEquationSystemCreationParameters;
import com.powsybl.openloadflow.dc.equations.DcEquationSystemCreator;
import com.powsybl.openloadflow.dc.equations.DcEquationType;
import com.powsybl.openloadflow.dc.equations.DcVariableType;
import com.powsybl.openloadflow.equations.EquationSystem;
import com.powsybl.openloadflow.equations.JacobianLayoutInvariants;
import com.powsybl.openloadflow.equations.JacobianMatrix;
import com.powsybl.openloadflow.equations.JacobianSolverLayoutTestUtil;
import com.powsybl.openloadflow.equations.JacobianSolverLayoutTestUtil.Pairing;
import com.powsybl.openloadflow.network.*;
import com.powsybl.openloadflow.network.impl.LfNetworkLoaderImpl;
import com.powsybl.openloadflow.network.util.UniformValueVoltageInitializer;
import com.powsybl.openloadflow.test.networks.HvdcNetworkFactory;
import com.powsybl.openloadflow.test.networks.NodeBreakerNetworkFactory;
import com.powsybl.openloadflow.test.networks.PhaseControlFactory;
import com.powsybl.openloadflow.test.networks.VoltageControlNetworkFactory;
import com.powsybl.openloadflow.test.networks.ZeroImpedanceNetworkFactory;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

import java.util.ArrayDeque;
import java.util.Arrays;
import java.util.Deque;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Natural pairing of DC equation systems ({@code DcEquationVariablePairing}): identity on plain networks (no layout at all), complete pairing with zero
 * impedance trees and with a reference bus different from the slack bus, and accuracy of the KLU solves.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class DcEquationVariablePairingTest {

    /**
     * Componentwise backward error bound of a KLU solve with the natural pairing. The DC systems below are small and
     * well conditioned once paired (measured 1e-17 .. 1e-15). On large systems the gap is wide: on RTE 6515 with a
     * reference generator away from the slack bus, KLU gives 1.2e-11 .. 2.7e-10 without the pairing (off-diagonal
     * pivots) and 7e-16 .. 9e-15 with it.
     */
    private static final double MAX_BACKWARD_ERROR = 1e-14;

    /**
     * Relative difference between KLU and dense LU solutions of the same DC system (round-off only).
     */
    private static final double SOLUTION_TOLERANCE = 1e-12;

    private record NamedNetwork(String name, Supplier<Network> supplier, boolean breakers) {
        @Override
        public String toString() {
            return name;
        }
    }

    /**
     * One DC system solved for its target vector.
     *
     * @param identity whether the model pairing declared the identity (no pairing computed, no layout)
     * @param pairing pairing of the solver layout (identity if no layout), null without model pairing
     * @param displacedCount number of pairs whose equation column differs from the variable row
     * @param x solution, by model row
     * @param backwardError componentwise backward error of the solve
     */
    private record Solution(LfNetwork network, boolean identity, boolean hasLayout, Pairing pairing, int displacedCount,
                            double[] x, double backwardError) {
    }

    private static LfNetwork load(Network network, SlackBusSelector slackBusSelector, boolean referencePriority, boolean breakers) {
        LfNetworkParameters parameters = new LfNetworkParameters()
                .setSlackBusSelector(slackBusSelector)
                .setBreakers(breakers)
                .setHvdcAcEmulation(true);
        if (referencePriority) {
            parameters.setReferenceBusSelector(ReferenceBusSelector.fromMode(ReferenceBusSelectionMode.GENERATOR_REFERENCE_PRIORITY));
        }
        return LfNetwork.load(network, new LfNetworkLoaderImpl(), parameters).get(0);
    }

    private static DcEquationSystemCreationParameters creationParameters() {
        // phase shifters get an angle variable and its target equation, as in sensitivity analysis
        return new DcEquationSystemCreationParameters().setForcePhaseControlOffAndAddAngle1Var(true);
    }

    /**
     * Componentwise backward error (Oettli-Prager) of x as a solution of A^T x = b, A by (row, column).
     */
    private static double backwardError(DenseMatrix a, double[] x, double[] b) {
        double error = 0;
        for (int c = 0; c < a.getColumnCount(); c++) {
            double residual = b[c];
            double scale = Math.abs(b[c]);
            for (int i = 0; i < a.getRowCount(); i++) {
                residual -= a.get(i, c) * x[i];
                scale += Math.abs(a.get(i, c) * x[i]);
            }
            if (scale > 0) {
                error = Math.max(error, Math.abs(residual) / scale);
            }
        }
        return error;
    }

    private static Solution solve(LfNetwork lfNetwork, MatrixFactory matrixFactory, boolean modelPairing) {
        EquationSystem<DcVariableType, DcEquationType> equationSystem = new DcEquationSystemCreator(lfNetwork, creationParameters()).create(true);
        if (!modelPairing) {
            equationSystem.setVariablePairing(null);
        }
        DcLoadFlowEngine.initStateVector(lfNetwork, equationSystem, new UniformValueVoltageInitializer());
        try (var targetVector = new DcTargetVector(lfNetwork, equationSystem);
             var j = new JacobianMatrix<>(equationSystem, matrixFactory, true, true)) {
            return solve(lfNetwork, equationSystem, targetVector, j, modelPairing);
        }
    }

    private static Solution solve(LfNetwork lfNetwork, EquationSystem<DcVariableType, DcEquationType> equationSystem,
                                  DcTargetVector targetVector, JacobianMatrix<DcVariableType, DcEquationType> j, boolean modelPairing) {
        double[] b = targetVector.getArray().clone();
        double[] x = b.clone();
        j.solveTransposed(x);
        boolean identity = JacobianSolverLayoutTestUtil.isIdentityModelPairing(equationSystem);
        boolean hasLayout = JacobianLayoutInvariants.hasSolverLayout(j);
        Pairing pairing = null;
        int displacedCount = 0;
        if (modelPairing) {
            pairing = JacobianSolverLayoutTestUtil.getPairing(j, equationSystem);
            List<String> columnNames = equationSystem.getColumnNames();
            List<String> rowNames = equationSystem.getRowNames();
            for (Map.Entry<String, String> pair : pairing.pairs().entrySet()) {
                if (columnNames.indexOf(pair.getKey()) != rowNames.indexOf(pair.getValue())) {
                    displacedCount++;
                }
            }
            // layout consistency, and residuals of double[] and DenseMatrix solves in both directions
            JacobianLayoutInvariants.check(j, 1e-12);
        }
        return new Solution(lfNetwork, identity, hasLayout, pairing, displacedCount, x, backwardError(j.getMatrix().toDense(), x, b));
    }

    private static String name(String elementId, Enum<?> type) {
        return elementId + "/" + type;
    }

    private static void assertPair(Pairing pairing, String equationElementId, DcEquationType equationType,
                                   String variableElementId, DcVariableType variableType) {
        assertEquals(name(variableElementId, variableType), pairing.pairs().get(name(equationElementId, equationType)),
                () -> "pairing " + pairing);
    }

    private static void assertFullyPaired(Pairing pairing) {
        assertEquals(List.of(), pairing.unpairedEquations(), () -> "pairing " + pairing);
        assertEquals(List.of(), pairing.unpairedVariables(), () -> "pairing " + pairing);
    }

    /**
     * Every angle equality is paired with the angle of one of its buses, every dummy flow of a spanning tree branch
     * with the balance of one of its buses.
     *
     * @return the number of angle equalities (active spanning tree branches)
     */
    private static int assertZeroImpedancePairs(Pairing pairing, LfNetwork network) {
        int edgeCount = 0;
        for (LfBranch branch : network.getBranches()) {
            if (branch.getBus1() == null || branch.getBus2() == null) {
                continue;
            }
            List<String> ends = List.of(name(branch.getBus1().getId(), DcVariableType.BUS_PHI), name(branch.getBus2().getId(), DcVariableType.BUS_PHI));
            String angle = pairing.pairs().get(name(branch.getId(), DcEquationType.ZERO_PHI));
            if (angle != null) {
                edgeCount++;
                assertTrue(ends.contains(angle), angle);
                String dummy = name(branch.getId(), DcVariableType.DUMMY_P);
                long balances = pairing.pairs().entrySet().stream()
                        .filter(e -> e.getValue().equals(dummy))
                        .filter(e -> e.getKey().equals(name(branch.getBus1().getId(), DcEquationType.BUS_TARGET_P))
                                || e.getKey().equals(name(branch.getBus2().getId(), DcEquationType.BUS_TARGET_P)))
                        .count();
                assertEquals(1, balances, () -> "dummy flow of " + branch.getId() + " in " + pairing);
            }
        }
        return edgeCount;
    }

    private static void assertSameSolution(Solution expected, Solution actual) {
        assertEquals(expected.x().length, actual.x().length);
        double scale = Arrays.stream(expected.x()).map(Math::abs).max().orElse(0) + 1;
        for (int i = 0; i < expected.x().length; i++) {
            assertEquals(expected.x()[i], actual.x()[i], SOLUTION_TOLERANCE * scale, "variable " + i);
        }
    }

    // ---- plain networks: identity, no layout

    static Stream<NamedNetwork> plainNetworks() {
        return Stream.of(new NamedNetwork("IEEE14", IeeeCdfNetworkFactory::create14, false),
                new NamedNetwork("phaseShifter", PhaseControlFactory::createNetworkWithT2wt, false),
                new NamedNetwork("hvdcAcEmulation", HvdcNetworkFactory::createWithHvdcInAcEmulation, false));
    }

    /**
     * Networks without zero impedance branch, reference bus = slack bus: the model numbering already pairs every
     * equation (phase shifter angle targets and HVDC AC emulation included), the model pairing says so before any
     * computation and the LU gets the model matrix itself.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("plainNetworks")
    void testPlainNetworkIsIdentity(NamedNetwork network) {
        LfNetwork lfNetwork = load(network.supplier().get(), new MostMeshedSlackBusSelector(), false, false);
        Solution solution = solve(lfNetwork, new SparseMatrixFactory(), true);
        assertTrue(solution.identity());
        assertFalse(solution.hasLayout());
        assertFullyPaired(solution.pairing());
        assertTrue(solution.backwardError() <= MAX_BACKWARD_ERROR, "backward error " + solution.backwardError());
        assertSameSolution(solve(load(network.supplier().get(), new MostMeshedSlackBusSelector(), false, false), new DenseMatrixFactory(), false), solution);
    }

    // ---- zero impedance trees

    static Stream<NamedNetwork> zeroImpedanceNetworks() {
        return Stream.of(new NamedNetwork("voltageControl", ZeroImpedanceNetworkFactory::createWithVoltageControl, false),
                new NamedNetwork("threeBusesLoop", ZeroImpedanceNetworkFactory::createWith3BusesNonImpedantSubNetwork, false),
                new NamedNetwork("threeWindingsTransformer", ZeroImpedanceNetworkFactory::createWithNonImpedantThreeWindingsTransformer, false),
                new NamedNetwork("nodeBreaker4Bars", NodeBreakerNetworkFactory::createWith4Bars, true));
    }

    /**
     * Zero impedance trees: complete pairing, angle equalities with a bus angle of their
     * branch and dummy flows with a bus balance of their branch; with the reference bus as slack bus, only the two
     * columns of each tree branch move (row permutation identity), and KLU gives the dense LU solution.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("zeroImpedanceNetworks")
    void testZeroImpedanceTrees(NamedNetwork network) {
        LfNetwork lfNetwork = load(network.supplier().get(), new MostMeshedSlackBusSelector(), false, network.breakers());
        Solution solution = solve(lfNetwork, new SparseMatrixFactory(), true);
        assertFalse(solution.identity());
        assertFullyPaired(solution.pairing());
        int edgeCount = assertZeroImpedancePairs(solution.pairing(), lfNetwork);
        assertTrue(edgeCount > 0, "no zero impedance tree in " + network);
        assertTrue(solution.hasLayout());
        assertEquals(2 * edgeCount, solution.displacedCount());
        assertTrue(solution.backwardError() <= MAX_BACKWARD_ERROR, "backward error " + solution.backwardError());
        assertSameSolution(solve(load(network.supplier().get(), new MostMeshedSlackBusSelector(), false, network.breakers()),
                new DenseMatrixFactory(), false), solution);
    }

    /**
     * The tree b2 = b3 (zero impedance z23) has neither the reference nor the slack bus, and b3 (lowest number of the
     * tree) is only connected through l23, parallel to z23: its balance derivative on its own angle cancels once the
     * tree is contracted. The tree is closed on b2, connected to the slack bus b1 by l12.
     */
    @Test
    void testZeroImpedanceTreeRootConnectedOutside() {
        Network network = Network.create("rootTest", "test");
        for (String id : List.of("b3", "b1", "b2")) {
            VoltageLevel vl = network.newVoltageLevel().setId("vl" + id.substring(1)).setNominalV(225).setTopologyKind(TopologyKind.BUS_BREAKER).add();
            vl.getBusBreakerView().newBus().setId(id).add();
        }
        network.getVoltageLevel("vl1").newGenerator().setId("g1").setBus("b1").setConnectableBus("b1")
                .setMinP(0).setMaxP(500).setTargetP(100).setTargetV(225).setVoltageRegulatorOn(true).add();
        network.getVoltageLevel("vl2").newLoad().setId("ld2").setBus("b2").setConnectableBus("b2").setP0(60).setQ0(10).add();
        network.getVoltageLevel("vl3").newLoad().setId("ld3").setBus("b3").setConnectableBus("b3").setP0(40).setQ0(5).add();
        network.newLine().setId("l12").setBus1("b1").setConnectableBus1("b1").setBus2("b2").setConnectableBus2("b2")
                .setR(1).setX(10).add();
        network.newLine().setId("z23").setBus1("b2").setConnectableBus1("b2").setBus2("b3").setConnectableBus2("b3")
                .setR(0).setX(0).add();
        network.newLine().setId("l23").setBus1("b2").setConnectableBus1("b2").setBus2("b3").setConnectableBus2("b3")
                .setR(1).setX(10).add();
        LfNetwork lfNetwork = load(network, new NameSlackBusSelector("vl1_0"), false, false);
        assertTrue(lfNetwork.getBusById("vl3_0").getNum() < lfNetwork.getBusById("vl2_0").getNum());
        Solution solution = solve(lfNetwork, new SparseMatrixFactory(), true);
        assertPair(solution.pairing(), "vl2_0", DcEquationType.BUS_TARGET_P, "vl2_0", DcVariableType.BUS_PHI);
        assertPair(solution.pairing(), "z23", DcEquationType.ZERO_PHI, "vl3_0", DcVariableType.BUS_PHI);
        assertPair(solution.pairing(), "vl3_0", DcEquationType.BUS_TARGET_P, "z23", DcVariableType.DUMMY_P);
        assertFullyPaired(solution.pairing());
        assertTrue(solution.backwardError() <= MAX_BACKWARD_ERROR, "backward error " + solution.backwardError());
        assertSameSolution(solve(load(network, new NameSlackBusSelector("vl1_0"), false, false), new DenseMatrixFactory(), false), solution);
    }

    // ---- reference bus different from the slack bus

    /**
     * Number of branches of a shortest path between two buses, through connected branches (independent of the pairing
     * code: plain breadth first search on the network).
     */
    private static int shortestPathLength(LfNetwork network, LfBus from, LfBus to) {
        int[] distance = new int[network.getBuses().size()];
        Arrays.fill(distance, -1);
        Deque<LfBus> queue = new ArrayDeque<>();
        distance[from.getNum()] = 0;
        queue.add(from);
        while (!queue.isEmpty()) {
            LfBus bus = queue.poll();
            for (LfBranch branch : bus.getBranches()) {
                LfBus other = branch.getBus1() == bus ? branch.getBus2() : branch.getBus1();
                if (other != null && distance[other.getNum()] == -1) {
                    distance[other.getNum()] = distance[bus.getNum()] + 1;
                    queue.add(other);
                }
            }
        }
        return distance[to.getNum()];
    }

    /**
     * Reference generator away from the slack bus: the balance of the reference bus and the angle of
     * the slack bus have no bus-local pair; they are paired along a shortest path, each balance with the angle of the
     * next bus. Complete pairing, nonzero paired diagonal, KLU backward error at round-off level.
     */
    @Test
    void testReferenceBusDifferentFromSlackBus() {
        Network network = IeeeCdfNetworkFactory.create118();
        List<Generator> generators = network.getGeneratorStream().toList();
        ReferencePriority.set(generators.get(generators.size() - 1), 1);
        LfNetwork lfNetwork = load(network, new MostMeshedSlackBusSelector(), true, false);
        LfBus referenceBus = lfNetwork.getBuses().stream().filter(LfBus::isReference).findFirst().orElseThrow();
        LfBus slackBus = slackBus(lfNetwork);
        assertNotSame(referenceBus, slackBus);
        int pathLength = shortestPathLength(lfNetwork, referenceBus, slackBus);
        assertTrue(pathLength > 1, "path length " + pathLength);

        Solution solution = solve(lfNetwork, new SparseMatrixFactory(), true);
        assertFalse(solution.identity());
        assertFullyPaired(solution.pairing());
        assertPair(solution.pairing(), referenceBus.getId(), DcEquationType.BUS_TARGET_PHI, referenceBus.getId(), DcVariableType.BUS_PHI);
        long crossPairs = solution.pairing().pairs().entrySet().stream()
                .filter(e -> e.getKey().endsWith("/" + DcEquationType.BUS_TARGET_P) && e.getValue().endsWith("/" + DcVariableType.BUS_PHI))
                .filter(e -> !e.getKey().split("/")[0].equals(e.getValue().split("/")[0]))
                .count();
        assertEquals(pathLength, crossPairs);
        assertTrue(solution.pairing().pairs().containsValue(name(slackBus.getId(), DcVariableType.BUS_PHI)));
        assertTrue(solution.backwardError() <= MAX_BACKWARD_ERROR, "backward error " + solution.backwardError());

        Network referenceNetwork = IeeeCdfNetworkFactory.create118();
        ReferencePriority.set(referenceNetwork.getGenerator(generators.get(generators.size() - 1).getId()), 1);
        assertSameSolution(solve(load(referenceNetwork, new MostMeshedSlackBusSelector(), true, false), new DenseMatrixFactory(), false), solution);
    }

    /**
     * Reference and slack buses in the same zero impedance tree, or the reference bus in a tree and the slack bus
     * outside of it: the path roots the trees it crosses, everything is paired.
     */
    @Test
    void testReferenceBusDifferentFromSlackBusWithZeroImpedanceTrees() {
        // slack bus given by an injection connected to it: b1x (reference tree), b2 (no tree), b4x (other tree)
        for (String slackInjectionId : List.of("ldb1x", "g2", "ldb4x")) {
            Network network = createTwoTreesNetwork();
            ReferencePriority.set(network.getGenerator("g1"), 1);
            LfNetwork lfNetwork = load(network, new NameSlackBusSelector(busId(network, slackInjectionId)), true, false);
            assertNotSame(slackBus(lfNetwork), lfNetwork.getBuses().stream().filter(LfBus::isReference).findFirst().orElseThrow(), slackInjectionId);
            Solution solution = solve(lfNetwork, new SparseMatrixFactory(), true);
            assertFullyPaired(solution.pairing());
            assertEquals(2, assertZeroImpedancePairs(solution.pairing(), lfNetwork));
            assertTrue(solution.backwardError() <= MAX_BACKWARD_ERROR, "backward error " + solution.backwardError());
            Network referenceNetwork = createTwoTreesNetwork();
            ReferencePriority.set(referenceNetwork.getGenerator("g1"), 1);
            assertSameSolution(solve(load(referenceNetwork, new NameSlackBusSelector(busId(referenceNetwork, slackInjectionId)), true, false),
                    new DenseMatrixFactory(), false), solution);
        }
    }

    private static String busId(Network network, String injectionId) {
        return ((Injection<?>) network.getIdentifiable(injectionId)).getTerminal().getBusView().getBus().getId();
    }

    private static LfBus slackBus(LfNetwork network) {
        return network.getBuses().stream().filter(LfBus::isSlack).findFirst().orElseThrow();
    }

    /**
     * Generator remote control network with two zero impedance trees b1 = b1x and b4 = b4x.
     */
    private static Network createTwoTreesNetwork() {
        Network network = VoltageControlNetworkFactory.createWithGeneratorRemoteControl();
        for (String b : List.of("b1", "b4")) {
            VoltageLevel vl = network.getVoltageLevel("vl" + b.substring(1));
            vl.getBusBreakerView().newBus().setId(b + "x").add();
            vl.newLoad().setId("ld" + b + "x").setBus(b + "x").setConnectableBus(b + "x").setP0(5).setQ0(2).add();
            network.newLine().setId("z" + b).setBus1(b).setConnectableBus1(b).setBus2(b + "x").setConnectableBus2(b + "x")
                    .setR(0).setX(0).setVoltageLevel1(vl.getId()).setVoltageLevel2(vl.getId()).add();
        }
        return network;
    }

    /**
     * Reference bus moved to another bus after the first factorization, as when the reference generator is lost:
     * new structure, pairing recomputed and complete, solution equal to the dense LU one.
     */
    @Test
    void testReferenceBusMove() {
        LfNetwork lfNetwork = load(IeeeCdfNetworkFactory.create118(), new MostMeshedSlackBusSelector(), false, false);
        EquationSystem<DcVariableType, DcEquationType> equationSystem = new DcEquationSystemCreator(lfNetwork, creationParameters()).create(true);
        DcLoadFlowEngine.initStateVector(lfNetwork, equationSystem, new UniformValueVoltageInitializer());
        try (var targetVector = new DcTargetVector(lfNetwork, equationSystem);
             var j = new JacobianMatrix<>(equationSystem, new SparseMatrixFactory(), true, true)) {
            Solution before = solve(lfNetwork, equationSystem, targetVector, j, true);
            assertTrue(before.identity());
            assertFalse(before.hasLayout());

            LfBus slackBus = slackBus(lfNetwork);
            LfBus newReferenceBus = lfNetwork.getBuses().get(lfNetwork.getBuses().size() - 1);
            assertNotSame(slackBus, newReferenceBus);
            slackBus.setReference(false);
            newReferenceBus.setReference(true);

            Solution after = solve(lfNetwork, equationSystem, targetVector, j, true);
            assertFalse(after.identity());
            assertTrue(after.hasLayout());
            assertFullyPaired(after.pairing());
            assertPair(after.pairing(), newReferenceBus.getId(), DcEquationType.BUS_TARGET_PHI, newReferenceBus.getId(), DcVariableType.BUS_PHI);
            assertTrue(after.backwardError() <= MAX_BACKWARD_ERROR, "backward error " + after.backwardError());

            // and back: identity again
            newReferenceBus.setReference(false);
            slackBus.setReference(true);
            Solution back = solve(lfNetwork, equationSystem, targetVector, j, true);
            assertTrue(back.identity());
            assertFalse(back.hasLayout());
        }
    }

    /**
     * Opening a zero impedance branch of a tree changes the spanning tree (dummy target activated): the pairing is
     * recomputed and complete.
     */
    @Test
    void testZeroImpedanceBranchOpening() {
        LfNetwork lfNetwork = load(NodeBreakerNetworkFactory.createWith4Bars(), new MostMeshedSlackBusSelector(), false, true);
        EquationSystem<DcVariableType, DcEquationType> equationSystem = new DcEquationSystemCreator(lfNetwork, creationParameters()).create(true);
        DcLoadFlowEngine.initStateVector(lfNetwork, equationSystem, new UniformValueVoltageInitializer());
        try (var targetVector = new DcTargetVector(lfNetwork, equationSystem);
             var j = new JacobianMatrix<>(equationSystem, new SparseMatrixFactory(), true, true)) {
            Solution before = solve(lfNetwork, equationSystem, targetVector, j, true);
            int edgeCount = assertZeroImpedancePairs(before.pairing(), lfNetwork);
            LfBranch breaker = lfNetwork.getBranches().stream()
                    .filter(b -> before.pairing().pairs().containsKey(name(b.getId(), DcEquationType.ZERO_PHI)))
                    .findFirst().orElseThrow();
            breaker.setDisabled(true);
            Solution after = solve(lfNetwork, equationSystem, targetVector, j, true);
            assertFullyPaired(after.pairing());
            assertPair(after.pairing(), breaker.getId(), DcEquationType.DUMMY_TARGET_P, breaker.getId(), DcVariableType.DUMMY_P);
            assertTrue(assertZeroImpedancePairs(after.pairing(), lfNetwork) < edgeCount);
        }
    }
}
