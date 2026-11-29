/**
 * Copyright (c) 2024, RTE (http://www.rte-france.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.adm;

import com.powsybl.iidm.network.Network;
import com.powsybl.iidm.network.PhaseTapChanger;
import com.powsybl.iidm.network.test.EurostagTutorialExample1Factory;
import com.powsybl.math.matrix.DenseMatrix;
import com.powsybl.math.matrix.DenseMatrixFactory;
import com.powsybl.math.matrix.MatrixFactory;
import com.powsybl.math.matrix.SparseMatrixFactory;
import com.powsybl.openloadflow.equations.VariableSet;
import com.powsybl.openloadflow.network.FirstSlackBusSelector;
import com.powsybl.openloadflow.network.LfBus;
import com.powsybl.openloadflow.network.LfNetwork;
import com.powsybl.openloadflow.network.impl.LfNetworkLoaderImpl;
import com.powsybl.openloadflow.test.networks.ShuntNetworkFactory;
import com.powsybl.openloadflow.test.networks.VoltageControlNetworkFactory;
import com.powsybl.openloadflow.util.lu.BlockLuMatrixFactory;
import org.apache.commons.math3.complex.Complex;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * @author Geoffroy Jamgotchian {@literal <geoffroy.jamgotchian at rte-france.com>}
 */
class AdmittanceMatrixTest {

    @Test
    void test() {
        Network network = EurostagTutorialExample1Factory.create();
        LfNetwork lfNetwork = LfNetwork.load(network, new LfNetworkLoaderImpl(), new FirstSlackBusSelector()).get(0);
        var ySystem = AdmittanceEquationSystem.create(lfNetwork, new VariableSet<>());
        try (var y = AdmittanceMatrix.create(ySystem, new DenseMatrixFactory())) {
            var yRef = new DenseMatrix(8, 8, new double[] {
                3.4570637119113563, -144.0028305895698, -3.2842105263157895, 136.80268906009132, 0.0, 0.0, 0.0, 0.0,
                144.0028305895698, 3.4570637119113563, -136.80268906009132, -3.2842105263157895, 0.0, 0.0, 0.0, 0.0,
                -3.2842105263157895, 136.80268906009132, 11.010710382513661, -216.20298481473702, -7.890710382513662, 86.79781420765028, 0.0, 0.0,
                -136.80268906009132, -3.2842105263157895, 216.20298481473702, 11.010710382513661, -86.79781420765028, -7.890710382513662, 0.0, 0.0,
                0.0, 0.0, -7.890710382513662, 86.79781420765028, 8.540588654886903, -141.94049103976127, -0.649012633744856, 55.6258682851227,
                0.0, 0.0, -86.79781420765028, -7.890710382513662, 141.94049103976127, 8.540588654886903, -55.6258682851227, -0.649012633744856,
                0.0, 0.0, 0.0, 0.0, -0.649012633744856, 55.6258682851227, 0.6481481481481483, -55.55177456269486,
                0.0, 0.0, 0.0, 0.0, -55.6258682851227, -0.649012633744856, 55.55177456269486, 0.6481481481481483
            }).transpose();
            assertEquals(yRef, y.getMatrix());

            LfBus ngen = lfNetwork.getBusById("VLGEN_0");
            LfBus nhv1 = lfNetwork.getBusById("VLHV1_0");
            LfBus nhv2 = lfNetwork.getBusById("VLHV2_0");
            LfBus nload = lfNetwork.getBusById("VLLOAD_0");

            assertEquals(136.842, 1.0 / y.getZ(ngen, nhv1).abs(), 1e-3);
            assertEquals(87.155, 1.0 / y.getZ(nhv1, nhv2).abs(), 1e-3);
            assertEquals(55.629, 1.0 / y.getZ(nhv2, nload).abs(), 1e-3);
            assertEquals(28.582, 1.0 / y.getZ(ngen, nload).abs(), 1e-3);
        }
    }

    @Test
    void testNoNaturalPairing() {
        // the admittance matrix is only read through getMatrix(), it is never decomposed through the Jacobian matrix:
        // no equation/variable pairing (nor solver layout) is computed to build it, whatever the matrix factory
        Network network = EurostagTutorialExample1Factory.create();
        LfNetwork lfNetwork = LfNetwork.load(network, new LfNetworkLoaderImpl(), new FirstSlackBusSelector()).get(0);
        for (MatrixFactory matrixFactory : FACTORIES) {
            var ySystem = AdmittanceEquationSystem.create(lfNetwork, new VariableSet<>());
            AtomicInteger pairingComputations = new AtomicInteger();
            ySystem.getEquationSystem().setVariablePairing(context -> pairingComputations.incrementAndGet());
            try (var y = AdmittanceMatrix.create(ySystem, matrixFactory)) {
                assertEquals(8, y.getMatrix().getRowCount());
            }
            assertEquals(0, pairingComputations.get());
        }
    }

    @Test
    void testWithShunt() {
        Network network = ShuntNetworkFactory.create();
        network.getShuntCompensator("SHUNT").setSectionCount(1);
        LfNetwork lfNetwork = LfNetwork.load(network, new LfNetworkLoaderImpl(), new FirstSlackBusSelector()).get(0);
        var ySystem = AdmittanceEquationSystem.create(lfNetwork, new VariableSet<>());
        try (var y = AdmittanceMatrix.create(ySystem, new DenseMatrixFactory())) {
            var yRef = new DenseMatrix(6, 6, new double[]{
                160.00000000000003, 480.0000000000001, -160.00000000000003, -480.0000000000001, 0.0, 0.0,
                -480.0000000000001, 160.00000000000003, 480.0000000000001, -160.00000000000003, 0.0, 0.0,
                -160.00000000000003, -480.0000000000001, 320.00000000000006, 960.0000000000002, -160.00000000000003, -480.0000000000001,
                480.0000000000001, -160.00000000000003, -960.0000000000002, 320.00000000000006, 480.0000000000001, -160.00000000000003,
                0.0, 0.0, -160.00000000000003, -480.0000000000001, 160.00000000000003, 478.4000000000001,
                0.0, 0.0, 480.0000000000001, -160.00000000000003, -478.4000000000001, 160.00000000000003,
            });
            assertEquals(yRef, y.getMatrix());
        }
    }

    private static final MatrixFactory[] FACTORIES = {new DenseMatrixFactory(), new SparseMatrixFactory(), new BlockLuMatrixFactory()};

    private static Complex y(DenseMatrix m, VariableSet<AdmittanceVariableType> variables, AdmittanceEquationSystem ySystem, LfBus equationBus, LfBus variableBus) {
        // rows of the matrix: variables, columns: equations; d(Ix + j Iy)/dVx
        int vx = variables.getVariable(variableBus.getNum(), AdmittanceVariableType.BUS_ADM_VX).getRow();
        int ix = ySystem.getEquationSystem().getEquation(equationBus.getNum(), AdmittanceEquationType.BUS_ADM_IX).orElseThrow().getColumn();
        int iy = ySystem.getEquationSystem().getEquation(equationBus.getNum(), AdmittanceEquationType.BUS_ADM_IY).orElseThrow().getColumn();
        return new Complex(m.get(vx, ix), m.get(vx, iy));
    }

    /**
     * Series impedance of the pi-equivalent of the network reduced onto two buses (Kron reduction of the complex
     * admittance matrix, by complex Gaussian elimination of the other buses with partial pivoting): {@code -1 / Yred12}.
     * Independent of the impedance formulas of {@link AdmittanceMatrix}; valid when the matrix of the other buses is
     * regular, floating components included.
     */
    private static Complex kronSeriesImpedance(AdmittanceMatrix y, VariableSet<AdmittanceVariableType> variables, AdmittanceEquationSystem ySystem,
                                               List<LfBus> buses, LfBus bus1, LfBus bus2) {
        DenseMatrix m = y.getMatrix().toDense();
        List<LfBus> order = new ArrayList<>(buses);
        order.remove(bus1);
        order.remove(bus2);
        order.add(bus1);
        order.add(bus2);
        int n = order.size();
        Complex[][] a = new Complex[n][n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                a[i][j] = y(m, variables, ySystem, order.get(i), order.get(j));
            }
        }
        // eliminate the other buses (the first n - 2): the trailing 2x2 block becomes the reduced admittance matrix
        for (int k = 0; k < n - 2; k++) {
            int pivot = k;
            for (int i = k + 1; i < n - 2; i++) {
                if (a[i][k].abs() > a[pivot][k].abs()) {
                    pivot = i;
                }
            }
            Complex[] row = a[k];
            a[k] = a[pivot];
            a[pivot] = row;
            for (int i = k + 1; i < n; i++) {
                Complex factor = a[i][k].divide(a[k][k]);
                for (int j = k; j < n; j++) {
                    a[i][j] = a[i][j].subtract(factor.multiply(a[k][j]));
                }
            }
        }
        return a[n - 2][n - 1].reciprocal().negate();
    }

    private static List<LfBus> busesWithEquations(LfNetwork lfNetwork, AdmittanceEquationSystem ySystem) {
        return lfNetwork.getBuses().stream()
                .filter(bus -> ySystem.getEquationSystem().getEquation(bus.getNum(), AdmittanceEquationType.BUS_ADM_IX).isPresent())
                .toList();
    }

    private static LfBus groundBus(LfNetwork lfNetwork) {
        return AdmittanceEquationSystem.create(lfNetwork, new VariableSet<>()).groundFloatingComponents().values().iterator().next().ground();
    }

    /** Impedances of the given pairs against the Kron reduction, with each solver. */
    private static void assertKronImpedances(LfNetwork lfNetwork, List<LfBus[]> pairs, double relativeTolerance) {
        assertKronImpedances(lfNetwork, null, pairs, relativeTolerance);
    }

    /** Impedances of the given pairs of a component (all the buses if null) against its Kron reduction, with each solver. */
    private static void assertKronImpedances(LfNetwork lfNetwork, List<LfBus> component, List<LfBus[]> pairs, double relativeTolerance) {
        for (MatrixFactory matrixFactory : FACTORIES) {
            VariableSet<AdmittanceVariableType> variables = new VariableSet<>();
            var ySystem = AdmittanceEquationSystem.create(lfNetwork, variables);
            try (var y = AdmittanceMatrix.create(ySystem, matrixFactory)) {
                for (LfBus[] pair : pairs) {
                    Complex z = y.getZ(pair[0], pair[1]);
                    Complex kron = kronSeriesImpedance(y, variables, ySystem, component != null ? component : busesWithEquations(lfNetwork, ySystem), pair[0], pair[1]);
                    assertEquals(0, z.subtract(kron).abs(), relativeTolerance * kron.abs(),
                            matrixFactory.getClass().getSimpleName() + " " + pair[0].getId() + "-" + pair[1].getId() + ": " + z + " vs " + kron);
                }
            }
        }
    }

    /**
     * A radial network without line charging, shunt or magnetizing admittance (off-nominal transformer ratios): its
     * admittance matrix is exactly singular. The impedance between two of its 400 kV buses is that of the two 400 kV
     * lines of the path between them, (0.01 + 0.01 j) ohm each, 1.25e-5 (1 + j) per unit (base 1600 ohm), whatever the
     * solver, which may report the matrix singular or return rounding-dominated values without grounding. Pairs across
     * transformers (off-nominal ratios: null vector entries different from 1), and with the ground bus on either side,
     * against the Kron reduction.
     */
    @Test
    void testFloatingComponent() {
        Network network = VoltageControlNetworkFactory.createWithGeneratorRemoteControlAndSmallSeparatingImpedance();
        LfNetwork lfNetwork = LfNetwork.load(network, new LfNetworkLoaderImpl(), new FirstSlackBusSelector()).get(0);
        LfBus b1h = lfNetwork.getBusById("vl4_0");
        LfBus b2h = lfNetwork.getBusById("vl4_1");
        LfBus b3h = lfNetwork.getBusById("vl4_2");
        LfBus b2 = lfNetwork.getBusById("vl2_0");
        LfBus b3 = lfNetwork.getBusById("vl3_0");
        LfBus ground = groundBus(lfNetwork);
        assertNotEquals(b2, ground);
        assertNotEquals(b3, ground);
        Complex expected = new Complex(1.25e-5, 1.25e-5);
        for (MatrixFactory matrixFactory : FACTORIES) {
            try (var y = AdmittanceMatrix.create(AdmittanceEquationSystem.create(lfNetwork, new VariableSet<>()), matrixFactory)) {
                for (LfBus[] pair : new LfBus[][] {{b1h, b3h}, {b2h, b3h}, {b1h, b2h}, {b3h, b1h}}) {
                    Complex z = y.getZ(pair[0], pair[1]);
                    assertEquals(0, z.subtract(expected).abs(), 1e-12 * expected.abs(),
                            matrixFactory.getClass().getSimpleName() + " " + pair[0].getId() + "-" + pair[1].getId() + " " + z);
                }
            }
        }
        assertKronImpedances(lfNetwork, List.of(new LfBus[] {b1h, b3h}, new LfBus[] {b2, b3}, new LfBus[] {b3, b2}, new LfBus[] {b2, b3h},
                new LfBus[] {ground, b2h}, new LfBus[] {b2h, ground}, new LfBus[] {ground, b3}, new LfBus[] {b3, ground}), 1e-12);
    }

    /**
     * The floating network with a phase shift on one transformer: the admittance matrix is exactly singular and not
     * symmetric (distinct right and left null vectors). Grounded, and the impedances of every ordered pair of buses match
     * the Kron reduction.
     */
    @Test
    void testPhaseShiftImpedancesMatchKron() {
        for (double alpha : new double[] {5, 20, -20}) {
            Network network = VoltageControlNetworkFactory.createWithGeneratorRemoteControlAndSmallSeparatingImpedance();
            network.getTwoWindingsTransformer("tr2").newPhaseTapChanger()
                    .setTapPosition(0)
                    .setRegulationMode(PhaseTapChanger.RegulationMode.CURRENT_LIMITER)
                    .setRegulating(false)
                    .setRegulationValue(200)
                    .beginStep()
                    .setAlpha(alpha)
                    .endStep()
                    .add();
            LfNetwork lfNetwork = LfNetwork.load(network, new LfNetworkLoaderImpl(), new FirstSlackBusSelector()).get(0);
            var ySystem = AdmittanceEquationSystem.create(lfNetwork, new VariableSet<>());
            List<LfBus> buses = busesWithEquations(lfNetwork, ySystem);
            Map<LfBus, AdmittanceEquationSystem.FloatingBus> floatingBuses = ySystem.groundFloatingComponents();
            assertEquals(buses.size(), floatingBuses.size(), "alpha " + alpha);
            assertTrue(floatingBuses.values().stream().anyMatch(f -> f.rightNullVector().subtract(f.leftNullVector()).abs() > 1e-6), "alpha " + alpha);
            List<LfBus[]> pairs = new ArrayList<>();
            for (LfBus bus1 : buses) {
                for (LfBus bus2 : buses) {
                    if (bus1 != bus2) {
                        pairs.add(new LfBus[] {bus1, bus2});
                    }
                }
            }
            assertKronImpedances(lfNetwork, pairs, 1e-9);
        }
    }

    /**
     * Impedance formulas of a floating component with a non-symmetric admittance matrix (as with a phase shift): a
     * singular 3-bus matrix {@code Y = B - (B v) (u^T B) / (u^T B v)} with distinct right and left null vectors v and u,
     * grounded at bus 0, against the Kron reduction of {@code Y} onto each pair (elimination of the third bus), in both
     * orders and with the ground bus on either side.
     */
    @Test
    void testFloatingImpedanceWithDistinctNullVectors() {
        Complex[][] b = {
            {new Complex(3, -40), new Complex(-1, 15), new Complex(-0.5, 9)},
            {new Complex(-1.2, 14), new Complex(4, -50), new Complex(-2, 20)},
            {new Complex(-0.3, 8), new Complex(-1.8, 22), new Complex(2.5, -35)}
        };
        Complex[] v = {Complex.ONE, new Complex(0.98, 0.17), new Complex(1.03, -0.05)};
        Complex[] u = {Complex.ONE, new Complex(0.98, -0.17), new Complex(0.96, 0.08)};
        Complex[] bv = new Complex[3];
        Complex[] ub = new Complex[3];
        Complex ubv = Complex.ZERO;
        for (int i = 0; i < 3; i++) {
            bv[i] = Complex.ZERO;
            ub[i] = Complex.ZERO;
            for (int j = 0; j < 3; j++) {
                bv[i] = bv[i].add(b[i][j].multiply(v[j]));
                ub[i] = ub[i].add(u[j].multiply(b[j][i]));
            }
        }
        for (int i = 0; i < 3; i++) {
            ubv = ubv.add(ub[i].multiply(v[i]));
        }
        Complex[][] y = new Complex[3][3];
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                y[i][j] = b[i][j].subtract(bv[i].multiply(ub[j]).divide(ubv));
            }
        }
        // inverse of the matrix grounded at bus 0, i.e. of its block on buses 1 and 2
        Complex det = y[1][1].multiply(y[2][2]).subtract(y[1][2].multiply(y[2][1]));
        Complex[][] zg = new Complex[3][3];
        for (Complex[] row : zg) {
            Arrays.fill(row, Complex.ZERO);
        }
        zg[1][1] = y[2][2].divide(det);
        zg[1][2] = y[1][2].negate().divide(det);
        zg[2][1] = y[2][1].negate().divide(det);
        zg[2][2] = y[1][1].divide(det);

        // buses of any network as bus identities
        List<LfBus> buses = LfNetwork.load(EurostagTutorialExample1Factory.create(), new LfNetworkLoaderImpl(), new FirstSlackBusSelector()).get(0).getBuses();
        AdmittanceEquationSystem.FloatingBus[] floating = new AdmittanceEquationSystem.FloatingBus[3];
        for (int i = 0; i < 3; i++) {
            floating[i] = new AdmittanceEquationSystem.FloatingBus(buses.get(0), v[i], u[i]);
        }
        for (int[] pair : new int[][] {{1, 2}, {2, 1}, {1, 0}, {0, 1}, {2, 0}, {0, 2}}) {
            int i = pair[0];
            int j = pair[1];
            int k = 3 - i - j;
            // Kron reduction onto {i, j}: Yred_ij = Y_ij - Y_ik Y_kj / Y_kk, series impedance -1 / Yred_ij
            Complex kron = y[i][j].subtract(y[i][k].multiply(y[k][j]).divide(y[k][k])).reciprocal().negate();
            Complex z = AdmittanceMatrix.getFloatingZ(buses.get(i), buses.get(j), floating[i], floating[j], zg[i][i], zg[i][j], zg[j][i], zg[j][j]);
            assertEquals(0, z.subtract(kron).abs(), 1e-12 * kron.abs(), i + "-" + j + ": " + z + " vs " + kron);
        }
    }

    @Test
    void testFloatingComponentDetection() {
        // floating: one ground bus for the whole component
        Network floating = VoltageControlNetworkFactory.createWithGeneratorRemoteControlAndSmallSeparatingImpedance();
        LfNetwork lfFloating = LfNetwork.load(floating, new LfNetworkLoaderImpl(), new FirstSlackBusSelector()).get(0);
        var ySystem = AdmittanceEquationSystem.create(lfFloating, new VariableSet<>());
        Map<LfBus, AdmittanceEquationSystem.FloatingBus> groundOfBus = ySystem.groundFloatingComponents();
        assertEquals(busesWithEquations(lfFloating, ySystem).size(), groundOfBus.size());
        assertEquals(1, groundOfBus.values().stream().map(AdmittanceEquationSystem.FloatingBus::ground).distinct().count());
        // the equations of the ground bus have been changed: a second grounding is refused
        assertThrows(IllegalStateException.class, ySystem::groundFloatingComponents);

        // line charging: grounded
        LfNetwork eurostag = LfNetwork.load(EurostagTutorialExample1Factory.create(), new LfNetworkLoaderImpl(), new FirstSlackBusSelector()).get(0);
        assertTrue(AdmittanceEquationSystem.create(eurostag, new VariableSet<>()).groundFloatingComponents().isEmpty());

        // a bus shunt: grounded
        Network shunt = ShuntNetworkFactory.create();
        shunt.getShuntCompensator("SHUNT").setSectionCount(1);
        shunt.getLineStream().forEach(l -> l.setB1(0).setB2(0));
        LfNetwork lfShunt = LfNetwork.load(shunt, new LfNetworkLoaderImpl(), new FirstSlackBusSelector()).get(0);
        assertTrue(AdmittanceEquationSystem.create(lfShunt, new VariableSet<>()).groundFloatingComponents().isEmpty());
        shunt.getShuntCompensator("SHUNT").setSectionCount(0);
        lfShunt = LfNetwork.load(shunt, new LfNetworkLoaderImpl(), new FirstSlackBusSelector()).get(0);
        assertFalse(AdmittanceEquationSystem.create(lfShunt, new VariableSet<>()).groundFloatingComponents().isEmpty());
    }

    /**
     * Several components in one network (line l3 disabled): a floating one (generators 1 and 2 and the 400 kV buses
     * b1h, b2h, b5) grounded, and the component of generator 3 grounded by a bus shunt, not grounded; then, with l2
     * disabled too, two floating components with distinct ground buses. Impedances of each component against the Kron
     * reduction of that component.
     */
    @Test
    void testSeveralComponents() {
        Network network = VoltageControlNetworkFactory.createWithGeneratorRemoteControlAndSmallSeparatingImpedance();
        network.getVoltageLevel("vl3").newShuntCompensator()
                .setId("sh3")
                .setBus("b3")
                .setConnectableBus("b3")
                .setSectionCount(1)
                .newLinearModel()
                    .setBPerSection(1e-3)
                    .setMaximumSectionCount(1)
                    .add()
                .add();
        LfNetwork lfNetwork = LfNetwork.load(network, new LfNetworkLoaderImpl(), new FirstSlackBusSelector()).get(0);
        lfNetwork.getBranchById("l3").setDisabled(true);
        List<LfBus> floating = List.of(lfNetwork.getBusById("vl1_0"), lfNetwork.getBusById("vl2_0"), lfNetwork.getBusById("vl4_0"),
                lfNetwork.getBusById("vl4_1"), lfNetwork.getBusById("vl5_0"));
        List<LfBus> grounded = List.of(lfNetwork.getBusById("vl3_0"), lfNetwork.getBusById("vl4_2"));
        Map<LfBus, AdmittanceEquationSystem.FloatingBus> floatingBuses = AdmittanceEquationSystem.create(lfNetwork, new VariableSet<>()).groundFloatingComponents();
        assertEquals(floating.size(), floatingBuses.size());
        assertTrue(floatingBuses.keySet().containsAll(floating));
        assertKronImpedances(lfNetwork, floating, List.of(new LfBus[] {floating.get(2), floating.get(3)}, new LfBus[] {floating.get(1), floating.get(2)}), 1e-12);
        assertKronImpedances(lfNetwork, grounded, List.<LfBus[]>of(new LfBus[] {grounded.get(0), grounded.get(1)}), 1e-9);

        // l2 disabled too: the component of generator 2 is floating on its own
        lfNetwork.getBranchById("l2").setDisabled(true);
        floatingBuses = AdmittanceEquationSystem.create(lfNetwork, new VariableSet<>()).groundFloatingComponents();
        assertEquals(floating.size(), floatingBuses.size());
        LfBus ground1 = floatingBuses.get(lfNetwork.getBusById("vl4_0")).ground();
        LfBus ground2 = floatingBuses.get(lfNetwork.getBusById("vl4_1")).ground();
        assertNotEquals(ground1, ground2);
        assertEquals(ground2, floatingBuses.get(lfNetwork.getBusById("vl2_0")).ground());
        assertKronImpedances(lfNetwork, List.of(lfNetwork.getBusById("vl2_0"), lfNetwork.getBusById("vl4_1")),
                List.<LfBus[]>of(new LfBus[] {lfNetwork.getBusById("vl2_0"), lfNetwork.getBusById("vl4_1")}), 1e-12);
    }

    /**
     * A meshed floating component: a second 400 kV line between b1h and b2h closes a loop of lines (consistent around
     * it): grounded, impedances as the Kron reduction.
     */
    @Test
    void testMeshedFloatingComponent() {
        Network network = VoltageControlNetworkFactory.createWithGeneratorRemoteControlAndSmallSeparatingImpedance();
        network.newLine()
                .setId("l12")
                .setBus1("b1h")
                .setConnectableBus1("b1h")
                .setBus2("b2h")
                .setConnectableBus2("b2h")
                .setR(0.02)
                .setX(0.03)
                .add();
        LfNetwork lfNetwork = LfNetwork.load(network, new LfNetworkLoaderImpl(), new FirstSlackBusSelector()).get(0);
        assertEquals(busesWithEquations(lfNetwork, AdmittanceEquationSystem.create(lfNetwork, new VariableSet<>())).size(),
                AdmittanceEquationSystem.create(lfNetwork, new VariableSet<>()).groundFloatingComponents().size());
        LfBus b1h = lfNetwork.getBusById("vl4_0");
        LfBus b2h = lfNetwork.getBusById("vl4_1");
        LfBus b3h = lfNetwork.getBusById("vl4_2");
        LfBus b2 = lfNetwork.getBusById("vl2_0");
        assertKronImpedances(lfNetwork, List.of(new LfBus[] {b1h, b2h}, new LfBus[] {b1h, b3h}, new LfBus[] {b2, b1h}), 1e-12);
    }

    /**
     * Line charging on line l1 (about 1e-10 of its series admittance): neglected, the component is grounded and the
     * impedances are those of the Kron reduction within about that relative amount; about 1e-6: not grounded.
     */
    @Test
    void testGroundingThreshold() {
        // series admittance of l1: 1 / (0.01 + 0.01 j) ohm, about 70.7 S
        for (double relativeCharging : new double[] {1e-10, 1e-6}) {
            Network network = VoltageControlNetworkFactory.createWithGeneratorRemoteControlAndSmallSeparatingImpedance();
            double b = relativeCharging * 70.7;
            network.getLine("l1").setB1(b).setB2(b);
            LfNetwork lfNetwork = LfNetwork.load(network, new LfNetworkLoaderImpl(), new FirstSlackBusSelector()).get(0);
            boolean grounded = !AdmittanceEquationSystem.create(lfNetwork, new VariableSet<>()).groundFloatingComponents().isEmpty();
            assertEquals(relativeCharging < 1e-8, grounded, "relative charging " + relativeCharging);
            if (grounded) {
                assertKronImpedances(lfNetwork, List.<LfBus[]>of(new LfBus[] {lfNetwork.getBusById("vl4_0"), lfNetwork.getBusById("vl4_2")}), 1e-9);
            }
        }
    }

    /**
     * The floating network with a second transformer between the 20 kV bus of g1 and the 400 kV bus of g2, with another
     * ratio than the transformers of the loop it closes: no voltage makes every current zero, the admittance matrix is
     * regular (not grounded), and the impedances are those of its inverse.
     */
    @Test
    void testInconsistentRatiosAroundALoop() {
        Network network = VoltageControlNetworkFactory.createWithGeneratorRemoteControlAndSmallSeparatingImpedance();
        network.getSubstation("s").newTwoWindingsTransformer()
                .setId("tr4")
                .setBus1("b1")
                .setConnectableBus1("b1")
                .setBus2("b2h")
                .setConnectableBus2("b2h")
                .setRatedU1(20.2)
                .setRatedU2(398)
                .setR(1)
                .setX(36)
                .add();
        LfNetwork lfNetwork = LfNetwork.load(network, new LfNetworkLoaderImpl(), new FirstSlackBusSelector()).get(0);
        LfBus b1h = lfNetwork.getBusById("vl4_0");
        LfBus b3h = lfNetwork.getBusById("vl4_2");
        assertTrue(AdmittanceEquationSystem.create(lfNetwork, new VariableSet<>()).groundFloatingComponents().isEmpty());
        // the matrix is regular but ill-conditioned (the inconsistency is about 1% of the ratios)
        assertKronImpedances(lfNetwork, List.<LfBus[]>of(new LfBus[] {b1h, b3h}), 1e-8);
    }
}
