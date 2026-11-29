/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.lu;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;

/**
 * Small synthetic power-flow matrices for robustness tests (requirement R44.5): AC Newton-Raphson Jacobians in
 * polar coordinates with analytic derivatives, and DC (B') matrices, on random meshed grids.
 * <p>
 * The angle reference row of the slack bus can be replaced by {@code theta_ref - (1 - delta) theta_k = target}: since
 * every power balance depends on angle differences only, the vector "1 on every angle, 0 on every magnitude" is a null
 * vector for {@code delta = 0} (the algebra of an island without angle reference), and {@code delta > 0} gives a
 * smallest singular value of the order of {@code delta}.
 * <p>
 * Layout: rows are equations, columns are variables; bus {@code i} has variables {@code (theta_i, V_i)} in columns
 * {@code 2i, 2i + 1} and equations {@code (P_i, Q_i)} in rows {@code 2i, 2i + 1} (slack: angle reference and voltage
 * target; PV buses: voltage target {@code [0 1]} instead of Q).
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
final class SyntheticGrids {

    /** A grid: branches as (from, to) pairs with series admittance g + jb, bus shunts. */
    record Grid(int buses, List<int[]> branches, double[] g, double[] b, double[] shunt) {
    }

    private SyntheticGrids() {
    }

    /** Ring of buses plus random chords, admittances of transmission lines (b ~ -10 x g). */
    static Grid randomGrid(Random random, int buses, int chords) {
        List<int[]> branches = new ArrayList<>();
        for (int i = 0; i < buses; i++) {
            branches.add(new int[] {i, (i + 1) % buses});
        }
        for (int c = 0; c < chords; c++) {
            int i = random.nextInt(buses);
            int k = random.nextInt(buses);
            if (i != k) {
                branches.add(new int[] {i, k});
            }
        }
        double[] g = new double[branches.size()];
        double[] b = new double[branches.size()];
        for (int e = 0; e < g.length; e++) {
            g[e] = 0.5 + random.nextDouble();
            b[e] = -(5 + 10 * random.nextDouble());
        }
        double[] shunt = new double[buses];
        for (int i = 0; i < buses; i++) {
            shunt[i] = 0.05 * random.nextDouble();
        }
        return new Grid(buses, branches, g, b, shunt);
    }

    /**
     * Same grid with one ring branch series compensated: its series susceptance is multiplied by -0.7, i.e. its series
     * reactance becomes negative (capacitive) with 1/0.7 (about 1.43) times the original magnitude, as an
     * overcompensating capacitor in series with a line.
     */
    static Grid withSeriesCapacitor(Grid grid, Random random) {
        double[] b = grid.b().clone();
        int e = random.nextInt(grid.buses());
        b[e] = -0.7 * b[e];
        return new Grid(grid.buses(), grid.branches(), grid.g(), b, grid.shunt());
    }

    private static double[][][] admittance(Grid grid) {
        int n = grid.buses();
        double[][] gg = new double[n][n];
        double[][] bb = new double[n][n];
        for (int e = 0; e < grid.branches().size(); e++) {
            int i = grid.branches().get(e)[0];
            int k = grid.branches().get(e)[1];
            gg[i][k] -= grid.g()[e];
            gg[k][i] -= grid.g()[e];
            bb[i][k] -= grid.b()[e];
            bb[k][i] -= grid.b()[e];
            gg[i][i] += grid.g()[e];
            gg[k][k] += grid.g()[e];
            bb[i][i] += grid.b()[e];
            bb[k][k] += grid.b()[e];
        }
        for (int i = 0; i < n; i++) {
            bb[i][i] += grid.shunt()[i];
        }
        return new double[][][] {gg, bb};
    }

    /**
     * AC Jacobian at a random state near flat start, slack bus 0 with reference row {@code theta_0 - (1 - delta)
     * theta_k}, where {@code k} is {@code referenceNeighbor}; PV buses get a voltage target row.
     */
    static double[][] acJacobian(Grid grid, Random random, double delta, int referenceNeighbor, boolean[] pv) {
        int n = grid.buses();
        double[][][] y = admittance(grid);
        double[][] gg = y[0];
        double[][] bb = y[1];
        double[] v = new double[n];
        double[] th = new double[n];
        for (int i = 0; i < n; i++) {
            v[i] = 0.95 + 0.1 * random.nextDouble();
            th[i] = 0.2 * (random.nextDouble() - 0.5);
        }
        double[][] j = new double[2 * n][2 * n];
        for (int i = 0; i < n; i++) {
            double p = 0;
            double q = 0;
            for (int k = 0; k < n; k++) {
                double t = th[i] - th[k];
                p += v[i] * v[k] * (gg[i][k] * Math.cos(t) + bb[i][k] * Math.sin(t));
                q += v[i] * v[k] * (gg[i][k] * Math.sin(t) - bb[i][k] * Math.cos(t));
            }
            for (int k = 0; k < n; k++) {
                if (k == i || gg[i][k] == 0 && bb[i][k] == 0) {
                    continue;
                }
                double t = th[i] - th[k];
                double s1 = gg[i][k] * Math.sin(t) - bb[i][k] * Math.cos(t);
                double c1 = gg[i][k] * Math.cos(t) + bb[i][k] * Math.sin(t);
                j[2 * i][2 * k] = v[i] * v[k] * s1;
                j[2 * i][2 * k + 1] = v[i] * c1;
                j[2 * i + 1][2 * k] = -v[i] * v[k] * c1;
                j[2 * i + 1][2 * k + 1] = v[i] * s1;
            }
            j[2 * i][2 * i] = -q - bb[i][i] * v[i] * v[i];
            j[2 * i][2 * i + 1] = p / v[i] + gg[i][i] * v[i];
            j[2 * i + 1][2 * i] = p - gg[i][i] * v[i] * v[i];
            j[2 * i + 1][2 * i + 1] = q / v[i] - bb[i][i] * v[i];
        }
        for (int i = 0; i < n; i++) {
            if (pv[i] || i == 0) {
                // voltage target row: dV_i only
                Arrays.fill(j[2 * i + 1], 0);
                j[2 * i + 1][2 * i + 1] = 1;
            }
        }
        Arrays.fill(j[0], 0);
        j[0][0] = 1;
        j[0][2 * referenceNeighbor] = -(1 - delta);
        return j;
    }

    /** DC matrix (B' with 1 / x = -b), slack bus 0 with reference row {@code theta_0 - (1 - delta) theta_k}. */
    static double[][] dcMatrix(Grid grid, double delta, int referenceNeighbor) {
        int n = grid.buses();
        double[][] m = new double[n][n];
        for (int e = 0; e < grid.branches().size(); e++) {
            int i = grid.branches().get(e)[0];
            int k = grid.branches().get(e)[1];
            double w = -grid.b()[e];
            m[i][i] += w;
            m[k][k] += w;
            m[i][k] -= w;
            m[k][i] -= w;
        }
        Arrays.fill(m[0], 0);
        m[0][0] = 1;
        m[0][referenceNeighbor] = -(1 - delta);
        return m;
    }

    /** Block structure of an AC Jacobian: column 2i + t paired with row 2i + t, bus i is an item. */
    static BlockStructure acBlocks(int buses) {
        int[] pairing = new int[2 * buses];
        int[] ids = new int[2 * buses];
        for (int c = 0; c < 2 * buses; c++) {
            pairing[c] = c;
            ids[c] = c / 2;
        }
        return BlockStructure.of(pairing, ids);
    }

    /** Sparse matrix of a dense one, keeping the structural zeros of the dense layout as absent entries. */
    static CscMatrix sparse(double[][] dense) {
        return LuFactorizationTest.matrix(dense);
    }
}
