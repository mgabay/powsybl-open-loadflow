/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.lu;

/**
 * 2x2 block kernel ({@code s = 2}): left-looking sparse block LU with static block pivots and partial pivoting inside
 * each diagonal block (decisions D16-D20 of the design). Blocks are stored column-major: entries {@code (0, 0)},
 * {@code (1, 0)}, {@code (0, 1)}, {@code (1, 1)} at offsets 0 to 3.
 * <p>
 * The elimination is the one of {@link Block1Kernel} with 2x2 blocks: {@code U(k, j) = X_k},
 * {@code X_i -= L(i, k) U(k, j)}, then the diagonal block {@code D_j = X_j} is factorized and
 * {@code L(i, j) = X_i D_j^-1}. {@code L} and {@code D U} do not depend on how {@code D_j} is factorized (block LU
 * factors are unique for a given block order); pivoting inside {@code D_j} only makes the application of
 * {@code D_j^-1} backward stable and handles a zero diagonal entry of the block (e.g. a PV bus block
 * {@code [dP/dtheta dP/dV; 0 1]} in some orientations).
 * <p>
 * Factorization of {@code D_j}: the pivot row {@code p} of the first column is the row of larger scaled magnitude
 * {@code |r_i d_i0|} (the column factor is common), so that {@code P D_j = [1 0; m 1] [a b; 0 u]} with
 * {@code |m| <= r_p / r_q}. Stored per block: {@code m}, {@code b}, {@code 1/a}, {@code 1/u} and {@code p}, so that
 * solves do not divide. The swap is applied by indexing with {@code p} rather than by a branch, since swaps are
 * unpredictable (up to a third of the blocks on stressed cases).
 * <p>
 * Indicators and perturbation work as in {@link Block1Kernel}, with one scale factor per scalar row and column of each
 * block.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
final class Block2Kernel implements NumericKernel {

    @Override
    public int factorize(Factors f, EntryMap map, double[] values, double perturbationThreshold, boolean perturbation, int[] blocks, int count) {
        final Symbolic sym = f.symbolic;
        final int nb = sym.blockCount;
        final int[] lColStart = sym.lColStart;
        final int[] lBlockRow = sym.lBlockRow;
        final int[] uColStart = sym.uColStart;
        final int[] uColBlock = sym.uColBlock;
        final int[] uColPos = sym.uColPos;
        final int[] colEntryStart = map.colEntryStart;
        final int[] entry = map.entry;
        final int[] dest = map.dest;
        final int[] padStart = map.padStart;
        final int[] padDest = map.padDest;
        final double[] x = f.work;
        final double[] lx = f.lx;
        final double[] ux = f.ux;
        final double[] d = f.d;
        final int[] dPiv = f.dPiv;
        final double[] rs = f.rowScale;
        final double[] cs = f.colScale;
        final double[] colMaxU = f.colMaxU;
        double minPivot = Double.POSITIVE_INFINITY;
        long maxLBits = 0; // largest scaled |L| entry, as raw bits (see maxBits)
        int swaps = 0;
        double acc = 0;
        f.perturbed = 0;
        f.perturbations.clear();
        final int end = blocks == null ? nb : count;
        for (int t0 = 0; t0 < end; t0++) {
            final int j = blocks == null ? t0 : blocks[t0];
            for (int q = colEntryStart[j]; q < colEntryStart[j + 1]; q++) {
                x[dest[q]] += values[entry[q]];
            }
            for (int q = padStart[j]; q < padStart[j + 1]; q++) {
                x[padDest[q]] += 1;
            }
            final double c0 = cs[2 * j];
            final double c1 = cs[2 * j + 1];
            long uMax0 = 0;
            long uMax1 = 0;
            for (int q = uColStart[j]; q < uColStart[j + 1]; q++) {
                final int k = uColBlock[q];
                final int xk = 4 * k;
                final double u0 = x[xk];
                final double u1 = x[xk + 1];
                final double u2 = x[xk + 2];
                final double u3 = x[xk + 3];
                x[xk] = 0;
                x[xk + 1] = 0;
                x[xk + 2] = 0;
                x[xk + 3] = 0;
                final int uo = 4 * uColPos[q];
                ux[uo] = u0;
                ux[uo + 1] = u1;
                ux[uo + 2] = u2;
                ux[uo + 3] = u3;
                acc += 0 * (u0 + u1 + u2 + u3);
                final double rk0 = rs[2 * k];
                final double rk1 = rs[2 * k + 1];
                uMax0 = Math.max(uMax0, Math.max(bits(Math.abs(u0) * rk0 * c0), bits(Math.abs(u1) * rk1 * c0)));
                uMax1 = Math.max(uMax1, Math.max(bits(Math.abs(u2) * rk0 * c1), bits(Math.abs(u3) * rk1 * c1)));
                for (int p = lColStart[k]; p < lColStart[k + 1]; p++) {
                    final int xi = 4 * lBlockRow[p];
                    final int l = 4 * p;
                    final double l0 = lx[l];
                    final double l1 = lx[l + 1];
                    final double l2 = lx[l + 2];
                    final double l3 = lx[l + 3];
                    x[xi] -= l0 * u0 + l2 * u1;
                    x[xi + 1] -= l1 * u0 + l3 * u1;
                    x[xi + 2] -= l0 * u2 + l2 * u3;
                    x[xi + 3] -= l1 * u2 + l3 * u3;
                }
            }
            // diagonal block: pivot row p of the first column, other row q
            final int xj = 4 * j;
            final double r0 = rs[2 * j];
            final double r1 = rs[2 * j + 1];
            final int p = Math.abs(x[xj + 1]) * r1 > Math.abs(x[xj]) * r0 ? 1 : 0;
            final int q = 1 - p;
            final double rp = p == 0 ? r0 : r1;
            final double rq = p == 0 ? r1 : r0;
            double a = x[xj + p];
            final double b = x[xj + 2 + p];
            final double c = x[xj + q];
            final double dd = x[xj + 2 + q];
            x[xj] = 0;
            x[xj + 1] = 0;
            x[xj + 2] = 0;
            x[xj + 3] = 0;
            if (!Double.isFinite(a)) {
                f.failedBlock = j;
                return Factors.NON_FINITE;
            }
            final double scaleA = rp * c0;
            final double scaledA = Math.abs(a) * scaleA;
            if (scaledA < perturbationThreshold) {
                if (!perturbation) {
                    f.failedBlock = j;
                    return Factors.TINY_PIVOT;
                }
                final double perturbedA = (a < 0 ? -perturbationThreshold : perturbationThreshold) / scaleA;
                f.recordPerturbation(2 * j + p, 2 * j, perturbedA - a);
                f.perturbed++;
                a = perturbedA;
            }
            final double m = c / a;
            double u = dd - m * b;
            if (!Double.isFinite(u)) {
                f.failedBlock = j;
                return Factors.NON_FINITE;
            }
            final double scaleU = rq * c1;
            final double scaledU = Math.abs(u) * scaleU;
            if (scaledU < perturbationThreshold) {
                if (!perturbation) {
                    f.failedBlock = j;
                    return Factors.TINY_PIVOT;
                }
                // with m and b fixed, changing u changes the (q, 1) entry of D_j by the same amount
                final double perturbedU = (u < 0 ? -perturbationThreshold : perturbationThreshold) / scaleU;
                f.recordPerturbation(2 * j + q, 2 * j + 1, perturbedU - u);
                f.perturbed++;
                u = perturbedU;
            }
            final double columnPivot = Math.min(scaledA, scaledU);
            f.colMinPivot[j] = columnPivot;
            minPivot = Math.min(minPivot, columnPivot);
            swaps += p;
            colMaxU[2 * j] = Math.max(Double.longBitsToDouble(uMax0), Math.abs(a) * scaleA);
            colMaxU[2 * j + 1] = Math.max(Double.longBitsToDouble(uMax1), Math.max(Math.abs(b) * rp, Math.abs(u) * rq) * c1);
            final double invA = 1 / a;
            final double invU = 1 / u;
            d[xj] = m;
            d[xj + 1] = b;
            d[xj + 2] = invA;
            d[xj + 3] = invU;
            dPiv[j] = p;
            acc += 0 * (m + b + invA + invU); // reciprocals of subnormal pivots overflow
            // L(i, j) = X_i D_j^-1 = ((X_i U_D^-1) L_D^-1) P: columns of the result are swapped back by indexing with p
            final double invR0 = 1 / r0;
            final double invR1 = 1 / r1;
            final int op = 2 * p;
            final int oq = 2 * q;
            long colLBits = 0;
            for (int t = lColStart[j]; t < lColStart[j + 1]; t++) {
                final int i = lBlockRow[t];
                final int xi = 4 * i;
                final double y0 = x[xi] * invA;
                final double y1 = x[xi + 1] * invA;
                final double y2 = (x[xi + 2] - y0 * b) * invU;
                final double y3 = (x[xi + 3] - y1 * b) * invU;
                x[xi] = 0;
                x[xi + 1] = 0;
                x[xi + 2] = 0;
                x[xi + 3] = 0;
                final int l = 4 * t;
                lx[l + op] = y0 - m * y2;
                lx[l + op + 1] = y1 - m * y3;
                lx[l + oq] = y2;
                lx[l + oq + 1] = y3;
                final double l0 = lx[l];
                final double l1 = lx[l + 1];
                final double l2 = lx[l + 2];
                final double l3 = lx[l + 3];
                acc += 0 * (l0 + l1 + l2 + l3);
                final double ri0 = rs[2 * i];
                final double ri1 = rs[2 * i + 1];
                colLBits = Math.max(colLBits, Math.max(Math.max(bits(Math.abs(l0) * ri0 * invR0), bits(Math.abs(l1) * ri1 * invR0)),
                        Math.max(bits(Math.abs(l2) * ri0 * invR1), bits(Math.abs(l3) * ri1 * invR1))));
            }
            f.colMaxL[j] = Double.longBitsToDouble(colLBits);
            maxLBits = Math.max(maxLBits, colLBits);
        }
        f.minPivot = minPivot;
        f.maxL = Double.longBitsToDouble(maxLBits);
        f.swaps = swaps;
        if (Double.isNaN(acc)) {
            f.failedBlock = -1;
            return Factors.NON_FINITE;
        }
        return Factors.OK;
    }

    /**
     * Raw bits of a non-negative double: their order as signed longs is the order of the values (and a positive NaN,
     * which {@code Math.abs} gives, is above infinity), so maxima of magnitudes are taken on longs. {@code Math.max} on
     * doubles handles NaN and signed zeros with a sequence of instructions whose latency, in the running maxima of the
     * indicators, cost about 10% of a refactorization (RTE 6515); the long maximum is a conditional move. Scale factors
     * are powers of 2, so applying them to each entry before the maximum gives the same value as after it.
     */
    private static long bits(double magnitude) {
        return Double.doubleToRawLongBits(magnitude);
    }

    @Override
    public void refreshMaxL(Factors f, int k) {
        final int[] lColStart = f.symbolic.lColStart;
        final int[] lBlockRow = f.symbolic.lBlockRow;
        final double[] lx = f.lx;
        final double[] rs = f.rowScale;
        final double invR0 = 1 / rs[2 * k];
        final double invR1 = 1 / rs[2 * k + 1];
        long colLBits = 0;
        for (int t = lColStart[k]; t < lColStart[k + 1]; t++) {
            final int i = lBlockRow[t];
            final int l = 4 * t;
            final double ri0 = rs[2 * i];
            final double ri1 = rs[2 * i + 1];
            colLBits = Math.max(colLBits, Math.max(Math.max(bits(Math.abs(lx[l]) * ri0 * invR0), bits(Math.abs(lx[l + 1]) * ri1 * invR0)),
                    Math.max(bits(Math.abs(lx[l + 2]) * ri0 * invR1), bits(Math.abs(lx[l + 3]) * ri1 * invR1))));
        }
        f.colMaxL[k] = Double.longBitsToDouble(colLBits);
    }

    @Override
    public void forwardL(Factors f, double[] y, int[] blocks, int count) {
        final Symbolic sym = f.symbolic;
        final int[] lColStart = sym.lColStart;
        final int[] lBlockRow = sym.lBlockRow;
        final double[] lx = f.lx;
        final int end = blocks == null ? sym.blockCount : count;
        // axpy over the block columns of L
        for (int t = 0; t < end; t++) {
            final int j = blocks == null ? t : blocks[t];
            final double y0 = y[2 * j];
            final double y1 = y[2 * j + 1];
            for (int p = lColStart[j]; p < lColStart[j + 1]; p++) {
                final int i = 2 * lBlockRow[p];
                final int l = 4 * p;
                y[i] -= lx[l] * y0 + lx[l + 2] * y1;
                y[i + 1] -= lx[l + 1] * y0 + lx[l + 3] * y1;
            }
        }
    }

    @Override
    public void backwardDU(Factors f, double[] y, int[] blocks, int count) {
        final Symbolic sym = f.symbolic;
        final int[] lColStart = sym.lColStart;
        final int[] lBlockRow = sym.lBlockRow;
        final double[] ux = f.ux;
        final double[] d = f.d;
        final int[] dPiv = f.dPiv;
        final int end = blocks == null ? sym.blockCount : count;
        // dot products over the block rows of D U, then D_k^-1 through its pivoted LU
        for (int t = end - 1; t >= 0; t--) {
            final int k = blocks == null ? t : blocks[t];
            double t0 = y[2 * k];
            double t1 = y[2 * k + 1];
            for (int p = lColStart[k]; p < lColStart[k + 1]; p++) {
                final int i = 2 * lBlockRow[p];
                final int u = 4 * p;
                final double z0 = y[i];
                final double z1 = y[i + 1];
                t0 -= ux[u] * z0 + ux[u + 2] * z1;
                t1 -= ux[u + 1] * z0 + ux[u + 3] * z1;
            }
            y[2 * k] = t0;
            y[2 * k + 1] = t1;
            final int o = 4 * k;
            final int piv = dPiv[k];
            final double g0 = y[2 * k + piv];
            final double g1 = y[2 * k + 1 - piv] - d[o] * g0;
            final double z1 = g1 * d[o + 3];
            y[2 * k] = (g0 - d[o + 1] * z1) * d[o + 2];
            y[2 * k + 1] = z1;
        }
    }

    @Override
    public void forwardDUT(Factors f, double[] y, int[] blocks, int count) {
        final Symbolic sym = f.symbolic;
        final int[] lColStart = sym.lColStart;
        final int[] lBlockRow = sym.lBlockRow;
        final double[] ux = f.ux;
        final double[] d = f.d;
        final int[] dPiv = f.dPiv;
        final int end = blocks == null ? sym.blockCount : count;
        // w_k = D_k^-T y_k, then axpy with U(k, j)^T over the block row k of D U
        for (int t = 0; t < end; t++) {
            final int k = blocks == null ? t : blocks[t];
            final int o = 4 * k;
            final double g0 = y[2 * k] * d[o + 2];
            final double h1 = (y[2 * k + 1] - d[o + 1] * g0) * d[o + 3];
            final double h0 = g0 - d[o] * h1;
            final int piv = dPiv[k];
            y[2 * k + piv] = h0;
            y[2 * k + 1 - piv] = h1;
            final double w0 = y[2 * k];
            final double w1 = y[2 * k + 1];
            for (int p = lColStart[k]; p < lColStart[k + 1]; p++) {
                final int i = 2 * lBlockRow[p];
                final int u = 4 * p;
                y[i] -= ux[u] * w0 + ux[u + 1] * w1;
                y[i + 1] -= ux[u + 2] * w0 + ux[u + 3] * w1;
            }
        }
    }

    @Override
    public void backwardLT(Factors f, double[] y, int[] blocks, int count) {
        final Symbolic sym = f.symbolic;
        final int[] lColStart = sym.lColStart;
        final int[] lBlockRow = sym.lBlockRow;
        final double[] lx = f.lx;
        final int end = blocks == null ? sym.blockCount : count;
        // dot products with L(i, j)^T over the block columns of L
        for (int t = end - 1; t >= 0; t--) {
            final int j = blocks == null ? t : blocks[t];
            double t0 = y[2 * j];
            double t1 = y[2 * j + 1];
            for (int p = lColStart[j]; p < lColStart[j + 1]; p++) {
                final int i = 2 * lBlockRow[p];
                final int l = 4 * p;
                final double z0 = y[i];
                final double z1 = y[i + 1];
                t0 -= lx[l] * z0 + lx[l + 1] * z1;
                t1 -= lx[l + 2] * z0 + lx[l + 3] * z1;
            }
            y[2 * j] = t0;
            y[2 * j + 1] = t1;
        }
    }

    @Override
    public void solvePanel(Factors f, double[] z, int w) {
        final Symbolic sym = f.symbolic;
        final int nb = sym.blockCount;
        final int[] lColStart = sym.lColStart;
        final int[] lBlockRow = sym.lBlockRow;
        final double[] lx = f.lx;
        final double[] ux = f.ux;
        final double[] d = f.d;
        final int[] dPiv = f.dPiv;
        // forward, as forwardL with an inner loop over the panel
        for (int j = 0; j < nb; j++) {
            final int j0 = 2 * j * w;
            final int j1 = j0 + w;
            for (int p = lColStart[j]; p < lColStart[j + 1]; p++) {
                final int i0 = 2 * lBlockRow[p] * w;
                final int i1 = i0 + w;
                final int l = 4 * p;
                final double l0 = lx[l];
                final double l1 = lx[l + 1];
                final double l2 = lx[l + 2];
                final double l3 = lx[l + 3];
                for (int r = 0; r < w; r++) {
                    final double y0 = z[j0 + r];
                    final double y1 = z[j1 + r];
                    z[i0 + r] -= l0 * y0 + l2 * y1;
                    z[i1 + r] -= l1 * y0 + l3 * y1;
                }
            }
        }
        // backward, as backwardDU: the dot products accumulate in place (same operations on the same values)
        for (int k = nb - 1; k >= 0; k--) {
            final int k0 = 2 * k * w;
            final int k1 = k0 + w;
            for (int p = lColStart[k]; p < lColStart[k + 1]; p++) {
                final int i0 = 2 * lBlockRow[p] * w;
                final int i1 = i0 + w;
                final int u = 4 * p;
                final double u0 = ux[u];
                final double u1 = ux[u + 1];
                final double u2 = ux[u + 2];
                final double u3 = ux[u + 3];
                for (int r = 0; r < w; r++) {
                    final double z0 = z[i0 + r];
                    final double z1 = z[i1 + r];
                    z[k0 + r] -= u0 * z0 + u2 * z1;
                    z[k1 + r] -= u1 * z0 + u3 * z1;
                }
            }
            final int o = 4 * k;
            final double m = d[o];
            final double b = d[o + 1];
            final double invA = d[o + 2];
            final double invU = d[o + 3];
            final int gp = dPiv[k] == 0 ? k0 : k1;
            final int gq = dPiv[k] == 0 ? k1 : k0;
            for (int r = 0; r < w; r++) {
                final double g0 = z[gp + r];
                final double g1 = z[gq + r] - m * g0;
                final double z1 = g1 * invU;
                z[k0 + r] = (g0 - b * z1) * invA;
                z[k1 + r] = z1;
            }
        }
    }

    @Override
    public void solvePanelTransposed(Factors f, double[] z, int w) {
        final Symbolic sym = f.symbolic;
        final int nb = sym.blockCount;
        final int[] lColStart = sym.lColStart;
        final int[] lBlockRow = sym.lBlockRow;
        final double[] lx = f.lx;
        final double[] ux = f.ux;
        final double[] d = f.d;
        final int[] dPiv = f.dPiv;
        // forward, as forwardDUT
        for (int k = 0; k < nb; k++) {
            final int k0 = 2 * k * w;
            final int k1 = k0 + w;
            final int o = 4 * k;
            final double m = d[o];
            final double b = d[o + 1];
            final double invA = d[o + 2];
            final double invU = d[o + 3];
            final int hp = dPiv[k] == 0 ? k0 : k1;
            final int hq = dPiv[k] == 0 ? k1 : k0;
            for (int r = 0; r < w; r++) {
                final double g0 = z[k0 + r] * invA;
                final double h1 = (z[k1 + r] - b * g0) * invU;
                z[hp + r] = g0 - m * h1;
                z[hq + r] = h1;
            }
            for (int p = lColStart[k]; p < lColStart[k + 1]; p++) {
                final int i0 = 2 * lBlockRow[p] * w;
                final int i1 = i0 + w;
                final int u = 4 * p;
                final double u0 = ux[u];
                final double u1 = ux[u + 1];
                final double u2 = ux[u + 2];
                final double u3 = ux[u + 3];
                for (int r = 0; r < w; r++) {
                    final double w0 = z[k0 + r];
                    final double w1 = z[k1 + r];
                    z[i0 + r] -= u0 * w0 + u1 * w1;
                    z[i1 + r] -= u2 * w0 + u3 * w1;
                }
            }
        }
        // backward, as backwardLT, accumulating in place
        for (int j = nb - 1; j >= 0; j--) {
            final int j0 = 2 * j * w;
            final int j1 = j0 + w;
            for (int p = lColStart[j]; p < lColStart[j + 1]; p++) {
                final int i0 = 2 * lBlockRow[p] * w;
                final int i1 = i0 + w;
                final int l = 4 * p;
                final double l0 = lx[l];
                final double l1 = lx[l + 1];
                final double l2 = lx[l + 2];
                final double l3 = lx[l + 3];
                for (int r = 0; r < w; r++) {
                    final double z0 = z[i0 + r];
                    final double z1 = z[i1 + r];
                    z[j0 + r] -= l0 * z0 + l1 * z1;
                    z[j1 + r] -= l2 * z0 + l3 * z1;
                }
            }
        }
    }
}
