/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.lu;

/**
 * Scalar kernel ({@code s = 1}): left-looking sparse LU with static diagonal pivots (decisions D16 and D19-D20 of the
 * design).
 * <p>
 * For each column {@code j} in elimination order, the column of the matrix is scattered into the dense work vector,
 * then for each {@code k} of the pattern of {@code U(:, j)} in increasing order, {@code U(k, j) = x_k} (final, since all
 * updates from earlier columns are done) and {@code x_i -= L(i, k) U(k, j)} for the rows {@code i} of {@code L(:, k)}.
 * The pivot is {@code x_j}, and {@code L(i, j) = x_i / x_j}. The work vector is cleared on the way, entry by entry.
 * <p>
 * Indicators use the scaled magnitudes {@code |r_i a_ij c_j|} (power-of-2 scale factors, applied on the fly, never to
 * the stored factors): smallest pivot, largest {@code |L|} (scaled as {@code r_i l_ij / r_j}), column maxima of
 * {@code U} for the pivot growth. A pivot whose scaled magnitude is below the threshold is replaced by the threshold
 * magnitude with its sign (positive for zero). Non-finite values are detected by testing every pivot and by an
 * accumulator {@code acc += 0 * v} over the stored values, which is NaN if and only if one of them is not finite.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
final class Block1Kernel implements NumericKernel {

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
        final double[] x = f.work;
        final double[] lx = f.lx;
        final double[] ux = f.ux;
        final double[] d = f.d;
        final double[] rs = f.rowScale;
        final double[] cs = f.colScale;
        final double[] colMaxU = f.colMaxU;
        double minPivot = Double.POSITIVE_INFINITY;
        double maxL = 0;
        double acc = 0;
        f.perturbed = 0;
        f.perturbations.clear();
        final int end = blocks == null ? nb : count;
        for (int t0 = 0; t0 < end; t0++) {
            final int j = blocks == null ? t0 : blocks[t0];
            for (int q = colEntryStart[j]; q < colEntryStart[j + 1]; q++) {
                x[dest[q]] += values[entry[q]];
            }
            final double cj = cs[j];
            double uMax = 0;
            for (int q = uColStart[j]; q < uColStart[j + 1]; q++) {
                final int k = uColBlock[q];
                final double u = x[k];
                x[k] = 0;
                ux[uColPos[q]] = u;
                acc += 0 * u;
                final double m = Math.abs(u) * rs[k] * cj;
                uMax = m > uMax ? m : uMax;
                for (int p = lColStart[k]; p < lColStart[k + 1]; p++) {
                    x[lBlockRow[p]] -= lx[p] * u;
                }
            }
            double pivot = x[j];
            x[j] = 0;
            if (!Double.isFinite(pivot)) {
                f.failedBlock = j;
                return Factors.NON_FINITE;
            }
            final double scale = rs[j] * cj;
            final double scaled = Math.abs(pivot) * scale;
            f.colMinPivot[j] = scaled;
            minPivot = Math.min(minPivot, scaled);
            if (scaled < perturbationThreshold) {
                if (!perturbation) {
                    f.failedBlock = j;
                    return Factors.TINY_PIVOT;
                }
                final double perturbedPivot = (pivot < 0 ? -perturbationThreshold : perturbationThreshold) / scale;
                f.recordPerturbation(j, j, perturbedPivot - pivot);
                f.perturbed++;
                pivot = perturbedPivot;
            }
            colMaxU[j] = Math.max(uMax, Math.abs(pivot) * scale);
            final double inv = 1 / pivot;
            d[j] = inv;
            acc += 0 * inv; // the reciprocal of a subnormal pivot overflows
            final double invRj = 1 / rs[j];
            double colL = 0;
            for (int p = lColStart[j]; p < lColStart[j + 1]; p++) {
                final int i = lBlockRow[p];
                final double l = x[i] * inv;
                x[i] = 0;
                lx[p] = l;
                acc += 0 * l;
                final double m = Math.abs(l) * rs[i] * invRj;
                colL = m > colL ? m : colL;
            }
            f.colMaxL[j] = colL;
            maxL = colL > maxL ? colL : maxL;
        }
        f.minPivot = minPivot;
        f.maxL = maxL;
        f.swaps = 0;
        if (Double.isNaN(acc)) {
            f.failedBlock = -1;
            return Factors.NON_FINITE;
        }
        return Factors.OK;
    }

    @Override
    public void refreshMaxL(Factors f, int k) {
        final int[] lColStart = f.symbolic.lColStart;
        final int[] lBlockRow = f.symbolic.lBlockRow;
        final double[] lx = f.lx;
        final double[] rs = f.rowScale;
        final double invRk = 1 / rs[k];
        double colL = 0;
        for (int p = lColStart[k]; p < lColStart[k + 1]; p++) {
            final double m = Math.abs(lx[p]) * rs[lBlockRow[p]] * invRk;
            colL = m > colL ? m : colL;
        }
        f.colMaxL[k] = colL;
    }

    @Override
    public void forwardL(Factors f, double[] y, int[] blocks, int count) {
        final Symbolic sym = f.symbolic;
        final int[] lColStart = sym.lColStart;
        final int[] lBlockRow = sym.lBlockRow;
        final double[] lx = f.lx;
        final int end = blocks == null ? sym.blockCount : count;
        // axpy over the columns of L
        for (int t = 0; t < end; t++) {
            final int j = blocks == null ? t : blocks[t];
            final double yj = y[j];
            for (int p = lColStart[j]; p < lColStart[j + 1]; p++) {
                y[lBlockRow[p]] -= lx[p] * yj;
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
        final int end = blocks == null ? sym.blockCount : count;
        // dot products over the rows of D U (same positions as the columns of L)
        for (int t = end - 1; t >= 0; t--) {
            final int k = blocks == null ? t : blocks[t];
            double sum = y[k];
            for (int p = lColStart[k]; p < lColStart[k + 1]; p++) {
                sum -= ux[p] * y[lBlockRow[p]];
            }
            y[k] = sum * d[k];
        }
    }

    @Override
    public void forwardDUT(Factors f, double[] y, int[] blocks, int count) {
        final Symbolic sym = f.symbolic;
        final int[] lColStart = sym.lColStart;
        final int[] lBlockRow = sym.lBlockRow;
        final double[] ux = f.ux;
        final double[] d = f.d;
        final int end = blocks == null ? sym.blockCount : count;
        // axpy over the rows of D U
        for (int t = 0; t < end; t++) {
            final int k = blocks == null ? t : blocks[t];
            final double w = y[k] * d[k];
            y[k] = w;
            for (int p = lColStart[k]; p < lColStart[k + 1]; p++) {
                y[lBlockRow[p]] -= ux[p] * w;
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
        // dot products over the columns of L
        for (int t = end - 1; t >= 0; t--) {
            final int j = blocks == null ? t : blocks[t];
            double sum = y[j];
            for (int p = lColStart[j]; p < lColStart[j + 1]; p++) {
                sum -= lx[p] * y[lBlockRow[p]];
            }
            y[j] = sum;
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
        for (int j = 0; j < nb; j++) {
            final int jo = j * w;
            for (int p = lColStart[j]; p < lColStart[j + 1]; p++) {
                final int io = lBlockRow[p] * w;
                final double l = lx[p];
                for (int r = 0; r < w; r++) {
                    z[io + r] -= l * z[jo + r];
                }
            }
        }
        for (int k = nb - 1; k >= 0; k--) {
            final int ko = k * w;
            for (int p = lColStart[k]; p < lColStart[k + 1]; p++) {
                final int io = lBlockRow[p] * w;
                final double u = ux[p];
                for (int r = 0; r < w; r++) {
                    z[ko + r] -= u * z[io + r];
                }
            }
            final double dk = d[k];
            for (int r = 0; r < w; r++) {
                z[ko + r] *= dk;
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
        for (int k = 0; k < nb; k++) {
            final int ko = k * w;
            final double dk = d[k];
            for (int r = 0; r < w; r++) {
                z[ko + r] *= dk;
            }
            for (int p = lColStart[k]; p < lColStart[k + 1]; p++) {
                final int io = lBlockRow[p] * w;
                final double u = ux[p];
                for (int r = 0; r < w; r++) {
                    z[io + r] -= u * z[ko + r];
                }
            }
        }
        for (int j = nb - 1; j >= 0; j--) {
            final int jo = j * w;
            for (int p = lColStart[j]; p < lColStart[j + 1]; p++) {
                final int io = lBlockRow[p] * w;
                final double l = lx[p];
                for (int r = 0; r < w; r++) {
                    z[jo + r] -= l * z[io + r];
                }
            }
        }
    }
}
