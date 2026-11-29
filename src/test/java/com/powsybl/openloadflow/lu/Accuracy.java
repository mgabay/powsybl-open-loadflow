/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.lu;

/**
 * Accuracy oracle for the tests (requirement R40): residuals in double-double arithmetic, componentwise backward error
 * with the Arioli-Demmel-Duff safeguard, and an independent dense reference (Gaussian elimination with partial
 * pivoting, refined with double-double residuals) for forward errors and componentwise condition numbers.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
final class Accuracy {

    private static final double EPS = Math.ulp(1.0) / 2;

    private Accuracy() {
    }

    /**
     * Returns {@code b - op(A) x} computed in double-double arithmetic (TwoProduct with {@code Math.fma}, TwoSum),
     * rounded to double: accurate to about 1e-32 relative to the terms, far below the backward errors measured.
     */
    static double[] residual(double[][] a, double[] x, double[] b, boolean transposed) {
        int n = b.length;
        double[] r = new double[n];
        for (int i = 0; i < n; i++) {
            double hi = b[i];
            double lo = 0;
            for (int j = 0; j < n; j++) {
                double aij = transposed ? a[j][i] : a[i][j];
                if (aij == 0) {
                    continue;
                }
                // p = -aij * x[j] exactly as ph + pl
                double ph = -aij * x[j];
                double pl = Math.fma(-aij, x[j], -ph);
                // (hi, lo) += (ph, pl)
                double s = hi + ph;
                double bb = s - hi;
                double err = (hi - (s - bb)) + (ph - bb);
                hi = s;
                lo += err + pl;
            }
            r[i] = hi + lo;
        }
        return r;
    }

    /**
     * Componentwise backward error {@code max_i |r_i| / (|A| |x| + |b|)_i}, with the Arioli-Demmel-Duff denominator
     * {@code ||A_i||_inf ||x||_inf + |b_i|} on rows where the componentwise one is below {@code 1000 n eps} times it
     * (e.g. voltage target rows with {@code x_i = b_i = 0}), eps being the machine epsilon {@code 2^-52}.
     */
    static double backwardError(double[][] a, double[] x, double[] b, boolean transposed) {
        return backwardError(a, x, b, transposed, true);
    }

    /**
     * Componentwise backward error, with or without the Arioli-Demmel-Duff safeguard. Without it, this is the quantity
     * of the first-order forward error bound {@code ferr <= condcw * berr}: the safeguard replaces small denominators
     * by {@code ||A_i|| ||x||_inf}, which hides the errors of small solution components when the solution spans many
     * orders of magnitude (badly scaled columns).
     */
    static double backwardError(double[][] a, double[] x, double[] b, boolean transposed, boolean safeguard) {
        int n = b.length;
        double[] r = residual(a, x, b, transposed);
        double xNorm = 0;
        double[] rowSum = new double[n];
        double[] den = new double[n];
        for (int i = 0; i < n; i++) {
            xNorm = Math.max(xNorm, Math.abs(x[i]));
            for (int j = 0; j < n; j++) {
                double aij = Math.abs(transposed ? a[j][i] : a[i][j]);
                rowSum[i] += aij;
                den[i] += aij * Math.abs(x[j]);
            }
            den[i] += Math.abs(b[i]);
        }
        double berr = 0;
        for (int i = 0; i < n; i++) {
            double rowNormwise = rowSum[i] * xNorm + Math.abs(b[i]);
            double d = safeguard && den[i] < 1000 * n * 2 * EPS * rowNormwise ? rowNormwise : den[i];
            if (r[i] != 0) {
                berr = Math.max(berr, Math.abs(r[i]) / d);
            }
        }
        return berr;
    }

    /** LU with partial pivoting of a dense copy: returns the factors in place and the row permutation. */
    private static int[] denseLu(double[][] lu) {
        int n = lu.length;
        int[] perm = new int[n];
        for (int i = 0; i < n; i++) {
            perm[i] = i;
        }
        for (int k = 0; k < n; k++) {
            int p = k;
            for (int i = k + 1; i < n; i++) {
                if (Math.abs(lu[i][k]) > Math.abs(lu[p][k])) {
                    p = i;
                }
            }
            double[] t = lu[k];
            lu[k] = lu[p];
            lu[p] = t;
            int ti = perm[k];
            perm[k] = perm[p];
            perm[p] = ti;
            if (lu[k][k] == 0) {
                throw new IllegalStateException("Singular dense reference");
            }
            for (int i = k + 1; i < n; i++) {
                double m = lu[i][k] / lu[k][k];
                lu[i][k] = m;
                for (int j = k + 1; j < n; j++) {
                    lu[i][j] -= m * lu[k][j];
                }
            }
        }
        return perm;
    }

    private static double[] denseSolve(double[][] lu, int[] perm, double[] b) {
        int n = b.length;
        double[] x = new double[n];
        for (int i = 0; i < n; i++) {
            double s = b[perm[i]];
            for (int j = 0; j < i; j++) {
                s -= lu[i][j] * x[j];
            }
            x[i] = s;
        }
        for (int i = n - 1; i >= 0; i--) {
            double s = x[i];
            for (int j = i + 1; j < n; j++) {
                s -= lu[i][j] * x[j];
            }
            x[i] = s / lu[i][i];
        }
        return x;
    }

    private static double[][] op(double[][] a, boolean transposed) {
        int n = a.length;
        double[][] m = new double[n][n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                m[i][j] = transposed ? a[j][i] : a[i][j];
            }
        }
        return m;
    }

    /**
     * Reference solution of {@code op(A) x = b}: the system is equilibrated with power-of-2 row and column factors
     * (exact), solved by dense partial pivoting LU and refined 5 times with double-double residuals, which converges
     * towards the correctly rounded solution when the condition number of the equilibrated matrix is well below 1e16,
     * whatever the scaling of the original matrix. Fails if the last correction exceeds 1e-12 of the solution (not
     * converged).
     */
    static double[] reference(double[][] a, double[] b, boolean transposed) {
        double[][] m = op(a, transposed);
        int n = b.length;
        double[] r = new double[n];
        double[] c = new double[n];
        for (int i = 0; i < n; i++) {
            double max = 0;
            for (int j = 0; j < n; j++) {
                max = Math.max(max, Math.abs(m[i][j]));
            }
            r[i] = max > 0 ? Math.scalb(1.0, -Math.getExponent(max)) : 1;
        }
        for (int j = 0; j < n; j++) {
            double max = 0;
            for (int i = 0; i < n; i++) {
                max = Math.max(max, Math.abs(m[i][j]) * r[i]);
            }
            c[j] = max > 0 ? Math.scalb(1.0, -Math.getExponent(max)) : 1;
        }
        double[][] s = new double[n][n];
        double[] sb = new double[n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                s[i][j] = r[i] * m[i][j] * c[j];
            }
            sb[i] = r[i] * b[i];
        }
        double[][] lu = op(s, false);
        int[] perm = denseLu(lu);
        double[] y = denseSolve(lu, perm, sb);
        double lastCorrection = Double.POSITIVE_INFINITY;
        for (int step = 0; step < 5; step++) {
            double[] res = residual(s, y, sb, false);
            double[] dy = denseSolve(lu, perm, res);
            for (int i = 0; i < n; i++) {
                y[i] += dy[i];
            }
            lastCorrection = normInf(dy);
        }
        if (!(lastCorrection <= 1e-12 * normInf(y))) {
            throw new IllegalStateException("Dense reference not converged: last correction " + lastCorrection + " for |y| " + normInf(y));
        }
        double[] x = new double[n];
        for (int j = 0; j < n; j++) {
            x[j] = c[j] * y[j];
        }
        return x;
    }

    /**
     * Componentwise condition number {@code || |op(A)^-1| (|op(A)| |x| + |b|) ||_inf / ||x||_inf} (Skeel), with an
     * explicit dense inverse.
     */
    static double componentwiseCondition(double[][] a, double[] x, double[] b, boolean transposed) {
        double[][] m = op(a, transposed);
        int n = b.length;
        double[][] lu = op(m, false);
        int[] perm = denseLu(lu);
        double[] g = new double[n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                g[i] += Math.abs(m[i][j]) * Math.abs(x[j]);
            }
            g[i] += Math.abs(b[i]);
        }
        double[] h = new double[n];
        for (int j = 0; j < n; j++) {
            double[] e = new double[n];
            e[j] = 1;
            double[] col = denseSolve(lu, perm, e);
            for (int i = 0; i < n; i++) {
                h[i] += Math.abs(col[i]) * g[j];
            }
        }
        return normInf(h) / normInf(x);
    }

    static double forwardError(double[] x, double[] reference) {
        double num = 0;
        for (int i = 0; i < x.length; i++) {
            num = Math.max(num, Math.abs(x[i] - reference[i]));
        }
        return num / normInf(reference);
    }

    static double normInf(double[] v) {
        double m = 0;
        for (double value : v) {
            m = Math.max(m, Math.abs(value));
        }
        return m;
    }

    static double eps() {
        return EPS;
    }
}
