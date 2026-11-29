/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.util.lu;

import com.powsybl.math.matrix.LUDecomposition;
import com.powsybl.math.matrix.Matrix;
import com.powsybl.math.matrix.PrintConfig;
import org.junit.jupiter.api.Test;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.IOException;
import java.io.PrintStream;
import java.net.MalformedURLException;
import java.net.URL;
import java.net.URLClassLoader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * The block LU matrices and decompositions never load the native library of powsybl-math (KLU), which the matrices of
 * powsybl-core load at their initialization ({@code AbstractMathNative}): a workload creating, filling, multiplying,
 * adding, printing, decomposing and solving runs in a class loader of its own, after which the class
 * {@code AbstractMathNative} has not even been loaded by it (stricter than not initialized). Solves of
 * {@link com.powsybl.math.matrix.DenseMatrix} right-hand sides and conversions to the other matrix implementations are
 * deliberately outside the workload: these matrices load the native library by design.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class BlockLuNoNativeLibraryTest {

    private static final String NATIVE_CLASS = "com.powsybl.math.AbstractMathNative";

    /** Class loader of the class path, without parent but the platform one, telling which classes it loaded. */
    private static final class IsolatedClassLoader extends URLClassLoader {

        private IsolatedClassLoader(URL[] urls) {
            super(urls, ClassLoader.getPlatformClassLoader());
        }

        boolean hasLoaded(String className) {
            return findLoadedClass(className) != null;
        }
    }

    /** Block LU workload, run in the isolated class loader. */
    public static final class Workload implements Runnable {

        @Override
        public void run() {
            BlockLuMatrixFactory factory = new BlockLuMatrixFactory();
            // [4 1 0; 1 4 1; 0 1 4]
            Matrix a = factory.create(3, 3, 7);
            a.set(0, 0, 4);
            a.set(1, 0, 1);
            a.set(0, 1, 1);
            a.set(1, 1, 4);
            a.set(2, 1, 1);
            a.set(1, 2, 1);
            a.set(2, 2, 4);
            Matrix product = a.times(a, 2);
            Matrix sum = a.add(product, 1, -1);
            ByteArrayOutputStream out = new ByteArrayOutputStream();
            sum.print(new PrintStream(out, true, StandardCharsets.UTF_8), new PrintConfig(3));
            if (out.size() == 0) {
                throw new IllegalStateException("Nothing printed");
            }
            try (LUDecomposition lu = a.decomposeLU()) {
                double[] x = {5, 6, 5};
                lu.solve(x);
                check(x);
                double[] y = {5, 6, 5};
                lu.solveTransposed(y);
                check(y);
                a.setAtIndex(0, 4);
                lu.update(true);
                lu.update(false);
            }
        }

        private static void check(double[] x) {
            for (double v : x) {
                if (Math.abs(v - 1) > 1e-14) {
                    throw new IllegalStateException("Wrong solution " + v);
                }
            }
        }
    }

    private static URL[] classPath() throws MalformedURLException {
        List<URL> urls = new ArrayList<>();
        for (String entry : System.getProperty("java.class.path").split(File.pathSeparator)) {
            if (!entry.isEmpty()) {
                urls.add(Path.of(entry).toUri().toURL());
            }
        }
        return urls.toArray(URL[]::new);
    }

    @Test
    void testNativeLibraryNotLoaded() throws ReflectiveOperationException, IOException {
        try (IsolatedClassLoader loader = new IsolatedClassLoader(classPath())) {
            Class<?> workloadClass = loader.loadClass(Workload.class.getName());
            assertNotSame(Workload.class, workloadClass);
            ((Runnable) workloadClass.getDeclaredConstructor().newInstance()).run();
            assertTrue(loader.hasLoaded(BlockLuMatrix.class.getName()));
            assertTrue(loader.hasLoaded(BlockLuDecomposition.class.getName()));
            assertFalse(loader.hasLoaded(NATIVE_CLASS));
        }
        // the check detects a matrix of powsybl-core (loading its class without initializing it)
        try (IsolatedClassLoader loader = new IsolatedClassLoader(classPath())) {
            Class.forName("com.powsybl.math.matrix.DenseMatrix", false, loader);
            assertTrue(loader.hasLoaded(NATIVE_CLASS));
        }
    }
}
