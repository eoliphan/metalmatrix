package mm.ffi;

import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;

/**
 * Cached downcall handles for CBLAS functions from Apple Accelerate framework.
 * Uses lazy initialization with double-checked locking for thread-safe singleton handles.
 *
 * All handles use the C calling convention and operate on double-precision (d prefix) vectors/matrices.
 */
public class MethodHandles {

    // ========== cblas_ddot ==========
    // double cblas_ddot(int n, double* x, int incx, double* y, int incy)
    // Computes dot product of two vectors: result = x . y

    private static volatile MethodHandle ddotHandle;

    private static final FunctionDescriptor DDOT_DESC = FunctionDescriptor.of(
        ValueLayout.JAVA_DOUBLE,    // return: double
        ValueLayout.JAVA_INT,       // n: int
        ValueLayout.ADDRESS,        // x: double*
        ValueLayout.JAVA_INT,       // incx: int
        ValueLayout.ADDRESS,        // y: double*
        ValueLayout.JAVA_INT        // incy: int
    );

    public static MethodHandle ddot() {
        if (ddotHandle == null) {
            synchronized (MethodHandles.class) {
                if (ddotHandle == null) {
                    ddotHandle = AccelerateLoader.downcall("cblas_ddot", DDOT_DESC);
                }
            }
        }
        return ddotHandle;
    }

    // ========== cblas_dnrm2 ==========
    // double cblas_dnrm2(int n, double* x, int incx)
    // Computes Euclidean norm (L2 norm) of vector: result = ||x||_2

    private static volatile MethodHandle dnrm2Handle;

    private static final FunctionDescriptor DNRM2_DESC = FunctionDescriptor.of(
        ValueLayout.JAVA_DOUBLE,    // return: double
        ValueLayout.JAVA_INT,       // n: int
        ValueLayout.ADDRESS,        // x: double*
        ValueLayout.JAVA_INT        // incx: int
    );

    public static MethodHandle dnrm2() {
        if (dnrm2Handle == null) {
            synchronized (MethodHandles.class) {
                if (dnrm2Handle == null) {
                    dnrm2Handle = AccelerateLoader.downcall("cblas_dnrm2", DNRM2_DESC);
                }
            }
        }
        return dnrm2Handle;
    }

    // ========== cblas_dscal ==========
    // void cblas_dscal(int n, double alpha, double* x, int incx)
    // Scales vector by scalar: x = alpha * x

    private static volatile MethodHandle dscalHandle;

    private static final FunctionDescriptor DSCAL_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.JAVA_INT,       // n: int
        ValueLayout.JAVA_DOUBLE,    // alpha: double
        ValueLayout.ADDRESS,        // x: double*
        ValueLayout.JAVA_INT        // incx: int
    );

    public static MethodHandle dscal() {
        if (dscalHandle == null) {
            synchronized (MethodHandles.class) {
                if (dscalHandle == null) {
                    dscalHandle = AccelerateLoader.downcall("cblas_dscal", DSCAL_DESC);
                }
            }
        }
        return dscalHandle;
    }

    // ========== cblas_dcopy ==========
    // void cblas_dcopy(int n, double* x, int incx, double* y, int incy)
    // Copies vector: y = x

    private static volatile MethodHandle dcopyHandle;

    private static final FunctionDescriptor DCOPY_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.JAVA_INT,       // n: int
        ValueLayout.ADDRESS,        // x: double*
        ValueLayout.JAVA_INT,       // incx: int
        ValueLayout.ADDRESS,        // y: double*
        ValueLayout.JAVA_INT        // incy: int
    );

    public static MethodHandle dcopy() {
        if (dcopyHandle == null) {
            synchronized (MethodHandles.class) {
                if (dcopyHandle == null) {
                    dcopyHandle = AccelerateLoader.downcall("cblas_dcopy", DCOPY_DESC);
                }
            }
        }
        return dcopyHandle;
    }

    // ========== cblas_daxpy ==========
    // void cblas_daxpy(int n, double alpha, double* x, int incx, double* y, int incy)
    // Computes: y = alpha * x + y

    private static volatile MethodHandle daxpyHandle;

    private static final FunctionDescriptor DAXPY_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.JAVA_INT,       // n: int
        ValueLayout.JAVA_DOUBLE,    // alpha: double
        ValueLayout.ADDRESS,        // x: double*
        ValueLayout.JAVA_INT,       // incx: int
        ValueLayout.ADDRESS,        // y: double*
        ValueLayout.JAVA_INT        // incy: int
    );

    public static MethodHandle daxpy() {
        if (daxpyHandle == null) {
            synchronized (MethodHandles.class) {
                if (daxpyHandle == null) {
                    daxpyHandle = AccelerateLoader.downcall("cblas_daxpy", DAXPY_DESC);
                }
            }
        }
        return daxpyHandle;
    }

    // ========== cblas_dgemm ==========
    // void cblas_dgemm(int order, int transA, int transB, int M, int N, int K,
    //                  double alpha, double* A, int lda, double* B, int ldb,
    //                  double beta, double* C, int ldc)
    // General matrix-matrix multiplication: C = alpha * op(A) * op(B) + beta * C
    // where op(X) is X or X^T depending on trans flags

    private static volatile MethodHandle dgemmHandle;

    private static final FunctionDescriptor DGEMM_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.JAVA_INT,       // order: int (CblasRowMajor=101, CblasColMajor=102)
        ValueLayout.JAVA_INT,       // transA: int (CblasNoTrans=111, CblasTrans=112)
        ValueLayout.JAVA_INT,       // transB: int
        ValueLayout.JAVA_INT,       // M: int (rows of op(A) and C)
        ValueLayout.JAVA_INT,       // N: int (cols of op(B) and C)
        ValueLayout.JAVA_INT,       // K: int (cols of op(A), rows of op(B))
        ValueLayout.JAVA_DOUBLE,    // alpha: double
        ValueLayout.ADDRESS,        // A: double*
        ValueLayout.JAVA_INT,       // lda: int (leading dimension of A)
        ValueLayout.ADDRESS,        // B: double*
        ValueLayout.JAVA_INT,       // ldb: int (leading dimension of B)
        ValueLayout.JAVA_DOUBLE,    // beta: double
        ValueLayout.ADDRESS,        // C: double*
        ValueLayout.JAVA_INT        // ldc: int (leading dimension of C)
    );

    public static MethodHandle dgemm() {
        if (dgemmHandle == null) {
            synchronized (MethodHandles.class) {
                if (dgemmHandle == null) {
                    dgemmHandle = AccelerateLoader.downcall("cblas_dgemm", DGEMM_DESC);
                }
            }
        }
        return dgemmHandle;
    }

    // ========== cblas_dgemv ==========
    // void cblas_dgemv(int order, int trans, int M, int N, double alpha,
    //                  double* A, int lda, double* x, int incx,
    //                  double beta, double* y, int incy)
    // General matrix-vector multiplication: y = alpha * op(A) * x + beta * y

    private static volatile MethodHandle dgemvHandle;

    private static final FunctionDescriptor DGEMV_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.JAVA_INT,       // order: int (CblasRowMajor=101, CblasColMajor=102)
        ValueLayout.JAVA_INT,       // trans: int (CblasNoTrans=111, CblasTrans=112)
        ValueLayout.JAVA_INT,       // M: int (rows of A)
        ValueLayout.JAVA_INT,       // N: int (cols of A)
        ValueLayout.JAVA_DOUBLE,    // alpha: double
        ValueLayout.ADDRESS,        // A: double*
        ValueLayout.JAVA_INT,       // lda: int (leading dimension of A)
        ValueLayout.ADDRESS,        // x: double*
        ValueLayout.JAVA_INT,       // incx: int
        ValueLayout.JAVA_DOUBLE,    // beta: double
        ValueLayout.ADDRESS,        // y: double*
        ValueLayout.JAVA_INT        // incy: int
    );

    public static MethodHandle dgemv() {
        if (dgemvHandle == null) {
            synchronized (MethodHandles.class) {
                if (dgemvHandle == null) {
                    dgemvHandle = AccelerateLoader.downcall("cblas_dgemv", DGEMV_DESC);
                }
            }
        }
        return dgemvHandle;
    }

    // ========== CBLAS Constants ==========
    // Useful constants for order and transpose parameters

    /** Row-major matrix storage order */
    public static final int CblasRowMajor = 101;

    /** Column-major matrix storage order */
    public static final int CblasColMajor = 102;

    /** No transpose operation */
    public static final int CblasNoTrans = 111;

    /** Transpose operation */
    public static final int CblasTrans = 112;

    /** Conjugate transpose operation */
    public static final int CblasConjTrans = 113;

    // ========== Direct Invocation Wrappers ==========
    // These methods handle the invokeExact calls with proper types

    /**
     * Compute dot product of two vectors.
     * @param n Number of elements
     * @param x First vector (MemorySegment)
     * @param incx Stride for x
     * @param y Second vector (MemorySegment)
     * @param incy Stride for y
     * @return The dot product
     */
    public static double callDdot(int n, MemorySegment x, int incx, MemorySegment y, int incy) throws Throwable {
        return (double) ddot().invokeExact(n, x, incx, y, incy);
    }

    /**
     * Compute Euclidean norm of a vector.
     * @param n Number of elements
     * @param x Vector (MemorySegment)
     * @param incx Stride for x
     * @return The Euclidean norm
     */
    public static double callDnrm2(int n, MemorySegment x, int incx) throws Throwable {
        return (double) dnrm2().invokeExact(n, x, incx);
    }

    /**
     * Scale a vector in place: x = alpha * x
     * @param n Number of elements
     * @param alpha Scalar multiplier
     * @param x Vector (MemorySegment) - modified in place
     * @param incx Stride for x
     */
    public static void callDscal(int n, double alpha, MemorySegment x, int incx) throws Throwable {
        dscal().invokeExact(n, alpha, x, incx);
    }

    /**
     * Copy vector x to y.
     * @param n Number of elements
     * @param x Source vector (MemorySegment)
     * @param incx Stride for x
     * @param y Destination vector (MemorySegment) - modified in place
     * @param incy Stride for y
     */
    public static void callDcopy(int n, MemorySegment x, int incx, MemorySegment y, int incy) throws Throwable {
        dcopy().invokeExact(n, x, incx, y, incy);
    }

    /**
     * Compute y = alpha * x + y.
     * @param n Number of elements
     * @param alpha Scalar multiplier for x
     * @param x First vector (MemorySegment)
     * @param incx Stride for x
     * @param y Second vector (MemorySegment) - modified in place
     * @param incy Stride for y
     */
    public static void callDaxpy(int n, double alpha, MemorySegment x, int incx, MemorySegment y, int incy) throws Throwable {
        daxpy().invokeExact(n, alpha, x, incx, y, incy);
    }

    // Private constructor to prevent instantiation
    private MethodHandles() {
        throw new AssertionError("MethodHandles is a utility class and should not be instantiated");
    }
}
