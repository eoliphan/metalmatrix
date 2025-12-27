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

    // ========== cblas_dger ==========
    // void cblas_dger(int order, int M, int N, double alpha,
    //                 double* x, int incx, double* y, int incy,
    //                 double* A, int lda)
    // Rank-1 update (outer product): A = alpha * x * y^T + A

    private static volatile MethodHandle dgerHandle;

    private static final FunctionDescriptor DGER_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.JAVA_INT,       // order: int (CblasRowMajor=101, CblasColMajor=102)
        ValueLayout.JAVA_INT,       // M: int (rows of A, length of x)
        ValueLayout.JAVA_INT,       // N: int (cols of A, length of y)
        ValueLayout.JAVA_DOUBLE,    // alpha: double
        ValueLayout.ADDRESS,        // x: double*
        ValueLayout.JAVA_INT,       // incx: int
        ValueLayout.ADDRESS,        // y: double*
        ValueLayout.JAVA_INT,       // incy: int
        ValueLayout.ADDRESS,        // A: double* (result matrix)
        ValueLayout.JAVA_INT        // lda: int (leading dimension of A)
    );

    public static MethodHandle dger() {
        if (dgerHandle == null) {
            synchronized (MethodHandles.class) {
                if (dgerHandle == null) {
                    dgerHandle = AccelerateLoader.downcall("cblas_dger", DGER_DESC);
                }
            }
        }
        return dgerHandle;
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

    // ========== vDSP_vmulD ==========
    // void vDSP_vmulD(double* A, vDSP_Stride IA, double* B, vDSP_Stride IB,
    //                 double* C, vDSP_Stride IC, vDSP_Length N)
    // Element-wise multiplication: C[i] = A[i] * B[i]
    // Note: vDSP_Stride and vDSP_Length are both long on 64-bit systems

    private static volatile MethodHandle vmulDHandle;

    private static final FunctionDescriptor VMULD_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,        // A: double*
        ValueLayout.JAVA_LONG,      // IA: vDSP_Stride (long)
        ValueLayout.ADDRESS,        // B: double*
        ValueLayout.JAVA_LONG,      // IB: vDSP_Stride (long)
        ValueLayout.ADDRESS,        // C: double*
        ValueLayout.JAVA_LONG,      // IC: vDSP_Stride (long)
        ValueLayout.JAVA_LONG       // N: vDSP_Length (unsigned long)
    );

    public static MethodHandle vmulD() {
        if (vmulDHandle == null) {
            synchronized (MethodHandles.class) {
                if (vmulDHandle == null) {
                    vmulDHandle = AccelerateLoader.downcall("vDSP_vmulD", VMULD_DESC);
                }
            }
        }
        return vmulDHandle;
    }

    // ========== vDSP_vdivD ==========
    // void vDSP_vdivD(double* B, vDSP_Stride IB, double* A, vDSP_Stride IA,
    //                 double* C, vDSP_Stride IC, vDSP_Length N)
    // Element-wise division: C[i] = A[i] / B[i]
    // NOTE: The parameter order is B, A, C (divisor first!)

    private static volatile MethodHandle vdivDHandle;

    private static final FunctionDescriptor VDIVD_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,        // B: double* (divisor)
        ValueLayout.JAVA_LONG,      // IB: vDSP_Stride (long)
        ValueLayout.ADDRESS,        // A: double* (dividend)
        ValueLayout.JAVA_LONG,      // IA: vDSP_Stride (long)
        ValueLayout.ADDRESS,        // C: double* (result)
        ValueLayout.JAVA_LONG,      // IC: vDSP_Stride (long)
        ValueLayout.JAVA_LONG       // N: vDSP_Length (unsigned long)
    );

    public static MethodHandle vdivD() {
        if (vdivDHandle == null) {
            synchronized (MethodHandles.class) {
                if (vdivDHandle == null) {
                    vdivDHandle = AccelerateLoader.downcall("vDSP_vdivD", VDIVD_DESC);
                }
            }
        }
        return vdivDHandle;
    }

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

    /**
     * Element-wise multiplication: C[i] = A[i] * B[i]
     * @param a First input vector (MemorySegment)
     * @param b Second input vector (MemorySegment)
     * @param c Output vector (MemorySegment) - modified in place
     * @param n Number of elements
     */
    public static void callVmulD(MemorySegment a, MemorySegment b, MemorySegment c, long n) throws Throwable {
        vmulD().invokeExact(a, 1L, b, 1L, c, 1L, n);
    }

    /**
     * Element-wise division: C[i] = A[i] / B[i]
     * Note: vDSP_vdivD has unusual parameter order (B, A, C), this wrapper normalizes it.
     * @param a Dividend vector (MemorySegment)
     * @param b Divisor vector (MemorySegment)
     * @param c Output vector (MemorySegment) - modified in place
     * @param n Number of elements
     */
    public static void callVdivD(MemorySegment a, MemorySegment b, MemorySegment c, long n) throws Throwable {
        // vDSP_vdivD signature: (B, IB, A, IA, C, IC, N) where C[i] = A[i] / B[i]
        // So we pass b first, then a
        vdivD().invokeExact(b, 1L, a, 1L, c, 1L, n);
    }


    // ========== vDSP_sveD ==========
    // void vDSP_sveD(const double *A, vDSP_Stride IA, double *C, vDSP_Length N)
    // Computes the sum of elements in vector A, stores result in C
    // Note: vDSP_Stride and vDSP_Length are both long on 64-bit systems

    private static volatile MethodHandle sveDHandle;

    private static final FunctionDescriptor SVED_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,        // A: const double*
        ValueLayout.JAVA_LONG,      // IA: vDSP_Stride (long)
        ValueLayout.ADDRESS,        // C: double* (scalar result)
        ValueLayout.JAVA_LONG       // N: vDSP_Length (unsigned long)
    );

    public static MethodHandle sveD() {
        if (sveDHandle == null) {
            synchronized (MethodHandles.class) {
                if (sveDHandle == null) {
                    sveDHandle = AccelerateLoader.downcall("vDSP_sveD", SVED_DESC);
                }
            }
        }
        return sveDHandle;
    }

    /**
     * Compute the sum of elements in a vector.
     * @param a Input vector (MemorySegment)
     * @param c Output scalar (MemorySegment containing a single double)
     * @param n Number of elements
     */
    public static void callSveD(MemorySegment a, MemorySegment c, long n) throws Throwable {
        sveD().invokeExact(a, 1L, c, n);
    }


    // =========================================================================
    // vDSP_minvD - Minimum of vector elements
    // =========================================================================
    private static volatile MethodHandle minvDHandle;
    private static final FunctionDescriptor MINVD_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,        // A: const double*
        ValueLayout.JAVA_LONG,      // IA: vDSP_Stride (long)
        ValueLayout.ADDRESS,        // C: double* (scalar result)
        ValueLayout.JAVA_LONG       // N: vDSP_Length (unsigned long)
    );

    public static MethodHandle minvD() {
        if (minvDHandle == null) {
            synchronized (MethodHandles.class) {
                if (minvDHandle == null) {
                    minvDHandle = AccelerateLoader.downcall("vDSP_minvD", MINVD_DESC);
                }
            }
        }
        return minvDHandle;
    }

    /**
     * Compute the minimum element in a vector.
     * @param a Input vector (MemorySegment)
     * @param c Output scalar (MemorySegment containing a single double)
     * @param n Number of elements
     */
    public static void callMinvD(MemorySegment a, MemorySegment c, long n) throws Throwable {
        minvD().invokeExact(a, 1L, c, n);
    }

    // =========================================================================
    // vDSP_maxvD - Maximum of vector elements
    // =========================================================================
    private static volatile MethodHandle maxvDHandle;
    private static final FunctionDescriptor MAXVD_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,        // A: const double*
        ValueLayout.JAVA_LONG,      // IA: vDSP_Stride (long)
        ValueLayout.ADDRESS,        // C: double* (scalar result)
        ValueLayout.JAVA_LONG       // N: vDSP_Length (unsigned long)
    );

    public static MethodHandle maxvD() {
        if (maxvDHandle == null) {
            synchronized (MethodHandles.class) {
                if (maxvDHandle == null) {
                    maxvDHandle = AccelerateLoader.downcall("vDSP_maxvD", MAXVD_DESC);
                }
            }
        }
        return maxvDHandle;
    }

    /**
     * Compute the maximum element in a vector.
     * @param a Input vector (MemorySegment)
     * @param c Output scalar (MemorySegment containing a single double)
     * @param n Number of elements
     */
    public static void callMaxvD(MemorySegment a, MemorySegment c, long n) throws Throwable {
        maxvD().invokeExact(a, 1L, c, n);
    }


    /**
     * General matrix-matrix multiplication: C = alpha * A * B + beta * C
     * Uses column-major order and no transpose.
     * @param order Matrix storage order (CblasColMajor=102 or CblasRowMajor=101)
     * @param transA Transpose A (CblasNoTrans=111, CblasTrans=112)
     * @param transB Transpose B (CblasNoTrans=111, CblasTrans=112)
     * @param m Number of rows of C (and op(A))
     * @param n Number of columns of C (and op(B))
     * @param k Number of columns of op(A) and rows of op(B)
     * @param alpha Scalar multiplier for A*B
     * @param a Matrix A (MemorySegment)
     * @param lda Leading dimension of A
     * @param b Matrix B (MemorySegment)
     * @param ldb Leading dimension of B
     * @param beta Scalar multiplier for C
     * @param c Matrix C (MemorySegment) - result stored here
     * @param ldc Leading dimension of C
     */
    public static void callDgemm(int order, int transA, int transB,
                                  int m, int n, int k,
                                  double alpha, MemorySegment a, int lda,
                                  MemorySegment b, int ldb,
                                  double beta, MemorySegment c, int ldc) throws Throwable {
        dgemm().invokeExact(order, transA, transB, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    }

    /**
     * Rank-1 update (outer product): A = alpha * x * y^T + A
     * @param order Matrix storage order (CblasColMajor=102 or CblasRowMajor=101)
     * @param m Number of rows of A (length of x)
     * @param n Number of columns of A (length of y)
     * @param alpha Scalar multiplier
     * @param x Column vector (MemorySegment)
     * @param incx Stride for x
     * @param y Row vector (MemorySegment)
     * @param incy Stride for y
     * @param a Matrix A (MemorySegment) - result stored here
     * @param lda Leading dimension of A
     */
    public static void callDger(int order, int m, int n, double alpha,
                                 MemorySegment x, int incx,
                                 MemorySegment y, int incy,
                                 MemorySegment a, int lda) throws Throwable {
        dger().invokeExact(order, m, n, alpha, x, incx, y, incy, a, lda);
    }

    /**
     * General matrix-vector multiplication: y = alpha * op(A) * x + beta * y
     * @param order Matrix storage order (CblasColMajor=102 or CblasRowMajor=101)
     * @param trans Transpose A (CblasNoTrans=111, CblasTrans=112)
     * @param m Number of rows of A
     * @param n Number of columns of A
     * @param alpha Scalar multiplier for A*x
     * @param a Matrix A (MemorySegment)
     * @param lda Leading dimension of A
     * @param x Vector x (MemorySegment)
     * @param incx Stride for x
     * @param beta Scalar multiplier for y
     * @param y Vector y (MemorySegment) - result stored here
     * @param incy Stride for y
     */
    public static void callDgemv(int order, int trans, int m, int n,
                                  double alpha, MemorySegment a, int lda,
                                  MemorySegment x, int incx,
                                  double beta, MemorySegment y, int incy) throws Throwable {
        dgemv().invokeExact(order, trans, m, n, alpha, a, lda, x, incx, beta, y, incy);
    }

    // ========== vForce Mathematical Functions ==========
    // All vForce functions operate on arrays and take count by pointer
    // Signature: void vvfunc(double *result, const double *x, const int *n)

    // ========== vvsqrt ==========
    // void vvsqrt(double *result, const double *x, const int *n)
    // Element-wise square root: result[i] = sqrt(x[i])

    private static volatile MethodHandle vvsqrtHandle;

    private static final FunctionDescriptor VVSQRT_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,        // result: double*
        ValueLayout.ADDRESS,        // x: const double*
        ValueLayout.ADDRESS         // n: const int* (count by pointer)
    );

    public static MethodHandle vvsqrt() {
        if (vvsqrtHandle == null) {
            synchronized (MethodHandles.class) {
                if (vvsqrtHandle == null) {
                    vvsqrtHandle = AccelerateLoader.downcall("vvsqrt", VVSQRT_DESC);
                }
            }
        }
        return vvsqrtHandle;
    }

    // ========== vvsin ==========
    // void vvsin(double *result, const double *x, const int *n)
    // Element-wise sine: result[i] = sin(x[i])

    private static volatile MethodHandle vvsinHandle;

    private static final FunctionDescriptor VVSIN_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,        // result: double*
        ValueLayout.ADDRESS,        // x: const double*
        ValueLayout.ADDRESS         // n: const int* (count by pointer)
    );

    public static MethodHandle vvsin() {
        if (vvsinHandle == null) {
            synchronized (MethodHandles.class) {
                if (vvsinHandle == null) {
                    vvsinHandle = AccelerateLoader.downcall("vvsin", VVSIN_DESC);
                }
            }
        }
        return vvsinHandle;
    }

    // ========== vvcos ==========
    // void vvcos(double *result, const double *x, const int *n)
    // Element-wise cosine: result[i] = cos(x[i])

    private static volatile MethodHandle vvcosHandle;

    private static final FunctionDescriptor VVCOS_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,        // result: double*
        ValueLayout.ADDRESS,        // x: const double*
        ValueLayout.ADDRESS         // n: const int* (count by pointer)
    );

    public static MethodHandle vvcos() {
        if (vvcosHandle == null) {
            synchronized (MethodHandles.class) {
                if (vvcosHandle == null) {
                    vvcosHandle = AccelerateLoader.downcall("vvcos", VVCOS_DESC);
                }
            }
        }
        return vvcosHandle;
    }

    // ========== vvtan ==========
    // void vvtan(double *result, const double *x, const int *n)
    // Element-wise tangent: result[i] = tan(x[i])

    private static volatile MethodHandle vvtanHandle;

    private static final FunctionDescriptor VVTAN_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,        // result: double*
        ValueLayout.ADDRESS,        // x: const double*
        ValueLayout.ADDRESS         // n: const int* (count by pointer)
    );

    public static MethodHandle vvtan() {
        if (vvtanHandle == null) {
            synchronized (MethodHandles.class) {
                if (vvtanHandle == null) {
                    vvtanHandle = AccelerateLoader.downcall("vvtan", VVTAN_DESC);
                }
            }
        }
        return vvtanHandle;
    }

    // ========== vvexp ==========
    // void vvexp(double *result, const double *x, const int *n)
    // Element-wise exponential: result[i] = exp(x[i])

    private static volatile MethodHandle vvexpHandle;

    private static final FunctionDescriptor VVEXP_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,        // result: double*
        ValueLayout.ADDRESS,        // x: const double*
        ValueLayout.ADDRESS         // n: const int* (count by pointer)
    );

    public static MethodHandle vvexp() {
        if (vvexpHandle == null) {
            synchronized (MethodHandles.class) {
                if (vvexpHandle == null) {
                    vvexpHandle = AccelerateLoader.downcall("vvexp", VVEXP_DESC);
                }
            }
        }
        return vvexpHandle;
    }

    // ========== vvlog ==========
    // void vvlog(double *result, const double *x, const int *n)
    // Element-wise natural logarithm: result[i] = log(x[i])

    private static volatile MethodHandle vvlogHandle;

    private static final FunctionDescriptor VVLOG_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,        // result: double*
        ValueLayout.ADDRESS,        // x: const double*
        ValueLayout.ADDRESS         // n: const int* (count by pointer)
    );

    public static MethodHandle vvlog() {
        if (vvlogHandle == null) {
            synchronized (MethodHandles.class) {
                if (vvlogHandle == null) {
                    vvlogHandle = AccelerateLoader.downcall("vvlog", VVLOG_DESC);
                }
            }
        }
        return vvlogHandle;
    }

    // ========== vvpow ==========
    // void vvpow(double *result, const double *exp, const double *base, const int *n)
    // Element-wise power: result[i] = base[i] ^ exp[i]
    // NOTE: Parameter order is result, exponent, base (not result, base, exponent!)

    private static volatile MethodHandle vvpowHandle;

    private static final FunctionDescriptor VVPOW_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,        // result: double*
        ValueLayout.ADDRESS,        // exp: const double* (exponents)
        ValueLayout.ADDRESS,        // base: const double* (bases)
        ValueLayout.ADDRESS         // n: const int* (count by pointer)
    );

    public static MethodHandle vvpow() {
        if (vvpowHandle == null) {
            synchronized (MethodHandles.class) {
                if (vvpowHandle == null) {
                    vvpowHandle = AccelerateLoader.downcall("vvpow", VVPOW_DESC);
                }
            }
        }
        return vvpowHandle;
    }

    // ========== vvfabs ==========
    // void vvfabs(double *result, const double *x, const int *n)
    // Element-wise absolute value: result[i] = |x[i]|

    private static volatile MethodHandle vvfabsHandle;

    private static final FunctionDescriptor VVFABS_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,        // result: double*
        ValueLayout.ADDRESS,        // x: const double*
        ValueLayout.ADDRESS         // n: const int* (count by pointer)
    );

    public static MethodHandle vvfabs() {
        if (vvfabsHandle == null) {
            synchronized (MethodHandles.class) {
                if (vvfabsHandle == null) {
                    vvfabsHandle = AccelerateLoader.downcall("vvfabs", VVFABS_DESC);
                }
            }
        }
        return vvfabsHandle;
    }

    // ========== vForce Invocation Wrappers ==========

    /**
     * Element-wise square root: result[i] = sqrt(x[i])
     * @param result Output array (MemorySegment)
     * @param x Input array (MemorySegment)
     * @param n Count pointer (MemorySegment containing int)
     */
    public static void callVvsqrt(MemorySegment result, MemorySegment x, MemorySegment n) throws Throwable {
        vvsqrt().invokeExact(result, x, n);
    }

    /**
     * Element-wise sine: result[i] = sin(x[i])
     * @param result Output array (MemorySegment)
     * @param x Input array (MemorySegment)
     * @param n Count pointer (MemorySegment containing int)
     */
    public static void callVvsin(MemorySegment result, MemorySegment x, MemorySegment n) throws Throwable {
        vvsin().invokeExact(result, x, n);
    }

    /**
     * Element-wise cosine: result[i] = cos(x[i])
     * @param result Output array (MemorySegment)
     * @param x Input array (MemorySegment)
     * @param n Count pointer (MemorySegment containing int)
     */
    public static void callVvcos(MemorySegment result, MemorySegment x, MemorySegment n) throws Throwable {
        vvcos().invokeExact(result, x, n);
    }

    /**
     * Element-wise tangent: result[i] = tan(x[i])
     * @param result Output array (MemorySegment)
     * @param x Input array (MemorySegment)
     * @param n Count pointer (MemorySegment containing int)
     */
    public static void callVvtan(MemorySegment result, MemorySegment x, MemorySegment n) throws Throwable {
        vvtan().invokeExact(result, x, n);
    }

    /**
     * Element-wise exponential: result[i] = exp(x[i])
     * @param result Output array (MemorySegment)
     * @param x Input array (MemorySegment)
     * @param n Count pointer (MemorySegment containing int)
     */
    public static void callVvexp(MemorySegment result, MemorySegment x, MemorySegment n) throws Throwable {
        vvexp().invokeExact(result, x, n);
    }

    /**
     * Element-wise natural logarithm: result[i] = log(x[i])
     * @param result Output array (MemorySegment)
     * @param x Input array (MemorySegment)
     * @param n Count pointer (MemorySegment containing int)
     */
    public static void callVvlog(MemorySegment result, MemorySegment x, MemorySegment n) throws Throwable {
        vvlog().invokeExact(result, x, n);
    }

    /**
     * Element-wise power: result[i] = base[i] ^ exp[i]
     * Note: vvpow parameter order is (result, exp, base, n), this wrapper uses (result, base, exp, n)
     * @param result Output array (MemorySegment)
     * @param base Base array (MemorySegment)
     * @param exp Exponent array (MemorySegment)
     * @param n Count pointer (MemorySegment containing int)
     */
    public static void callVvpow(MemorySegment result, MemorySegment base, MemorySegment exp, MemorySegment n) throws Throwable {
        // vvpow signature: (result, exp, base, n) - we normalize to (result, base, exp, n)
        vvpow().invokeExact(result, exp, base, n);
    }

    /**
     * Element-wise absolute value: result[i] = |x[i]|
     * @param result Output array (MemorySegment)
     * @param x Input array (MemorySegment)
     * @param n Count pointer (MemorySegment containing int)
     */
    public static void callVvfabs(MemorySegment result, MemorySegment x, MemorySegment n) throws Throwable {
        vvfabs().invokeExact(result, x, n);
    }

    // Private constructor to prevent instantiation
    private MethodHandles() {
        throw new AssertionError("MethodHandles is a utility class and should not be instantiated");
    }
}
