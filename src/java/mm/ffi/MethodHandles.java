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

    // ==========================================================================
    // Single-Precision (Float) BLAS Functions (s-prefix)
    // ==========================================================================

    // ========== cblas_sdot ==========
    // float cblas_sdot(int n, float* x, int incx, float* y, int incy)
    // Computes dot product of two single-precision vectors: result = x . y

    private static volatile MethodHandle sdotHandle;

    private static final FunctionDescriptor SDOT_DESC = FunctionDescriptor.of(
        ValueLayout.JAVA_FLOAT,     // return: float
        ValueLayout.JAVA_INT,       // n: int
        ValueLayout.ADDRESS,        // x: float*
        ValueLayout.JAVA_INT,       // incx: int
        ValueLayout.ADDRESS,        // y: float*
        ValueLayout.JAVA_INT        // incy: int
    );

    public static MethodHandle sdot() {
        if (sdotHandle == null) {
            synchronized (MethodHandles.class) {
                if (sdotHandle == null) {
                    sdotHandle = AccelerateLoader.downcall("cblas_sdot", SDOT_DESC);
                }
            }
        }
        return sdotHandle;
    }

    // ========== cblas_snrm2 ==========
    // float cblas_snrm2(int n, float* x, int incx)
    // Computes Euclidean norm (L2 norm) of single-precision vector: result = ||x||_2

    private static volatile MethodHandle snrm2Handle;

    private static final FunctionDescriptor SNRM2_DESC = FunctionDescriptor.of(
        ValueLayout.JAVA_FLOAT,     // return: float
        ValueLayout.JAVA_INT,       // n: int
        ValueLayout.ADDRESS,        // x: float*
        ValueLayout.JAVA_INT        // incx: int
    );

    public static MethodHandle snrm2() {
        if (snrm2Handle == null) {
            synchronized (MethodHandles.class) {
                if (snrm2Handle == null) {
                    snrm2Handle = AccelerateLoader.downcall("cblas_snrm2", SNRM2_DESC);
                }
            }
        }
        return snrm2Handle;
    }

    // ========== cblas_sscal ==========
    // void cblas_sscal(int n, float alpha, float* x, int incx)
    // Scales single-precision vector by scalar: x = alpha * x

    private static volatile MethodHandle sscalHandle;

    private static final FunctionDescriptor SSCAL_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.JAVA_INT,       // n: int
        ValueLayout.JAVA_FLOAT,     // alpha: float
        ValueLayout.ADDRESS,        // x: float*
        ValueLayout.JAVA_INT        // incx: int
    );

    public static MethodHandle sscal() {
        if (sscalHandle == null) {
            synchronized (MethodHandles.class) {
                if (sscalHandle == null) {
                    sscalHandle = AccelerateLoader.downcall("cblas_sscal", SSCAL_DESC);
                }
            }
        }
        return sscalHandle;
    }

    // ========== cblas_scopy ==========
    // void cblas_scopy(int n, float* x, int incx, float* y, int incy)
    // Copies single-precision vector: y = x

    private static volatile MethodHandle scopyHandle;

    private static final FunctionDescriptor SCOPY_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.JAVA_INT,       // n: int
        ValueLayout.ADDRESS,        // x: float*
        ValueLayout.JAVA_INT,       // incx: int
        ValueLayout.ADDRESS,        // y: float*
        ValueLayout.JAVA_INT        // incy: int
    );

    public static MethodHandle scopy() {
        if (scopyHandle == null) {
            synchronized (MethodHandles.class) {
                if (scopyHandle == null) {
                    scopyHandle = AccelerateLoader.downcall("cblas_scopy", SCOPY_DESC);
                }
            }
        }
        return scopyHandle;
    }

    // ========== cblas_saxpy ==========
    // void cblas_saxpy(int n, float alpha, float* x, int incx, float* y, int incy)
    // Computes: y = alpha * x + y (single-precision)

    private static volatile MethodHandle saxpyHandle;

    private static final FunctionDescriptor SAXPY_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.JAVA_INT,       // n: int
        ValueLayout.JAVA_FLOAT,     // alpha: float
        ValueLayout.ADDRESS,        // x: float*
        ValueLayout.JAVA_INT,       // incx: int
        ValueLayout.ADDRESS,        // y: float*
        ValueLayout.JAVA_INT        // incy: int
    );

    public static MethodHandle saxpy() {
        if (saxpyHandle == null) {
            synchronized (MethodHandles.class) {
                if (saxpyHandle == null) {
                    saxpyHandle = AccelerateLoader.downcall("cblas_saxpy", SAXPY_DESC);
                }
            }
        }
        return saxpyHandle;
    }

    // ========== cblas_sgemm ==========
    // void cblas_sgemm(int order, int transA, int transB, int M, int N, int K,
    //                  float alpha, float* A, int lda, float* B, int ldb,
    //                  float beta, float* C, int ldc)
    // General single-precision matrix-matrix multiplication: C = alpha * op(A) * op(B) + beta * C

    private static volatile MethodHandle sgemmHandle;

    private static final FunctionDescriptor SGEMM_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.JAVA_INT,       // order: int (CblasRowMajor=101, CblasColMajor=102)
        ValueLayout.JAVA_INT,       // transA: int (CblasNoTrans=111, CblasTrans=112)
        ValueLayout.JAVA_INT,       // transB: int
        ValueLayout.JAVA_INT,       // M: int (rows of op(A) and C)
        ValueLayout.JAVA_INT,       // N: int (cols of op(B) and C)
        ValueLayout.JAVA_INT,       // K: int (cols of op(A), rows of op(B))
        ValueLayout.JAVA_FLOAT,     // alpha: float
        ValueLayout.ADDRESS,        // A: float*
        ValueLayout.JAVA_INT,       // lda: int (leading dimension of A)
        ValueLayout.ADDRESS,        // B: float*
        ValueLayout.JAVA_INT,       // ldb: int (leading dimension of B)
        ValueLayout.JAVA_FLOAT,     // beta: float
        ValueLayout.ADDRESS,        // C: float*
        ValueLayout.JAVA_INT        // ldc: int (leading dimension of C)
    );

    public static MethodHandle sgemm() {
        if (sgemmHandle == null) {
            synchronized (MethodHandles.class) {
                if (sgemmHandle == null) {
                    sgemmHandle = AccelerateLoader.downcall("cblas_sgemm", SGEMM_DESC);
                }
            }
        }
        return sgemmHandle;
    }

    // ========== cblas_sgemv ==========
    // void cblas_sgemv(int order, int trans, int M, int N, float alpha,
    //                  float* A, int lda, float* x, int incx,
    //                  float beta, float* y, int incy)
    // General single-precision matrix-vector multiplication: y = alpha * op(A) * x + beta * y

    private static volatile MethodHandle sgemvHandle;

    private static final FunctionDescriptor SGEMV_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.JAVA_INT,       // order: int (CblasRowMajor=101, CblasColMajor=102)
        ValueLayout.JAVA_INT,       // trans: int (CblasNoTrans=111, CblasTrans=112)
        ValueLayout.JAVA_INT,       // M: int (rows of A)
        ValueLayout.JAVA_INT,       // N: int (cols of A)
        ValueLayout.JAVA_FLOAT,     // alpha: float
        ValueLayout.ADDRESS,        // A: float*
        ValueLayout.JAVA_INT,       // lda: int (leading dimension of A)
        ValueLayout.ADDRESS,        // x: float*
        ValueLayout.JAVA_INT,       // incx: int
        ValueLayout.JAVA_FLOAT,     // beta: float
        ValueLayout.ADDRESS,        // y: float*
        ValueLayout.JAVA_INT        // incy: int
    );

    public static MethodHandle sgemv() {
        if (sgemvHandle == null) {
            synchronized (MethodHandles.class) {
                if (sgemvHandle == null) {
                    sgemvHandle = AccelerateLoader.downcall("cblas_sgemv", SGEMV_DESC);
                }
            }
        }
        return sgemvHandle;
    }

    // ========== Single-Precision Direct Invocation Wrappers ==========

    /**
     * Compute dot product of two single-precision vectors.
     * @param n Number of elements
     * @param x First vector (MemorySegment)
     * @param incx Stride for x
     * @param y Second vector (MemorySegment)
     * @param incy Stride for y
     * @return The dot product
     */
    public static float callSdot(int n, MemorySegment x, int incx, MemorySegment y, int incy) throws Throwable {
        return (float) sdot().invokeExact(n, x, incx, y, incy);
    }

    /**
     * Compute Euclidean norm of a single-precision vector.
     * @param n Number of elements
     * @param x Vector (MemorySegment)
     * @param incx Stride for x
     * @return The Euclidean norm
     */
    public static float callSnrm2(int n, MemorySegment x, int incx) throws Throwable {
        return (float) snrm2().invokeExact(n, x, incx);
    }

    /**
     * Scale a single-precision vector in place: x = alpha * x
     * @param n Number of elements
     * @param alpha Scalar multiplier
     * @param x Vector (MemorySegment) - modified in place
     * @param incx Stride for x
     */
    public static void callSscal(int n, float alpha, MemorySegment x, int incx) throws Throwable {
        sscal().invokeExact(n, alpha, x, incx);
    }

    /**
     * Copy single-precision vector x to y.
     * @param n Number of elements
     * @param x Source vector (MemorySegment)
     * @param incx Stride for x
     * @param y Destination vector (MemorySegment) - modified in place
     * @param incy Stride for y
     */
    public static void callScopy(int n, MemorySegment x, int incx, MemorySegment y, int incy) throws Throwable {
        scopy().invokeExact(n, x, incx, y, incy);
    }

    /**
     * Compute y = alpha * x + y for single-precision vectors.
     * @param n Number of elements
     * @param alpha Scalar multiplier for x
     * @param x First vector (MemorySegment)
     * @param incx Stride for x
     * @param y Second vector (MemorySegment) - modified in place
     * @param incy Stride for y
     */
    public static void callSaxpy(int n, float alpha, MemorySegment x, int incx, MemorySegment y, int incy) throws Throwable {
        saxpy().invokeExact(n, alpha, x, incx, y, incy);
    }

    /**
     * General single-precision matrix-matrix multiplication: C = alpha * A * B + beta * C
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
    public static void callSgemm(int order, int transA, int transB,
                                  int m, int n, int k,
                                  float alpha, MemorySegment a, int lda,
                                  MemorySegment b, int ldb,
                                  float beta, MemorySegment c, int ldc) throws Throwable {
        sgemm().invokeExact(order, transA, transB, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    }

    /**
     * General single-precision matrix-vector multiplication: y = alpha * op(A) * x + beta * y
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
    public static void callSgemv(int order, int trans, int m, int n,
                                  float alpha, MemorySegment a, int lda,
                                  MemorySegment x, int incx,
                                  float beta, MemorySegment y, int incy) throws Throwable {
        sgemv().invokeExact(order, trans, m, n, alpha, a, lda, x, incx, beta, y, incy);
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


    // ========== LAPACK Functions ==========
    // LAPACK routines use Fortran calling conventions - all parameters are pointers

    // ========== dgetrf_ ==========
    // void dgetrf_(int* M, int* N, double* A, int* LDA, int* IPIV, int* INFO)
    // Computes LU factorization with partial pivoting: P*A = L*U
    // - M: number of rows
    // - N: number of columns
    // - A: input matrix (column-major), output contains L and U packed
    // - LDA: leading dimension of A
    // - IPIV: output pivot indices array (size min(M,N))
    // - INFO: 0=success, <0=invalid arg at position |INFO|, >0=singular (U(i,i)=0 at i=INFO)

    private static volatile MethodHandle dgetrfHandle;

    private static final FunctionDescriptor DGETRF_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,        // M: int* (number of rows)
        ValueLayout.ADDRESS,        // N: int* (number of columns)
        ValueLayout.ADDRESS,        // A: double* (matrix, column-major)
        ValueLayout.ADDRESS,        // LDA: int* (leading dimension)
        ValueLayout.ADDRESS,        // IPIV: int* (pivot indices output)
        ValueLayout.ADDRESS         // INFO: int* (result status)
    );

    public static MethodHandle dgetrf() {
        if (dgetrfHandle == null) {
            synchronized (MethodHandles.class) {
                if (dgetrfHandle == null) {
                    dgetrfHandle = AccelerateLoader.downcall("dgetrf_", DGETRF_DESC);
                }
            }
        }
        return dgetrfHandle;
    }

    /**
     * Compute LU factorization with partial pivoting: P*A = L*U
     * 
     * The matrix A is modified in place to contain L (below diagonal, unit diagonal implied)
     * and U (diagonal and above). The pivot indices are returned in ipiv.
     * 
     * @param m     Number of rows of A (MemorySegment containing int)
     * @param n     Number of columns of A (MemorySegment containing int)
     * @param a     Matrix A (MemorySegment, column-major) - modified in place
     * @param lda   Leading dimension of A (MemorySegment containing int)
     * @param ipiv  Pivot indices output (MemorySegment containing int[min(m,n)])
     * @param info  Result status (MemorySegment containing int): 0=success, <0=invalid arg, >0=singular
     */
    public static void callDgetrf(MemorySegment m, MemorySegment n, MemorySegment a,
                                   MemorySegment lda, MemorySegment ipiv, MemorySegment info) throws Throwable {
        dgetrf().invokeExact(m, n, a, lda, ipiv, info);
    }

    // =============================================================================
    // LAPACK dgeqrf_ - QR Factorization (computes QR, stores Q as Householder reflectors)
    // =============================================================================

    private static volatile MethodHandle dgeqrfHandle;

    private static final FunctionDescriptor DGEQRF_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,        // M: int* (number of rows)
        ValueLayout.ADDRESS,        // N: int* (number of columns)
        ValueLayout.ADDRESS,        // A: double* (matrix, column-major; on output contains R and Householder vectors)
        ValueLayout.ADDRESS,        // LDA: int* (leading dimension of A)
        ValueLayout.ADDRESS,        // TAU: double* (scalar factors of Householder reflectors, length min(M,N))
        ValueLayout.ADDRESS,        // WORK: double* (workspace)
        ValueLayout.ADDRESS,        // LWORK: int* (workspace size, -1 for query)
        ValueLayout.ADDRESS         // INFO: int* (result status)
    );

    public static MethodHandle dgeqrf() {
        if (dgeqrfHandle == null) {
            synchronized (MethodHandles.class) {
                if (dgeqrfHandle == null) {
                    dgeqrfHandle = AccelerateLoader.downcall("dgeqrf_", DGEQRF_DESC);
                }
            }
        }
        return dgeqrfHandle;
    }

    /**
     * Compute QR factorization: A = Q*R
     * 
     * The matrix A is modified in place. The upper triangle contains R.
     * The elements below the diagonal, together with TAU, represent Q as
     * a product of min(M,N) Householder reflectors.
     * 
     * @param m     Number of rows of A (MemorySegment containing int)
     * @param n     Number of columns of A (MemorySegment containing int)
     * @param a     Matrix A (MemorySegment, column-major) - modified in place
     * @param lda   Leading dimension of A (MemorySegment containing int)
     * @param tau   Scalar factors of Householder reflectors (MemorySegment, length min(m,n))
     * @param work  Workspace (MemorySegment)
     * @param lwork Workspace size (MemorySegment containing int), -1 for query
     * @param info  Result status (MemorySegment containing int): 0=success, <0=invalid arg
     */
    public static void callDgeqrf(MemorySegment m, MemorySegment n, MemorySegment a,
                                   MemorySegment lda, MemorySegment tau, MemorySegment work,
                                   MemorySegment lwork, MemorySegment info) throws Throwable {
        dgeqrf().invokeExact(m, n, a, lda, tau, work, lwork, info);
    }

    // =============================================================================
    // LAPACK dorgqr_ - Generate Q from Householder reflectors
    // =============================================================================

    private static volatile MethodHandle dorgqrHandle;

    private static final FunctionDescriptor DORGQR_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,        // M: int* (number of rows of Q)
        ValueLayout.ADDRESS,        // N: int* (number of columns of Q to generate, N <= M)
        ValueLayout.ADDRESS,        // K: int* (number of reflectors, K <= N)
        ValueLayout.ADDRESS,        // A: double* (input: Householder vectors from dgeqrf, output: Q)
        ValueLayout.ADDRESS,        // LDA: int* (leading dimension of A)
        ValueLayout.ADDRESS,        // TAU: double* (scalar factors from dgeqrf)
        ValueLayout.ADDRESS,        // WORK: double* (workspace)
        ValueLayout.ADDRESS,        // LWORK: int* (workspace size, -1 for query)
        ValueLayout.ADDRESS         // INFO: int* (result status)
    );

    public static MethodHandle dorgqr() {
        if (dorgqrHandle == null) {
            synchronized (MethodHandles.class) {
                if (dorgqrHandle == null) {
                    dorgqrHandle = AccelerateLoader.downcall("dorgqr_", DORGQR_DESC);
                }
            }
        }
        return dorgqrHandle;
    }

    /**
     * Generate explicit Q matrix from Householder reflectors produced by dgeqrf.
     * 
     * @param m     Number of rows of Q (MemorySegment containing int)
     * @param n     Number of columns of Q to generate (MemorySegment containing int), n <= m
     * @param k     Number of Householder reflectors (MemorySegment containing int), k <= n
     * @param a     Input: Householder vectors from dgeqrf, Output: Q (MemorySegment, column-major)
     * @param lda   Leading dimension of A (MemorySegment containing int)
     * @param tau   Scalar factors from dgeqrf (MemorySegment)
     * @param work  Workspace (MemorySegment)
     * @param lwork Workspace size (MemorySegment containing int), -1 for query
     * @param info  Result status (MemorySegment containing int): 0=success, <0=invalid arg
     */
    public static void callDorgqr(MemorySegment m, MemorySegment n, MemorySegment k,
                                   MemorySegment a, MemorySegment lda, MemorySegment tau,
                                   MemorySegment work, MemorySegment lwork, MemorySegment info) throws Throwable {
        dorgqr().invokeExact(m, n, k, a, lda, tau, work, lwork, info);
    }

    // =========================================================================
    // LAPACK dpotrf_ - Cholesky Factorization
    // =========================================================================

    // dpotrf_(UPLO, N, A, LDA, INFO)
    // UPLO: 'U' for upper, 'L' for lower triangular
    // N: order of matrix A
    // A: on entry, symmetric positive definite matrix; on exit, Cholesky factor
    // LDA: leading dimension of A
    // INFO: 0 = success, <0 = invalid arg, >0 = not positive definite
    private static final FunctionDescriptor DPOTRF_DESC = FunctionDescriptor.ofVoid(
            ValueLayout.ADDRESS,        // UPLO: char* (single byte)
            ValueLayout.ADDRESS,        // N: int*
            ValueLayout.ADDRESS,        // A: double*
            ValueLayout.ADDRESS,        // LDA: int*
            ValueLayout.ADDRESS         // INFO: int*
    );

    private static volatile MethodHandle dpotrfHandle;

    public static MethodHandle dpotrf() {
        if (dpotrfHandle == null) {
            synchronized (MethodHandles.class) {
                if (dpotrfHandle == null) {
                    dpotrfHandle = AccelerateLoader.downcall("dpotrf_", DPOTRF_DESC);
                }
            }
        }
        return dpotrfHandle;
    }

    /**
     * Cholesky factorization of a symmetric positive-definite matrix.
     * Computes A = L*L^T (if uplo='L') or A = U^T*U (if uplo='U').
     *
     * @param uplo  'U' for upper triangular, 'L' for lower triangular (MemorySegment, 1 byte)
     * @param n     Order of matrix A (MemorySegment, int*)
     * @param a     Matrix A, on exit contains L or U (MemorySegment, column-major)
     * @param lda   Leading dimension of A (MemorySegment, int*)
     * @param info  Result code: 0=success, <0=invalid arg, >0=not positive definite (MemorySegment, int*)
     */
    public static void callDpotrf(MemorySegment uplo, MemorySegment n,
                                  MemorySegment a, MemorySegment lda,
                                  MemorySegment info) throws Throwable {
        dpotrf().invokeExact(uplo, n, a, lda, info);
    }

    // ========== LAPACK dgesdd_ - SVD (Divide and Conquer) ==========
    // void dgesdd_(char* JOBZ, int* M, int* N, double* A, int* LDA,
    //              double* S, double* U, int* LDU, double* VT, int* LDVT,
    //              double* WORK, int* LWORK, int* IWORK, int* INFO)
    // Computes SVD of a general M-by-N matrix A using divide-and-conquer.
    // A = U * SIGMA * V^T

    private static final FunctionDescriptor DGESDD_DESC = FunctionDescriptor.ofVoid(
            ValueLayout.ADDRESS,        // JOBZ: char* ('A'=all, 'S'=economy, 'O'=overwrite, 'N'=none)
            ValueLayout.ADDRESS,        // M: int*
            ValueLayout.ADDRESS,        // N: int*
            ValueLayout.ADDRESS,        // A: double* (M x N matrix, column-major)
            ValueLayout.ADDRESS,        // LDA: int*
            ValueLayout.ADDRESS,        // S: double* (min(M,N) singular values)
            ValueLayout.ADDRESS,        // U: double* (M x M or M x min(M,N) depending on JOBZ)
            ValueLayout.ADDRESS,        // LDU: int*
            ValueLayout.ADDRESS,        // VT: double* (N x N or min(M,N) x N depending on JOBZ)
            ValueLayout.ADDRESS,        // LDVT: int*
            ValueLayout.ADDRESS,        // WORK: double* (workspace)
            ValueLayout.ADDRESS,        // LWORK: int* (-1 for query, else workspace size)
            ValueLayout.ADDRESS,        // IWORK: int* (integer workspace, size 8*min(M,N))
            ValueLayout.ADDRESS         // INFO: int*
    );

    private static volatile MethodHandle dgesddHandle;

    public static MethodHandle dgesdd() {
        if (dgesddHandle == null) {
            synchronized (MethodHandles.class) {
                if (dgesddHandle == null) {
                    dgesddHandle = AccelerateLoader.downcall("dgesdd_", DGESDD_DESC);
                }
            }
        }
        return dgesddHandle;
    }

    /**
     * SVD decomposition using divide-and-conquer algorithm.
     * Computes A = U * SIGMA * V^T where SIGMA is diagonal with singular values.
     *
     * @param jobz  'A'=all singular vectors, 'S'=economy, 'O'=overwrite, 'N'=none (MemorySegment, 1 byte)
     * @param m     Number of rows of A (MemorySegment, int*)
     * @param n     Number of columns of A (MemorySegment, int*)
     * @param a     Matrix A, destroyed on exit (MemorySegment, column-major)
     * @param lda   Leading dimension of A (MemorySegment, int*)
     * @param s     Singular values in decreasing order (MemorySegment, min(m,n) doubles)
     * @param u     Left singular vectors (MemorySegment, column-major)
     * @param ldu   Leading dimension of U (MemorySegment, int*)
     * @param vt    Right singular vectors transposed (MemorySegment, column-major)
     * @param ldvt  Leading dimension of VT (MemorySegment, int*)
     * @param work  Workspace array (MemorySegment, doubles)
     * @param lwork Workspace size, -1 for query (MemorySegment, int*)
     * @param iwork Integer workspace (MemorySegment, 8*min(m,n) ints)
     * @param info  Result code: 0=success (MemorySegment, int*)
     */
    public static void callDgesdd(MemorySegment jobz, MemorySegment m, MemorySegment n,
                                  MemorySegment a, MemorySegment lda,
                                  MemorySegment s, MemorySegment u, MemorySegment ldu,
                                  MemorySegment vt, MemorySegment ldvt,
                                  MemorySegment work, MemorySegment lwork,
                                  MemorySegment iwork, MemorySegment info) throws Throwable {
        dgesdd().invokeExact(jobz, m, n, a, lda, s, u, ldu, vt, ldvt, work, lwork, iwork, info);
    }

    // ========== LAPACK dgeev_ - Eigenvalue Decomposition ==========
    // void dgeev_(char* JOBVL, char* JOBVR, int* N, double* A, int* LDA,
    //             double* WR, double* WI, double* VL, int* LDVL,
    //             double* VR, int* LDVR, double* WORK, int* LWORK, int* INFO)
    // Computes eigenvalues and optionally eigenvectors of a general N-by-N matrix.

    private static final FunctionDescriptor DGEEV_DESC = FunctionDescriptor.ofVoid(
            ValueLayout.ADDRESS,        // JOBVL: char* ('N'=no left eigenvectors, 'V'=compute)
            ValueLayout.ADDRESS,        // JOBVR: char* ('N'=no right eigenvectors, 'V'=compute)
            ValueLayout.ADDRESS,        // N: int*
            ValueLayout.ADDRESS,        // A: double* (N x N matrix, column-major, destroyed)
            ValueLayout.ADDRESS,        // LDA: int*
            ValueLayout.ADDRESS,        // WR: double* (real parts of eigenvalues, N doubles)
            ValueLayout.ADDRESS,        // WI: double* (imaginary parts of eigenvalues, N doubles)
            ValueLayout.ADDRESS,        // VL: double* (left eigenvectors, N x N if JOBVL='V')
            ValueLayout.ADDRESS,        // LDVL: int*
            ValueLayout.ADDRESS,        // VR: double* (right eigenvectors, N x N if JOBVR='V')
            ValueLayout.ADDRESS,        // LDVR: int*
            ValueLayout.ADDRESS,        // WORK: double* (workspace)
            ValueLayout.ADDRESS,        // LWORK: int* (-1 for query)
            ValueLayout.ADDRESS         // INFO: int*
    );

    private static volatile MethodHandle dgeevHandle;

    public static MethodHandle dgeev() {
        if (dgeevHandle == null) {
            synchronized (MethodHandles.class) {
                if (dgeevHandle == null) {
                    dgeevHandle = AccelerateLoader.downcall("dgeev_", DGEEV_DESC);
                }
            }
        }
        return dgeevHandle;
    }

    /**
     * Eigenvalue decomposition of a general N-by-N matrix.
     * Computes eigenvalues and optionally left and/or right eigenvectors.
     *
     * @param jobvl 'N'=no left eigenvectors, 'V'=compute left eigenvectors
     * @param jobvr 'N'=no right eigenvectors, 'V'=compute right eigenvectors
     * @param n     Order of matrix A (N x N)
     * @param a     Matrix A, destroyed on exit
     * @param lda   Leading dimension of A
     * @param wr    Real parts of eigenvalues (N doubles)
     * @param wi    Imaginary parts of eigenvalues (N doubles)
     * @param vl    Left eigenvectors if jobvl='V'
     * @param ldvl  Leading dimension of VL
     * @param vr    Right eigenvectors if jobvr='V'
     * @param ldvr  Leading dimension of VR
     * @param work  Workspace array
     * @param lwork Workspace size, -1 for query
     * @param info  Result code: 0=success
     */
    public static void callDgeev(MemorySegment jobvl, MemorySegment jobvr,
                                 MemorySegment n, MemorySegment a, MemorySegment lda,
                                 MemorySegment wr, MemorySegment wi,
                                 MemorySegment vl, MemorySegment ldvl,
                                 MemorySegment vr, MemorySegment ldvr,
                                 MemorySegment work, MemorySegment lwork,
                                 MemorySegment info) throws Throwable {
        dgeev().invokeExact(jobvl, jobvr, n, a, lda, wr, wi, vl, ldvl, vr, ldvr, work, lwork, info);
    }

    // ========== LAPACK dsyev_ - Symmetric Eigenvalue Decomposition ==========
    // void dsyev_(char* JOBZ, char* UPLO, int* N, double* A, int* LDA,
    //             double* W, double* WORK, int* LWORK, int* INFO)
    // Computes all eigenvalues and optionally eigenvectors of a symmetric matrix.

    private static final FunctionDescriptor DSYEV_DESC = FunctionDescriptor.ofVoid(
            ValueLayout.ADDRESS,        // JOBZ: char* ('N'=eigenvalues only, 'V'=eigenvalues+eigenvectors)
            ValueLayout.ADDRESS,        // UPLO: char* ('U'=upper, 'L'=lower)
            ValueLayout.ADDRESS,        // N: int*
            ValueLayout.ADDRESS,        // A: double* (N x N symmetric matrix, column-major)
            ValueLayout.ADDRESS,        // LDA: int*
            ValueLayout.ADDRESS,        // W: double* (eigenvalues in ascending order, N doubles)
            ValueLayout.ADDRESS,        // WORK: double* (workspace)
            ValueLayout.ADDRESS,        // LWORK: int* (-1 for query)
            ValueLayout.ADDRESS         // INFO: int*
    );

    private static volatile MethodHandle dsyevHandle;

    public static MethodHandle dsyev() {
        if (dsyevHandle == null) {
            synchronized (MethodHandles.class) {
                if (dsyevHandle == null) {
                    dsyevHandle = AccelerateLoader.downcall("dsyev_", DSYEV_DESC);
                }
            }
        }
        return dsyevHandle;
    }

    /**
     * Symmetric eigenvalue decomposition.
     * Computes all eigenvalues and optionally eigenvectors of a real symmetric matrix.
     * Eigenvalues are always real for symmetric matrices.
     *
     * @param jobz  'N'=eigenvalues only, 'V'=eigenvalues and eigenvectors
     * @param uplo  'U'=upper triangle stored, 'L'=lower triangle stored
     * @param n     Order of matrix A (N x N)
     * @param a     Symmetric matrix A; on exit, eigenvectors if jobz='V'
     * @param lda   Leading dimension of A
     * @param w     Eigenvalues in ascending order (N doubles)
     * @param work  Workspace array
     * @param lwork Workspace size, -1 for query
     * @param info  Result code: 0=success
     */
    public static void callDsyev(MemorySegment jobz, MemorySegment uplo,
                                 MemorySegment n, MemorySegment a, MemorySegment lda,
                                 MemorySegment w, MemorySegment work, MemorySegment lwork,
                                 MemorySegment info) throws Throwable {
        dsyev().invokeExact(jobz, uplo, n, a, lda, w, work, lwork, info);
    }

    // ========== LAPACK dgesv_ - Linear System Solver ==========
    // void dgesv_(int* N, int* NRHS, double* A, int* LDA, int* IPIV,
    //             double* B, int* LDB, int* INFO)
    // Solves A*X = B for X, where A is N-by-N and B is N-by-NRHS.

    private static final FunctionDescriptor DGESV_DESC = FunctionDescriptor.ofVoid(
            ValueLayout.ADDRESS,        // N: int*
            ValueLayout.ADDRESS,        // NRHS: int* (number of right-hand sides)
            ValueLayout.ADDRESS,        // A: double* (N x N matrix, column-major, destroyed)
            ValueLayout.ADDRESS,        // LDA: int*
            ValueLayout.ADDRESS,        // IPIV: int* (pivot indices, N ints)
            ValueLayout.ADDRESS,        // B: double* (N x NRHS, on exit contains solution X)
            ValueLayout.ADDRESS,        // LDB: int*
            ValueLayout.ADDRESS         // INFO: int*
    );

    private static volatile MethodHandle dgesvHandle;

    public static MethodHandle dgesv() {
        if (dgesvHandle == null) {
            synchronized (MethodHandles.class) {
                if (dgesvHandle == null) {
                    dgesvHandle = AccelerateLoader.downcall("dgesv_", DGESV_DESC);
                }
            }
        }
        return dgesvHandle;
    }

    /**
     * Solves the linear system A*X = B using LU decomposition with partial pivoting.
     *
     * @param n     Order of matrix A (N x N)
     * @param nrhs  Number of right-hand sides (columns in B)
     * @param a     Matrix A, destroyed on exit (contains LU factors)
     * @param lda   Leading dimension of A
     * @param ipiv  Pivot indices (N ints)
     * @param b     Right-hand side matrix B; on exit contains solution X
     * @param ldb   Leading dimension of B
     * @param info  Result code: 0=success, <0=invalid arg, >0=singular matrix
     */
    public static void callDgesv(MemorySegment n, MemorySegment nrhs,
                                 MemorySegment a, MemorySegment lda, MemorySegment ipiv,
                                 MemorySegment b, MemorySegment ldb,
                                 MemorySegment info) throws Throwable {
        dgesv().invokeExact(n, nrhs, a, lda, ipiv, b, ldb, info);
    }

    // ========== LAPACK dgels_ - Least Squares Solver ==========
    // void dgels_(char* TRANS, int* M, int* N, int* NRHS, double* A, int* LDA,
    //             double* B, int* LDB, double* WORK, int* LWORK, int* INFO)
    // Solves overdetermined or underdetermined linear systems using QR or LQ.

    private static final FunctionDescriptor DGELS_DESC = FunctionDescriptor.ofVoid(
            ValueLayout.ADDRESS,        // TRANS: char* ('N'=no transpose, 'T'=transpose)
            ValueLayout.ADDRESS,        // M: int*
            ValueLayout.ADDRESS,        // N: int*
            ValueLayout.ADDRESS,        // NRHS: int*
            ValueLayout.ADDRESS,        // A: double* (M x N matrix, destroyed)
            ValueLayout.ADDRESS,        // LDA: int*
            ValueLayout.ADDRESS,        // B: double* (max(M,N) x NRHS, contains solution on exit)
            ValueLayout.ADDRESS,        // LDB: int*
            ValueLayout.ADDRESS,        // WORK: double* (workspace)
            ValueLayout.ADDRESS,        // LWORK: int* (-1 for query)
            ValueLayout.ADDRESS         // INFO: int*
    );

    private static volatile MethodHandle dgelsHandle;

    public static MethodHandle dgels() {
        if (dgelsHandle == null) {
            synchronized (MethodHandles.class) {
                if (dgelsHandle == null) {
                    dgelsHandle = AccelerateLoader.downcall("dgels_", DGELS_DESC);
                }
            }
        }
        return dgelsHandle;
    }

    /**
     * Solves overdetermined or underdetermined linear systems.
     * For M >= N (overdetermined): minimizes ||B - A*X||_2
     * For M < N (underdetermined): finds minimum norm solution
     *
     * @param trans 'N'=solve A*X=B, 'T'=solve A^T*X=B
     * @param m     Number of rows of A
     * @param n     Number of columns of A
     * @param nrhs  Number of right-hand sides
     * @param a     Matrix A, destroyed on exit
     * @param lda   Leading dimension of A
     * @param b     Right-hand side; on exit, first N rows contain solution (if M>=N)
     * @param ldb   Leading dimension of B
     * @param work  Workspace array
     * @param lwork Workspace size, -1 for query
     * @param info  Result code: 0=success
     */
    public static void callDgels(MemorySegment trans, MemorySegment m, MemorySegment n,
                                 MemorySegment nrhs, MemorySegment a, MemorySegment lda,
                                 MemorySegment b, MemorySegment ldb,
                                 MemorySegment work, MemorySegment lwork,
                                 MemorySegment info) throws Throwable {
        dgels().invokeExact(trans, m, n, nrhs, a, lda, b, ldb, work, lwork, info);
    }

    // ========== LAPACK dgetri_ - Matrix Inverse ==========
    // void dgetri_(int* N, double* A, int* LDA, int* IPIV,
    //              double* WORK, int* LWORK, int* INFO)
    // Computes the inverse of a matrix using LU factorization from dgetrf.

    private static final FunctionDescriptor DGETRI_DESC = FunctionDescriptor.ofVoid(
            ValueLayout.ADDRESS,        // N: int*
            ValueLayout.ADDRESS,        // A: double* (N x N, contains LU on entry, inverse on exit)
            ValueLayout.ADDRESS,        // LDA: int*
            ValueLayout.ADDRESS,        // IPIV: int* (pivot indices from dgetrf)
            ValueLayout.ADDRESS,        // WORK: double* (workspace)
            ValueLayout.ADDRESS,        // LWORK: int* (-1 for query)
            ValueLayout.ADDRESS         // INFO: int*
    );

    private static volatile MethodHandle dgetriHandle;

    public static MethodHandle dgetri() {
        if (dgetriHandle == null) {
            synchronized (MethodHandles.class) {
                if (dgetriHandle == null) {
                    dgetriHandle = AccelerateLoader.downcall("dgetri_", DGETRI_DESC);
                }
            }
        }
        return dgetriHandle;
    }

    /**
     * Computes the inverse of a matrix using the LU factorization from dgetrf.
     *
     * @param n     Order of matrix A (N x N)
     * @param a     On entry, LU factors from dgetrf; on exit, inverse of original A
     * @param lda   Leading dimension of A
     * @param ipiv  Pivot indices from dgetrf (N ints)
     * @param work  Workspace array
     * @param lwork Workspace size, -1 for query
     * @param info  Result code: 0=success, <0=invalid arg, >0=singular (diagonal element is 0)
     */
    public static void callDgetri(MemorySegment n, MemorySegment a, MemorySegment lda,
                                  MemorySegment ipiv, MemorySegment work, MemorySegment lwork,
                                  MemorySegment info) throws Throwable {
        dgetri().invokeExact(n, a, lda, ipiv, work, lwork, info);
    }

    // ========== LAPACK dlange_ - Matrix Norm ==========
    // double dlange_(char* NORM, int* M, int* N, double* A, int* LDA, double* WORK)
    // Computes the value of the matrix norm.
    // NORM: 'M'=max(abs(A(i,j))), '1'=1-norm (max col sum), 'I'=inf-norm (max row sum), 'F'/'E'=Frobenius

    private static final FunctionDescriptor DLANGE_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_DOUBLE,    // return: the computed norm
            ValueLayout.ADDRESS,        // NORM: char* ('M', '1', 'I', 'F', or 'E')
            ValueLayout.ADDRESS,        // M: int* (rows)
            ValueLayout.ADDRESS,        // N: int* (cols)
            ValueLayout.ADDRESS,        // A: double* (M x N matrix)
            ValueLayout.ADDRESS,        // LDA: int* (leading dimension)
            ValueLayout.ADDRESS         // WORK: double* (workspace, size M for 'I' norm, otherwise unused)
    );

    private static volatile MethodHandle dlangeHandle;

    public static MethodHandle dlange() {
        if (dlangeHandle == null) {
            synchronized (MethodHandles.class) {
                if (dlangeHandle == null) {
                    dlangeHandle = AccelerateLoader.downcall("dlange_", DLANGE_DESC);
                }
            }
        }
        return dlangeHandle;
    }

    /**
     * Computes the value of the one norm, or the Frobenius norm, or the infinity norm,
     * or the element of largest absolute value of a real matrix A.
     *
     * @param norm  Type of norm: 'M'=max element, '1'=one-norm, 'I'=infinity-norm, 'F'=Frobenius
     * @param m     Number of rows
     * @param n     Number of columns
     * @param a     Matrix A (M x N)
     * @param lda   Leading dimension of A
     * @param work  Workspace (only needed for 'I' norm, size M)
     * @return The computed norm value
     */
    public static double callDlange(MemorySegment norm, MemorySegment m, MemorySegment n,
                                    MemorySegment a, MemorySegment lda, MemorySegment work) throws Throwable {
        return (double) dlange().invokeExact(norm, m, n, a, lda, work);
    }

    // ==========================================================================
    // Single-Precision (Float) LAPACK Functions (s-prefix)
    // ==========================================================================

    // ========== sgetrf_ ==========
    // void sgetrf_(int* M, int* N, float* A, int* LDA, int* IPIV, int* INFO)
    // Computes LU factorization with partial pivoting: P*A = L*U (single-precision)

    private static volatile MethodHandle sgetrfHandle;

    private static final FunctionDescriptor SGETRF_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,        // M: int* (number of rows)
        ValueLayout.ADDRESS,        // N: int* (number of columns)
        ValueLayout.ADDRESS,        // A: float* (matrix, column-major)
        ValueLayout.ADDRESS,        // LDA: int* (leading dimension)
        ValueLayout.ADDRESS,        // IPIV: int* (pivot indices output)
        ValueLayout.ADDRESS         // INFO: int* (result status)
    );

    public static MethodHandle sgetrf() {
        if (sgetrfHandle == null) {
            synchronized (MethodHandles.class) {
                if (sgetrfHandle == null) {
                    sgetrfHandle = AccelerateLoader.downcall("sgetrf_", SGETRF_DESC);
                }
            }
        }
        return sgetrfHandle;
    }

    /**
     * Compute LU factorization with partial pivoting (single-precision): P*A = L*U
     */
    public static void callSgetrf(MemorySegment m, MemorySegment n, MemorySegment a,
                                   MemorySegment lda, MemorySegment ipiv, MemorySegment info) throws Throwable {
        sgetrf().invokeExact(m, n, a, lda, ipiv, info);
    }

    // ========== sgeqrf_ ==========
    // void sgeqrf_(int* M, int* N, float* A, int* LDA, float* TAU, float* WORK, int* LWORK, int* INFO)
    // Computes QR factorization (single-precision)

    private static volatile MethodHandle sgeqrfHandle;

    private static final FunctionDescriptor SGEQRF_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,        // M: int* (number of rows)
        ValueLayout.ADDRESS,        // N: int* (number of columns)
        ValueLayout.ADDRESS,        // A: float* (matrix, column-major)
        ValueLayout.ADDRESS,        // LDA: int* (leading dimension of A)
        ValueLayout.ADDRESS,        // TAU: float* (scalar factors of Householder reflectors)
        ValueLayout.ADDRESS,        // WORK: float* (workspace)
        ValueLayout.ADDRESS,        // LWORK: int* (workspace size, -1 for query)
        ValueLayout.ADDRESS         // INFO: int* (result status)
    );

    public static MethodHandle sgeqrf() {
        if (sgeqrfHandle == null) {
            synchronized (MethodHandles.class) {
                if (sgeqrfHandle == null) {
                    sgeqrfHandle = AccelerateLoader.downcall("sgeqrf_", SGEQRF_DESC);
                }
            }
        }
        return sgeqrfHandle;
    }

    /**
     * Compute QR factorization (single-precision): A = Q*R
     */
    public static void callSgeqrf(MemorySegment m, MemorySegment n, MemorySegment a,
                                   MemorySegment lda, MemorySegment tau, MemorySegment work,
                                   MemorySegment lwork, MemorySegment info) throws Throwable {
        sgeqrf().invokeExact(m, n, a, lda, tau, work, lwork, info);
    }

    // ========== sorgqr_ ==========
    // void sorgqr_(int* M, int* N, int* K, float* A, int* LDA, float* TAU, float* WORK, int* LWORK, int* INFO)
    // Generate Q from Householder reflectors (single-precision)

    private static volatile MethodHandle sorgqrHandle;

    private static final FunctionDescriptor SORGQR_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,        // M: int* (number of rows of Q)
        ValueLayout.ADDRESS,        // N: int* (number of columns of Q to generate)
        ValueLayout.ADDRESS,        // K: int* (number of reflectors)
        ValueLayout.ADDRESS,        // A: float* (input: Householder vectors, output: Q)
        ValueLayout.ADDRESS,        // LDA: int* (leading dimension of A)
        ValueLayout.ADDRESS,        // TAU: float* (scalar factors from sgeqrf)
        ValueLayout.ADDRESS,        // WORK: float* (workspace)
        ValueLayout.ADDRESS,        // LWORK: int* (workspace size, -1 for query)
        ValueLayout.ADDRESS         // INFO: int* (result status)
    );

    public static MethodHandle sorgqr() {
        if (sorgqrHandle == null) {
            synchronized (MethodHandles.class) {
                if (sorgqrHandle == null) {
                    sorgqrHandle = AccelerateLoader.downcall("sorgqr_", SORGQR_DESC);
                }
            }
        }
        return sorgqrHandle;
    }

    /**
     * Generate explicit Q matrix from Householder reflectors (single-precision)
     */
    public static void callSorgqr(MemorySegment m, MemorySegment n, MemorySegment k,
                                   MemorySegment a, MemorySegment lda, MemorySegment tau,
                                   MemorySegment work, MemorySegment lwork, MemorySegment info) throws Throwable {
        sorgqr().invokeExact(m, n, k, a, lda, tau, work, lwork, info);
    }

    // ========== spotrf_ ==========
    // void spotrf_(char* UPLO, int* N, float* A, int* LDA, int* INFO)
    // Cholesky factorization (single-precision)

    private static volatile MethodHandle spotrfHandle;

    private static final FunctionDescriptor SPOTRF_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,        // UPLO: char* (single byte)
        ValueLayout.ADDRESS,        // N: int*
        ValueLayout.ADDRESS,        // A: float*
        ValueLayout.ADDRESS,        // LDA: int*
        ValueLayout.ADDRESS         // INFO: int*
    );

    public static MethodHandle spotrf() {
        if (spotrfHandle == null) {
            synchronized (MethodHandles.class) {
                if (spotrfHandle == null) {
                    spotrfHandle = AccelerateLoader.downcall("spotrf_", SPOTRF_DESC);
                }
            }
        }
        return spotrfHandle;
    }

    /**
     * Cholesky factorization (single-precision): A = L*L^T or A = U^T*U
     */
    public static void callSpotrf(MemorySegment uplo, MemorySegment n,
                                  MemorySegment a, MemorySegment lda,
                                  MemorySegment info) throws Throwable {
        spotrf().invokeExact(uplo, n, a, lda, info);
    }

    // ========== sgesdd_ ==========
    // void sgesdd_(char* JOBZ, int* M, int* N, float* A, int* LDA,
    //              float* S, float* U, int* LDU, float* VT, int* LDVT,
    //              float* WORK, int* LWORK, int* IWORK, int* INFO)
    // SVD using divide-and-conquer (single-precision)

    private static volatile MethodHandle sgesddHandle;

    private static final FunctionDescriptor SGESDD_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,        // JOBZ: char*
        ValueLayout.ADDRESS,        // M: int*
        ValueLayout.ADDRESS,        // N: int*
        ValueLayout.ADDRESS,        // A: float*
        ValueLayout.ADDRESS,        // LDA: int*
        ValueLayout.ADDRESS,        // S: float* (singular values)
        ValueLayout.ADDRESS,        // U: float*
        ValueLayout.ADDRESS,        // LDU: int*
        ValueLayout.ADDRESS,        // VT: float*
        ValueLayout.ADDRESS,        // LDVT: int*
        ValueLayout.ADDRESS,        // WORK: float*
        ValueLayout.ADDRESS,        // LWORK: int*
        ValueLayout.ADDRESS,        // IWORK: int*
        ValueLayout.ADDRESS         // INFO: int*
    );

    public static MethodHandle sgesdd() {
        if (sgesddHandle == null) {
            synchronized (MethodHandles.class) {
                if (sgesddHandle == null) {
                    sgesddHandle = AccelerateLoader.downcall("sgesdd_", SGESDD_DESC);
                }
            }
        }
        return sgesddHandle;
    }

    /**
     * SVD decomposition using divide-and-conquer (single-precision): A = U * SIGMA * V^T
     */
    public static void callSgesdd(MemorySegment jobz, MemorySegment m, MemorySegment n,
                                  MemorySegment a, MemorySegment lda,
                                  MemorySegment s, MemorySegment u, MemorySegment ldu,
                                  MemorySegment vt, MemorySegment ldvt,
                                  MemorySegment work, MemorySegment lwork,
                                  MemorySegment iwork, MemorySegment info) throws Throwable {
        sgesdd().invokeExact(jobz, m, n, a, lda, s, u, ldu, vt, ldvt, work, lwork, iwork, info);
    }

    // ========== sgeev_ ==========
    // void sgeev_(char* JOBVL, char* JOBVR, int* N, float* A, int* LDA,
    //             float* WR, float* WI, float* VL, int* LDVL,
    //             float* VR, int* LDVR, float* WORK, int* LWORK, int* INFO)
    // Eigenvalue decomposition (single-precision)

    private static volatile MethodHandle sgeevHandle;

    private static final FunctionDescriptor SGEEV_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,        // JOBVL: char*
        ValueLayout.ADDRESS,        // JOBVR: char*
        ValueLayout.ADDRESS,        // N: int*
        ValueLayout.ADDRESS,        // A: float*
        ValueLayout.ADDRESS,        // LDA: int*
        ValueLayout.ADDRESS,        // WR: float* (real parts of eigenvalues)
        ValueLayout.ADDRESS,        // WI: float* (imaginary parts of eigenvalues)
        ValueLayout.ADDRESS,        // VL: float* (left eigenvectors)
        ValueLayout.ADDRESS,        // LDVL: int*
        ValueLayout.ADDRESS,        // VR: float* (right eigenvectors)
        ValueLayout.ADDRESS,        // LDVR: int*
        ValueLayout.ADDRESS,        // WORK: float*
        ValueLayout.ADDRESS,        // LWORK: int*
        ValueLayout.ADDRESS         // INFO: int*
    );

    public static MethodHandle sgeev() {
        if (sgeevHandle == null) {
            synchronized (MethodHandles.class) {
                if (sgeevHandle == null) {
                    sgeevHandle = AccelerateLoader.downcall("sgeev_", SGEEV_DESC);
                }
            }
        }
        return sgeevHandle;
    }

    /**
     * Eigenvalue decomposition of a general matrix (single-precision)
     */
    public static void callSgeev(MemorySegment jobvl, MemorySegment jobvr,
                                 MemorySegment n, MemorySegment a, MemorySegment lda,
                                 MemorySegment wr, MemorySegment wi,
                                 MemorySegment vl, MemorySegment ldvl,
                                 MemorySegment vr, MemorySegment ldvr,
                                 MemorySegment work, MemorySegment lwork,
                                 MemorySegment info) throws Throwable {
        sgeev().invokeExact(jobvl, jobvr, n, a, lda, wr, wi, vl, ldvl, vr, ldvr, work, lwork, info);
    }

    // ========== ssyev_ ==========
    // void ssyev_(char* JOBZ, char* UPLO, int* N, float* A, int* LDA,
    //             float* W, float* WORK, int* LWORK, int* INFO)
    // Symmetric eigenvalue decomposition (single-precision)

    private static volatile MethodHandle ssyevHandle;

    private static final FunctionDescriptor SSYEV_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,        // JOBZ: char*
        ValueLayout.ADDRESS,        // UPLO: char*
        ValueLayout.ADDRESS,        // N: int*
        ValueLayout.ADDRESS,        // A: float*
        ValueLayout.ADDRESS,        // LDA: int*
        ValueLayout.ADDRESS,        // W: float* (eigenvalues)
        ValueLayout.ADDRESS,        // WORK: float*
        ValueLayout.ADDRESS,        // LWORK: int*
        ValueLayout.ADDRESS         // INFO: int*
    );

    public static MethodHandle ssyev() {
        if (ssyevHandle == null) {
            synchronized (MethodHandles.class) {
                if (ssyevHandle == null) {
                    ssyevHandle = AccelerateLoader.downcall("ssyev_", SSYEV_DESC);
                }
            }
        }
        return ssyevHandle;
    }

    /**
     * Symmetric eigenvalue decomposition (single-precision)
     */
    public static void callSsyev(MemorySegment jobz, MemorySegment uplo,
                                 MemorySegment n, MemorySegment a, MemorySegment lda,
                                 MemorySegment w, MemorySegment work, MemorySegment lwork,
                                 MemorySegment info) throws Throwable {
        ssyev().invokeExact(jobz, uplo, n, a, lda, w, work, lwork, info);
    }

    // ========== sgesv_ ==========
    // void sgesv_(int* N, int* NRHS, float* A, int* LDA, int* IPIV,
    //             float* B, int* LDB, int* INFO)
    // Linear system solver (single-precision)

    private static volatile MethodHandle sgesvHandle;

    private static final FunctionDescriptor SGESV_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,        // N: int*
        ValueLayout.ADDRESS,        // NRHS: int*
        ValueLayout.ADDRESS,        // A: float*
        ValueLayout.ADDRESS,        // LDA: int*
        ValueLayout.ADDRESS,        // IPIV: int*
        ValueLayout.ADDRESS,        // B: float*
        ValueLayout.ADDRESS,        // LDB: int*
        ValueLayout.ADDRESS         // INFO: int*
    );

    public static MethodHandle sgesv() {
        if (sgesvHandle == null) {
            synchronized (MethodHandles.class) {
                if (sgesvHandle == null) {
                    sgesvHandle = AccelerateLoader.downcall("sgesv_", SGESV_DESC);
                }
            }
        }
        return sgesvHandle;
    }

    /**
     * Solve linear system A*X = B (single-precision)
     */
    public static void callSgesv(MemorySegment n, MemorySegment nrhs,
                                 MemorySegment a, MemorySegment lda, MemorySegment ipiv,
                                 MemorySegment b, MemorySegment ldb,
                                 MemorySegment info) throws Throwable {
        sgesv().invokeExact(n, nrhs, a, lda, ipiv, b, ldb, info);
    }

    // ========== sgels_ ==========
    // void sgels_(char* TRANS, int* M, int* N, int* NRHS, float* A, int* LDA,
    //             float* B, int* LDB, float* WORK, int* LWORK, int* INFO)
    // Least squares solver (single-precision)

    private static volatile MethodHandle sgelsHandle;

    private static final FunctionDescriptor SGELS_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,        // TRANS: char*
        ValueLayout.ADDRESS,        // M: int*
        ValueLayout.ADDRESS,        // N: int*
        ValueLayout.ADDRESS,        // NRHS: int*
        ValueLayout.ADDRESS,        // A: float*
        ValueLayout.ADDRESS,        // LDA: int*
        ValueLayout.ADDRESS,        // B: float*
        ValueLayout.ADDRESS,        // LDB: int*
        ValueLayout.ADDRESS,        // WORK: float*
        ValueLayout.ADDRESS,        // LWORK: int*
        ValueLayout.ADDRESS         // INFO: int*
    );

    public static MethodHandle sgels() {
        if (sgelsHandle == null) {
            synchronized (MethodHandles.class) {
                if (sgelsHandle == null) {
                    sgelsHandle = AccelerateLoader.downcall("sgels_", SGELS_DESC);
                }
            }
        }
        return sgelsHandle;
    }

    /**
     * Solve overdetermined or underdetermined linear systems (single-precision)
     */
    public static void callSgels(MemorySegment trans, MemorySegment m, MemorySegment n,
                                 MemorySegment nrhs, MemorySegment a, MemorySegment lda,
                                 MemorySegment b, MemorySegment ldb,
                                 MemorySegment work, MemorySegment lwork,
                                 MemorySegment info) throws Throwable {
        sgels().invokeExact(trans, m, n, nrhs, a, lda, b, ldb, work, lwork, info);
    }

    // ========== sgetri_ ==========
    // void sgetri_(int* N, float* A, int* LDA, int* IPIV,
    //              float* WORK, int* LWORK, int* INFO)
    // Matrix inverse (single-precision)

    private static volatile MethodHandle sgetriHandle;

    private static final FunctionDescriptor SGETRI_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,        // N: int*
        ValueLayout.ADDRESS,        // A: float*
        ValueLayout.ADDRESS,        // LDA: int*
        ValueLayout.ADDRESS,        // IPIV: int*
        ValueLayout.ADDRESS,        // WORK: float*
        ValueLayout.ADDRESS,        // LWORK: int*
        ValueLayout.ADDRESS         // INFO: int*
    );

    public static MethodHandle sgetri() {
        if (sgetriHandle == null) {
            synchronized (MethodHandles.class) {
                if (sgetriHandle == null) {
                    sgetriHandle = AccelerateLoader.downcall("sgetri_", SGETRI_DESC);
                }
            }
        }
        return sgetriHandle;
    }

    /**
     * Compute matrix inverse using LU factorization (single-precision)
     */
    public static void callSgetri(MemorySegment n, MemorySegment a, MemorySegment lda,
                                  MemorySegment ipiv, MemorySegment work, MemorySegment lwork,
                                  MemorySegment info) throws Throwable {
        sgetri().invokeExact(n, a, lda, ipiv, work, lwork, info);
    }

    // ========== slange_ ==========
    // float slange_(char* NORM, int* M, int* N, float* A, int* LDA, float* WORK)
    // Matrix norm (single-precision)
    // NOTE: On macOS Accelerate (and f2c/CLAPACK), slange_ returns double, not float!

    private static volatile MethodHandle slangeHandle;

    private static final FunctionDescriptor SLANGE_DESC = FunctionDescriptor.of(
        ValueLayout.JAVA_DOUBLE,    // return: double (f2c/Accelerate convention for single-precision functions)
        ValueLayout.ADDRESS,        // NORM: char*
        ValueLayout.ADDRESS,        // M: int*
        ValueLayout.ADDRESS,        // N: int*
        ValueLayout.ADDRESS,        // A: float*
        ValueLayout.ADDRESS,        // LDA: int*
        ValueLayout.ADDRESS         // WORK: float*
    );

    public static MethodHandle slange() {
        if (slangeHandle == null) {
            synchronized (MethodHandles.class) {
                if (slangeHandle == null) {
                    slangeHandle = AccelerateLoader.downcall("slange_", SLANGE_DESC);
                }
            }
        }
        return slangeHandle;
    }

    /**
     * Compute matrix norm (single-precision)
     * Note: Returns float but the underlying LAPACK call on macOS Accelerate returns double
     */
    public static float callSlange(MemorySegment norm, MemorySegment m, MemorySegment n,
                                    MemorySegment a, MemorySegment lda, MemorySegment work) throws Throwable {
        return (float) (double) slange().invokeExact(norm, m, n, a, lda, work);
    }

    // ==========================================================================
    // Double-Precision Complex (z-prefix) BLAS Functions
    // ==========================================================================
    // Complex values are stored as interleaved [real0, imag0, real1, imag1, ...]
    // Increments (incx, incy) are in complex number units (each is 2 doubles)
    // Functions returning complex use output parameters since C can't return structs reliably

    // ========== cblas_zdotu_sub ==========
    // void cblas_zdotu_sub(int n, void* x, int incx, void* y, int incy, void* result)
    // Computes unconjugated complex dot product: result = x . y = sum(x_i * y_i)

    private static volatile MethodHandle zdotuSubHandle;

    private static final FunctionDescriptor ZDOTU_SUB_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.JAVA_INT,       // n: int (number of complex elements)
        ValueLayout.ADDRESS,        // x: void* (complex array, interleaved doubles)
        ValueLayout.JAVA_INT,       // incx: int (stride in complex numbers)
        ValueLayout.ADDRESS,        // y: void* (complex array, interleaved doubles)
        ValueLayout.JAVA_INT,       // incy: int (stride in complex numbers)
        ValueLayout.ADDRESS         // result: void* (output complex number, 2 doubles)
    );

    public static MethodHandle zdotuSub() {
        if (zdotuSubHandle == null) {
            synchronized (MethodHandles.class) {
                if (zdotuSubHandle == null) {
                    zdotuSubHandle = AccelerateLoader.downcall("cblas_zdotu_sub", ZDOTU_SUB_DESC);
                }
            }
        }
        return zdotuSubHandle;
    }

    /**
     * Compute unconjugated complex dot product: result = x . y = sum(x_i * y_i)
     * @param n Number of complex elements
     * @param x First complex vector (interleaved doubles)
     * @param incx Stride for x in complex numbers
     * @param y Second complex vector (interleaved doubles)
     * @param incy Stride for y in complex numbers
     * @param result Output complex number (2 doubles: real, imag)
     */
    public static void callZdotuSub(int n, MemorySegment x, int incx, MemorySegment y, int incy, MemorySegment result) throws Throwable {
        zdotuSub().invokeExact(n, x, incx, y, incy, result);
    }

    // ========== cblas_zdotc_sub ==========
    // void cblas_zdotc_sub(int n, void* x, int incx, void* y, int incy, void* result)
    // Computes conjugated complex dot product: result = x^H . y = sum(conj(x_i) * y_i)

    private static volatile MethodHandle zdotcSubHandle;

    private static final FunctionDescriptor ZDOTC_SUB_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.JAVA_INT,       // n: int (number of complex elements)
        ValueLayout.ADDRESS,        // x: void* (complex array, interleaved doubles)
        ValueLayout.JAVA_INT,       // incx: int (stride in complex numbers)
        ValueLayout.ADDRESS,        // y: void* (complex array, interleaved doubles)
        ValueLayout.JAVA_INT,       // incy: int (stride in complex numbers)
        ValueLayout.ADDRESS         // result: void* (output complex number, 2 doubles)
    );

    public static MethodHandle zdotcSub() {
        if (zdotcSubHandle == null) {
            synchronized (MethodHandles.class) {
                if (zdotcSubHandle == null) {
                    zdotcSubHandle = AccelerateLoader.downcall("cblas_zdotc_sub", ZDOTC_SUB_DESC);
                }
            }
        }
        return zdotcSubHandle;
    }

    /**
     * Compute conjugated complex dot product: result = x^H . y = sum(conj(x_i) * y_i)
     * @param n Number of complex elements
     * @param x First complex vector (interleaved doubles) - conjugated
     * @param incx Stride for x in complex numbers
     * @param y Second complex vector (interleaved doubles)
     * @param incy Stride for y in complex numbers
     * @param result Output complex number (2 doubles: real, imag)
     */
    public static void callZdotcSub(int n, MemorySegment x, int incx, MemorySegment y, int incy, MemorySegment result) throws Throwable {
        zdotcSub().invokeExact(n, x, incx, y, incy, result);
    }

    // ========== cblas_dznrm2 ==========
    // double cblas_dznrm2(int n, void* x, int incx)
    // Computes Euclidean norm of complex vector: ||x||_2 = sqrt(sum(|x_i|^2))

    private static volatile MethodHandle dznrm2Handle;

    private static final FunctionDescriptor DZNRM2_DESC = FunctionDescriptor.of(
        ValueLayout.JAVA_DOUBLE,    // return: double (the norm)
        ValueLayout.JAVA_INT,       // n: int (number of complex elements)
        ValueLayout.ADDRESS,        // x: void* (complex array, interleaved doubles)
        ValueLayout.JAVA_INT        // incx: int (stride in complex numbers)
    );

    public static MethodHandle dznrm2() {
        if (dznrm2Handle == null) {
            synchronized (MethodHandles.class) {
                if (dznrm2Handle == null) {
                    dznrm2Handle = AccelerateLoader.downcall("cblas_dznrm2", DZNRM2_DESC);
                }
            }
        }
        return dznrm2Handle;
    }

    /**
     * Compute Euclidean norm of complex vector: ||x||_2 = sqrt(sum(|x_i|^2))
     * @param n Number of complex elements
     * @param x Complex vector (interleaved doubles)
     * @param incx Stride for x in complex numbers
     * @return The Euclidean norm (a real double)
     */
    public static double callDznrm2(int n, MemorySegment x, int incx) throws Throwable {
        return (double) dznrm2().invokeExact(n, x, incx);
    }

    // ========== cblas_dzasum ==========
    // double cblas_dzasum(int n, void* x, int incx)
    // Computes sum of absolute values: sum(|Re(x_i)| + |Im(x_i)|)

    private static volatile MethodHandle dzasumHandle;

    private static final FunctionDescriptor DZASUM_DESC = FunctionDescriptor.of(
        ValueLayout.JAVA_DOUBLE,    // return: double (the sum)
        ValueLayout.JAVA_INT,       // n: int (number of complex elements)
        ValueLayout.ADDRESS,        // x: void* (complex array, interleaved doubles)
        ValueLayout.JAVA_INT        // incx: int (stride in complex numbers)
    );

    public static MethodHandle dzasum() {
        if (dzasumHandle == null) {
            synchronized (MethodHandles.class) {
                if (dzasumHandle == null) {
                    dzasumHandle = AccelerateLoader.downcall("cblas_dzasum", DZASUM_DESC);
                }
            }
        }
        return dzasumHandle;
    }

    /**
     * Compute sum of absolute values: sum(|Re(x_i)| + |Im(x_i)|)
     * Note: This is NOT the sum of complex magnitudes, but sum of absolute real + absolute imag parts.
     * @param n Number of complex elements
     * @param x Complex vector (interleaved doubles)
     * @param incx Stride for x in complex numbers
     * @return The sum of absolute values (a real double)
     */
    public static double callDzasum(int n, MemorySegment x, int incx) throws Throwable {
        return (double) dzasum().invokeExact(n, x, incx);
    }

    // ========== cblas_zscal ==========
    // void cblas_zscal(int n, void* alpha, void* x, int incx)
    // Scales complex vector by complex scalar: x = alpha * x

    private static volatile MethodHandle zscalHandle;

    private static final FunctionDescriptor ZSCAL_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.JAVA_INT,       // n: int (number of complex elements)
        ValueLayout.ADDRESS,        // alpha: void* (pointer to complex scalar, 2 doubles)
        ValueLayout.ADDRESS,        // x: void* (complex array, interleaved doubles)
        ValueLayout.JAVA_INT        // incx: int (stride in complex numbers)
    );

    public static MethodHandle zscal() {
        if (zscalHandle == null) {
            synchronized (MethodHandles.class) {
                if (zscalHandle == null) {
                    zscalHandle = AccelerateLoader.downcall("cblas_zscal", ZSCAL_DESC);
                }
            }
        }
        return zscalHandle;
    }

    /**
     * Scale complex vector by complex scalar: x = alpha * x
     * @param n Number of complex elements
     * @param alpha Pointer to complex scalar (2 doubles: real, imag)
     * @param x Complex vector (interleaved doubles) - modified in place
     * @param incx Stride for x in complex numbers
     */
    public static void callZscal(int n, MemorySegment alpha, MemorySegment x, int incx) throws Throwable {
        zscal().invokeExact(n, alpha, x, incx);
    }

    // ========== cblas_zdscal ==========
    // void cblas_zdscal(int n, double alpha, void* x, int incx)
    // Scales complex vector by real scalar: x = alpha * x

    private static volatile MethodHandle zdscalHandle;

    private static final FunctionDescriptor ZDSCAL_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.JAVA_INT,       // n: int (number of complex elements)
        ValueLayout.JAVA_DOUBLE,    // alpha: double (real scalar)
        ValueLayout.ADDRESS,        // x: void* (complex array, interleaved doubles)
        ValueLayout.JAVA_INT        // incx: int (stride in complex numbers)
    );

    public static MethodHandle zdscal() {
        if (zdscalHandle == null) {
            synchronized (MethodHandles.class) {
                if (zdscalHandle == null) {
                    zdscalHandle = AccelerateLoader.downcall("cblas_zdscal", ZDSCAL_DESC);
                }
            }
        }
        return zdscalHandle;
    }

    /**
     * Scale complex vector by real scalar: x = alpha * x
     * @param n Number of complex elements
     * @param alpha Real scalar multiplier
     * @param x Complex vector (interleaved doubles) - modified in place
     * @param incx Stride for x in complex numbers
     */
    public static void callZdscal(int n, double alpha, MemorySegment x, int incx) throws Throwable {
        zdscal().invokeExact(n, alpha, x, incx);
    }

    // ========== cblas_zcopy ==========
    // void cblas_zcopy(int n, void* x, int incx, void* y, int incy)
    // Copies complex vector: y = x

    private static volatile MethodHandle zcopyHandle;

    private static final FunctionDescriptor ZCOPY_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.JAVA_INT,       // n: int (number of complex elements)
        ValueLayout.ADDRESS,        // x: void* (source complex array)
        ValueLayout.JAVA_INT,       // incx: int (stride for x)
        ValueLayout.ADDRESS,        // y: void* (destination complex array)
        ValueLayout.JAVA_INT        // incy: int (stride for y)
    );

    public static MethodHandle zcopy() {
        if (zcopyHandle == null) {
            synchronized (MethodHandles.class) {
                if (zcopyHandle == null) {
                    zcopyHandle = AccelerateLoader.downcall("cblas_zcopy", ZCOPY_DESC);
                }
            }
        }
        return zcopyHandle;
    }

    /**
     * Copy complex vector: y = x
     * @param n Number of complex elements
     * @param x Source complex vector (interleaved doubles)
     * @param incx Stride for x in complex numbers
     * @param y Destination complex vector - modified in place
     * @param incy Stride for y in complex numbers
     */
    public static void callZcopy(int n, MemorySegment x, int incx, MemorySegment y, int incy) throws Throwable {
        zcopy().invokeExact(n, x, incx, y, incy);
    }

    // ========== cblas_zaxpy ==========
    // void cblas_zaxpy(int n, void* alpha, void* x, int incx, void* y, int incy)
    // Computes y = alpha * x + y for complex vectors

    private static volatile MethodHandle zaxpyHandle;

    private static final FunctionDescriptor ZAXPY_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.JAVA_INT,       // n: int (number of complex elements)
        ValueLayout.ADDRESS,        // alpha: void* (pointer to complex scalar, 2 doubles)
        ValueLayout.ADDRESS,        // x: void* (complex array)
        ValueLayout.JAVA_INT,       // incx: int (stride for x)
        ValueLayout.ADDRESS,        // y: void* (complex array) - modified in place
        ValueLayout.JAVA_INT        // incy: int (stride for y)
    );

    public static MethodHandle zaxpy() {
        if (zaxpyHandle == null) {
            synchronized (MethodHandles.class) {
                if (zaxpyHandle == null) {
                    zaxpyHandle = AccelerateLoader.downcall("cblas_zaxpy", ZAXPY_DESC);
                }
            }
        }
        return zaxpyHandle;
    }

    /**
     * Compute y = alpha * x + y for complex vectors
     * @param n Number of complex elements
     * @param alpha Pointer to complex scalar (2 doubles: real, imag)
     * @param x Input complex vector (interleaved doubles)
     * @param incx Stride for x in complex numbers
     * @param y Input/output complex vector - modified in place
     * @param incy Stride for y in complex numbers
     */
    public static void callZaxpy(int n, MemorySegment alpha, MemorySegment x, int incx, MemorySegment y, int incy) throws Throwable {
        zaxpy().invokeExact(n, alpha, x, incx, y, incy);
    }

    // ========== cblas_zgemv ==========
    // void cblas_zgemv(int order, int trans, int M, int N, void* alpha,
    //                  void* A, int lda, void* x, int incx,
    //                  void* beta, void* y, int incy)
    // General complex matrix-vector multiplication: y = alpha * op(A) * x + beta * y

    private static volatile MethodHandle zgemvHandle;

    private static final FunctionDescriptor ZGEMV_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.JAVA_INT,       // order: int (CblasRowMajor=101, CblasColMajor=102)
        ValueLayout.JAVA_INT,       // trans: int (CblasNoTrans=111, CblasTrans=112, CblasConjTrans=113)
        ValueLayout.JAVA_INT,       // M: int (rows of A)
        ValueLayout.JAVA_INT,       // N: int (cols of A)
        ValueLayout.ADDRESS,        // alpha: void* (complex scalar)
        ValueLayout.ADDRESS,        // A: void* (complex matrix)
        ValueLayout.JAVA_INT,       // lda: int (leading dimension of A)
        ValueLayout.ADDRESS,        // x: void* (complex vector)
        ValueLayout.JAVA_INT,       // incx: int
        ValueLayout.ADDRESS,        // beta: void* (complex scalar)
        ValueLayout.ADDRESS,        // y: void* (complex vector) - result
        ValueLayout.JAVA_INT        // incy: int
    );

    public static MethodHandle zgemv() {
        if (zgemvHandle == null) {
            synchronized (MethodHandles.class) {
                if (zgemvHandle == null) {
                    zgemvHandle = AccelerateLoader.downcall("cblas_zgemv", ZGEMV_DESC);
                }
            }
        }
        return zgemvHandle;
    }

    /**
     * General complex matrix-vector multiplication: y = alpha * op(A) * x + beta * y
     * @param order Matrix storage order (CblasColMajor=102 or CblasRowMajor=101)
     * @param trans Transpose A (CblasNoTrans=111, CblasTrans=112, CblasConjTrans=113)
     * @param m Number of rows of A
     * @param n Number of columns of A
     * @param alpha Pointer to complex scalar
     * @param a Complex matrix A
     * @param lda Leading dimension of A
     * @param x Complex vector x
     * @param incx Stride for x
     * @param beta Pointer to complex scalar
     * @param y Complex vector y - result stored here
     * @param incy Stride for y
     */
    public static void callZgemv(int order, int trans, int m, int n,
                                  MemorySegment alpha, MemorySegment a, int lda,
                                  MemorySegment x, int incx,
                                  MemorySegment beta, MemorySegment y, int incy) throws Throwable {
        zgemv().invokeExact(order, trans, m, n, alpha, a, lda, x, incx, beta, y, incy);
    }

    // ========== cblas_zgemm ==========
    // void cblas_zgemm(int order, int transA, int transB, int M, int N, int K,
    //                  void* alpha, void* A, int lda, void* B, int ldb,
    //                  void* beta, void* C, int ldc)
    // General complex matrix-matrix multiplication: C = alpha * op(A) * op(B) + beta * C

    private static volatile MethodHandle zgemmHandle;

    private static final FunctionDescriptor ZGEMM_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.JAVA_INT,       // order: int (CblasRowMajor=101, CblasColMajor=102)
        ValueLayout.JAVA_INT,       // transA: int (CblasNoTrans=111, CblasTrans=112, CblasConjTrans=113)
        ValueLayout.JAVA_INT,       // transB: int
        ValueLayout.JAVA_INT,       // M: int (rows of op(A) and C)
        ValueLayout.JAVA_INT,       // N: int (cols of op(B) and C)
        ValueLayout.JAVA_INT,       // K: int (cols of op(A), rows of op(B))
        ValueLayout.ADDRESS,        // alpha: void* (complex scalar)
        ValueLayout.ADDRESS,        // A: void* (complex matrix)
        ValueLayout.JAVA_INT,       // lda: int (leading dimension of A)
        ValueLayout.ADDRESS,        // B: void* (complex matrix)
        ValueLayout.JAVA_INT,       // ldb: int (leading dimension of B)
        ValueLayout.ADDRESS,        // beta: void* (complex scalar)
        ValueLayout.ADDRESS,        // C: void* (complex matrix) - result
        ValueLayout.JAVA_INT        // ldc: int (leading dimension of C)
    );

    public static MethodHandle zgemm() {
        if (zgemmHandle == null) {
            synchronized (MethodHandles.class) {
                if (zgemmHandle == null) {
                    zgemmHandle = AccelerateLoader.downcall("cblas_zgemm", ZGEMM_DESC);
                }
            }
        }
        return zgemmHandle;
    }

    /**
     * General complex matrix-matrix multiplication: C = alpha * op(A) * op(B) + beta * C
     * @param order Matrix storage order (CblasColMajor=102 or CblasRowMajor=101)
     * @param transA Transpose A (CblasNoTrans=111, CblasTrans=112, CblasConjTrans=113)
     * @param transB Transpose B (CblasNoTrans=111, CblasTrans=112, CblasConjTrans=113)
     * @param m Number of rows of C (and op(A))
     * @param n Number of columns of C (and op(B))
     * @param k Number of columns of op(A) and rows of op(B)
     * @param alpha Pointer to complex scalar
     * @param a Complex matrix A
     * @param lda Leading dimension of A
     * @param b Complex matrix B
     * @param ldb Leading dimension of B
     * @param beta Pointer to complex scalar
     * @param c Complex matrix C - result stored here
     * @param ldc Leading dimension of C
     */
    public static void callZgemm(int order, int transA, int transB,
                                  int m, int n, int k,
                                  MemorySegment alpha, MemorySegment a, int lda,
                                  MemorySegment b, int ldb,
                                  MemorySegment beta, MemorySegment c, int ldc) throws Throwable {
        zgemm().invokeExact(order, transA, transB, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    }

    // ==========================================================================
    // Double-Precision Complex (z-prefix) LAPACK Functions
    // ==========================================================================
    // Complex values are stored as interleaved doubles [real0, imag0, real1, imag1, ...]
    // LAPACK uses Fortran calling conventions - all parameters are pointers

    // ========== zgetrf_ ==========
    // void zgetrf_(int* M, int* N, doublecomplex* A, int* LDA, int* IPIV, int* INFO)
    // Computes LU factorization with partial pivoting: P*A = L*U (complex)

    private static volatile MethodHandle zgetrfHandle;

    private static final FunctionDescriptor ZGETRF_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,        // M: int* (number of rows)
        ValueLayout.ADDRESS,        // N: int* (number of columns)
        ValueLayout.ADDRESS,        // A: doublecomplex* (matrix, column-major, interleaved)
        ValueLayout.ADDRESS,        // LDA: int* (leading dimension)
        ValueLayout.ADDRESS,        // IPIV: int* (pivot indices output)
        ValueLayout.ADDRESS         // INFO: int* (result status)
    );

    public static MethodHandle zgetrf() {
        if (zgetrfHandle == null) {
            synchronized (MethodHandles.class) {
                if (zgetrfHandle == null) {
                    zgetrfHandle = AccelerateLoader.downcall("zgetrf_", ZGETRF_DESC);
                }
            }
        }
        return zgetrfHandle;
    }

    /**
     * Compute LU factorization with partial pivoting (complex): P*A = L*U
     */
    public static void callZgetrf(MemorySegment m, MemorySegment n, MemorySegment a,
                                   MemorySegment lda, MemorySegment ipiv, MemorySegment info) throws Throwable {
        zgetrf().invokeExact(m, n, a, lda, ipiv, info);
    }

    // ========== zgeqrf_ ==========
    // void zgeqrf_(int* M, int* N, doublecomplex* A, int* LDA, doublecomplex* TAU,
    //              doublecomplex* WORK, int* LWORK, int* INFO)
    // Computes QR factorization (complex)

    private static volatile MethodHandle zgeqrfHandle;

    private static final FunctionDescriptor ZGEQRF_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,        // M: int* (number of rows)
        ValueLayout.ADDRESS,        // N: int* (number of columns)
        ValueLayout.ADDRESS,        // A: doublecomplex* (matrix, column-major)
        ValueLayout.ADDRESS,        // LDA: int* (leading dimension of A)
        ValueLayout.ADDRESS,        // TAU: doublecomplex* (scalar factors of Householder reflectors)
        ValueLayout.ADDRESS,        // WORK: doublecomplex* (workspace)
        ValueLayout.ADDRESS,        // LWORK: int* (workspace size, -1 for query)
        ValueLayout.ADDRESS         // INFO: int* (result status)
    );

    public static MethodHandle zgeqrf() {
        if (zgeqrfHandle == null) {
            synchronized (MethodHandles.class) {
                if (zgeqrfHandle == null) {
                    zgeqrfHandle = AccelerateLoader.downcall("zgeqrf_", ZGEQRF_DESC);
                }
            }
        }
        return zgeqrfHandle;
    }

    /**
     * Compute QR factorization (complex): A = Q*R
     */
    public static void callZgeqrf(MemorySegment m, MemorySegment n, MemorySegment a,
                                   MemorySegment lda, MemorySegment tau, MemorySegment work,
                                   MemorySegment lwork, MemorySegment info) throws Throwable {
        zgeqrf().invokeExact(m, n, a, lda, tau, work, lwork, info);
    }

    // ========== zungqr_ ==========
    // void zungqr_(int* M, int* N, int* K, doublecomplex* A, int* LDA, doublecomplex* TAU,
    //              doublecomplex* WORK, int* LWORK, int* INFO)
    // Generate Q from Householder reflectors (complex) - note: zungqr not zorgqr for complex

    private static volatile MethodHandle zungqrHandle;

    private static final FunctionDescriptor ZUNGQR_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,        // M: int* (number of rows of Q)
        ValueLayout.ADDRESS,        // N: int* (number of columns of Q to generate)
        ValueLayout.ADDRESS,        // K: int* (number of reflectors)
        ValueLayout.ADDRESS,        // A: doublecomplex* (input: Householder vectors, output: Q)
        ValueLayout.ADDRESS,        // LDA: int* (leading dimension of A)
        ValueLayout.ADDRESS,        // TAU: doublecomplex* (scalar factors from zgeqrf)
        ValueLayout.ADDRESS,        // WORK: doublecomplex* (workspace)
        ValueLayout.ADDRESS,        // LWORK: int* (workspace size, -1 for query)
        ValueLayout.ADDRESS         // INFO: int* (result status)
    );

    public static MethodHandle zungqr() {
        if (zungqrHandle == null) {
            synchronized (MethodHandles.class) {
                if (zungqrHandle == null) {
                    zungqrHandle = AccelerateLoader.downcall("zungqr_", ZUNGQR_DESC);
                }
            }
        }
        return zungqrHandle;
    }

    /**
     * Generate explicit Q matrix from Householder reflectors (complex)
     */
    public static void callZungqr(MemorySegment m, MemorySegment n, MemorySegment k,
                                   MemorySegment a, MemorySegment lda, MemorySegment tau,
                                   MemorySegment work, MemorySegment lwork, MemorySegment info) throws Throwable {
        zungqr().invokeExact(m, n, k, a, lda, tau, work, lwork, info);
    }

    // ========== zgesdd_ ==========
    // void zgesdd_(char* JOBZ, int* M, int* N, doublecomplex* A, int* LDA,
    //              double* S, doublecomplex* U, int* LDU, doublecomplex* VT, int* LDVT,
    //              doublecomplex* WORK, int* LWORK, double* RWORK, int* IWORK, int* INFO)
    // SVD using divide-and-conquer (complex)
    // Note: singular values S are real (double array), not complex

    private static volatile MethodHandle zgesddHandle;

    private static final FunctionDescriptor ZGESDD_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,        // JOBZ: char*
        ValueLayout.ADDRESS,        // M: int*
        ValueLayout.ADDRESS,        // N: int*
        ValueLayout.ADDRESS,        // A: doublecomplex*
        ValueLayout.ADDRESS,        // LDA: int*
        ValueLayout.ADDRESS,        // S: double* (singular values - real)
        ValueLayout.ADDRESS,        // U: doublecomplex*
        ValueLayout.ADDRESS,        // LDU: int*
        ValueLayout.ADDRESS,        // VT: doublecomplex*
        ValueLayout.ADDRESS,        // LDVT: int*
        ValueLayout.ADDRESS,        // WORK: doublecomplex*
        ValueLayout.ADDRESS,        // LWORK: int*
        ValueLayout.ADDRESS,        // RWORK: double* (real workspace)
        ValueLayout.ADDRESS,        // IWORK: int*
        ValueLayout.ADDRESS         // INFO: int*
    );

    public static MethodHandle zgesdd() {
        if (zgesddHandle == null) {
            synchronized (MethodHandles.class) {
                if (zgesddHandle == null) {
                    zgesddHandle = AccelerateLoader.downcall("zgesdd_", ZGESDD_DESC);
                }
            }
        }
        return zgesddHandle;
    }

    /**
     * SVD decomposition using divide-and-conquer (complex): A = U * SIGMA * V^H
     * Note: Singular values are real doubles, U and VT are complex.
     */
    public static void callZgesdd(MemorySegment jobz, MemorySegment m, MemorySegment n,
                                  MemorySegment a, MemorySegment lda,
                                  MemorySegment s, MemorySegment u, MemorySegment ldu,
                                  MemorySegment vt, MemorySegment ldvt,
                                  MemorySegment work, MemorySegment lwork,
                                  MemorySegment rwork, MemorySegment iwork, MemorySegment info) throws Throwable {
        zgesdd().invokeExact(jobz, m, n, a, lda, s, u, ldu, vt, ldvt, work, lwork, rwork, iwork, info);
    }

    // ========== zgeev_ ==========
    // void zgeev_(char* JOBVL, char* JOBVR, int* N, doublecomplex* A, int* LDA,
    //             doublecomplex* W, doublecomplex* VL, int* LDVL,
    //             doublecomplex* VR, int* LDVR, doublecomplex* WORK, int* LWORK,
    //             double* RWORK, int* INFO)
    // Eigenvalue decomposition (complex) - eigenvalues are complex (W), not split into WR/WI

    private static volatile MethodHandle zgeevHandle;

    private static final FunctionDescriptor ZGEEV_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,        // JOBVL: char*
        ValueLayout.ADDRESS,        // JOBVR: char*
        ValueLayout.ADDRESS,        // N: int*
        ValueLayout.ADDRESS,        // A: doublecomplex*
        ValueLayout.ADDRESS,        // LDA: int*
        ValueLayout.ADDRESS,        // W: doublecomplex* (eigenvalues - complex)
        ValueLayout.ADDRESS,        // VL: doublecomplex* (left eigenvectors)
        ValueLayout.ADDRESS,        // LDVL: int*
        ValueLayout.ADDRESS,        // VR: doublecomplex* (right eigenvectors)
        ValueLayout.ADDRESS,        // LDVR: int*
        ValueLayout.ADDRESS,        // WORK: doublecomplex*
        ValueLayout.ADDRESS,        // LWORK: int*
        ValueLayout.ADDRESS,        // RWORK: double* (real workspace)
        ValueLayout.ADDRESS         // INFO: int*
    );

    public static MethodHandle zgeev() {
        if (zgeevHandle == null) {
            synchronized (MethodHandles.class) {
                if (zgeevHandle == null) {
                    zgeevHandle = AccelerateLoader.downcall("zgeev_", ZGEEV_DESC);
                }
            }
        }
        return zgeevHandle;
    }

    /**
     * Eigenvalue decomposition of a general complex matrix.
     * Eigenvalues W are complex (stored as interleaved doubles).
     */
    public static void callZgeev(MemorySegment jobvl, MemorySegment jobvr,
                                 MemorySegment n, MemorySegment a, MemorySegment lda,
                                 MemorySegment w,
                                 MemorySegment vl, MemorySegment ldvl,
                                 MemorySegment vr, MemorySegment ldvr,
                                 MemorySegment work, MemorySegment lwork,
                                 MemorySegment rwork, MemorySegment info) throws Throwable {
        zgeev().invokeExact(jobvl, jobvr, n, a, lda, w, vl, ldvl, vr, ldvr, work, lwork, rwork, info);
    }

    // ========== zheev_ ==========
    // void zheev_(char* JOBZ, char* UPLO, int* N, doublecomplex* A, int* LDA,
    //             double* W, doublecomplex* WORK, int* LWORK, double* RWORK, int* INFO)
    // Hermitian eigenvalue decomposition (eigenvalues are real for Hermitian matrices)

    private static volatile MethodHandle zheevHandle;

    private static final FunctionDescriptor ZHEEV_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,        // JOBZ: char* ('N'=eigenvalues only, 'V'=eigenvalues+eigenvectors)
        ValueLayout.ADDRESS,        // UPLO: char* ('U'=upper, 'L'=lower)
        ValueLayout.ADDRESS,        // N: int*
        ValueLayout.ADDRESS,        // A: doublecomplex* (Hermitian matrix, column-major)
        ValueLayout.ADDRESS,        // LDA: int*
        ValueLayout.ADDRESS,        // W: double* (eigenvalues - real for Hermitian)
        ValueLayout.ADDRESS,        // WORK: doublecomplex*
        ValueLayout.ADDRESS,        // LWORK: int*
        ValueLayout.ADDRESS,        // RWORK: double* (real workspace, size 3*N-2)
        ValueLayout.ADDRESS         // INFO: int*
    );

    public static MethodHandle zheev() {
        if (zheevHandle == null) {
            synchronized (MethodHandles.class) {
                if (zheevHandle == null) {
                    zheevHandle = AccelerateLoader.downcall("zheev_", ZHEEV_DESC);
                }
            }
        }
        return zheevHandle;
    }

    /**
     * Hermitian eigenvalue decomposition (complex matrix with real eigenvalues).
     * Eigenvalues W are real (double array) for Hermitian matrices.
     */
    public static void callZheev(MemorySegment jobz, MemorySegment uplo,
                                 MemorySegment n, MemorySegment a, MemorySegment lda,
                                 MemorySegment w, MemorySegment work, MemorySegment lwork,
                                 MemorySegment rwork, MemorySegment info) throws Throwable {
        zheev().invokeExact(jobz, uplo, n, a, lda, w, work, lwork, rwork, info);
    }

    // ========== zgesv_ ==========
    // void zgesv_(int* N, int* NRHS, doublecomplex* A, int* LDA, int* IPIV,
    //             doublecomplex* B, int* LDB, int* INFO)
    // Linear system solver (complex)

    private static volatile MethodHandle zgesvHandle;

    private static final FunctionDescriptor ZGESV_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,        // N: int*
        ValueLayout.ADDRESS,        // NRHS: int*
        ValueLayout.ADDRESS,        // A: doublecomplex*
        ValueLayout.ADDRESS,        // LDA: int*
        ValueLayout.ADDRESS,        // IPIV: int*
        ValueLayout.ADDRESS,        // B: doublecomplex*
        ValueLayout.ADDRESS,        // LDB: int*
        ValueLayout.ADDRESS         // INFO: int*
    );

    public static MethodHandle zgesv() {
        if (zgesvHandle == null) {
            synchronized (MethodHandles.class) {
                if (zgesvHandle == null) {
                    zgesvHandle = AccelerateLoader.downcall("zgesv_", ZGESV_DESC);
                }
            }
        }
        return zgesvHandle;
    }

    /**
     * Solve complex linear system A*X = B
     */
    public static void callZgesv(MemorySegment n, MemorySegment nrhs,
                                 MemorySegment a, MemorySegment lda, MemorySegment ipiv,
                                 MemorySegment b, MemorySegment ldb,
                                 MemorySegment info) throws Throwable {
        zgesv().invokeExact(n, nrhs, a, lda, ipiv, b, ldb, info);
    }

    // ========== zgels_ ==========
    // void zgels_(char* TRANS, int* M, int* N, int* NRHS, doublecomplex* A, int* LDA,
    //             doublecomplex* B, int* LDB, doublecomplex* WORK, int* LWORK, int* INFO)
    // Least squares solver (complex)

    private static volatile MethodHandle zgelsHandle;

    private static final FunctionDescriptor ZGELS_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,        // TRANS: char* ('N'=no transpose, 'C'=conjugate transpose)
        ValueLayout.ADDRESS,        // M: int*
        ValueLayout.ADDRESS,        // N: int*
        ValueLayout.ADDRESS,        // NRHS: int*
        ValueLayout.ADDRESS,        // A: doublecomplex*
        ValueLayout.ADDRESS,        // LDA: int*
        ValueLayout.ADDRESS,        // B: doublecomplex*
        ValueLayout.ADDRESS,        // LDB: int*
        ValueLayout.ADDRESS,        // WORK: doublecomplex*
        ValueLayout.ADDRESS,        // LWORK: int*
        ValueLayout.ADDRESS         // INFO: int*
    );

    public static MethodHandle zgels() {
        if (zgelsHandle == null) {
            synchronized (MethodHandles.class) {
                if (zgelsHandle == null) {
                    zgelsHandle = AccelerateLoader.downcall("zgels_", ZGELS_DESC);
                }
            }
        }
        return zgelsHandle;
    }

    /**
     * Solve overdetermined or underdetermined complex linear systems
     */
    public static void callZgels(MemorySegment trans, MemorySegment m, MemorySegment n,
                                 MemorySegment nrhs, MemorySegment a, MemorySegment lda,
                                 MemorySegment b, MemorySegment ldb,
                                 MemorySegment work, MemorySegment lwork,
                                 MemorySegment info) throws Throwable {
        zgels().invokeExact(trans, m, n, nrhs, a, lda, b, ldb, work, lwork, info);
    }

    // ========== zgetri_ ==========
    // void zgetri_(int* N, doublecomplex* A, int* LDA, int* IPIV,
    //              doublecomplex* WORK, int* LWORK, int* INFO)
    // Matrix inverse (complex)

    private static volatile MethodHandle zgetriHandle;

    private static final FunctionDescriptor ZGETRI_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,        // N: int*
        ValueLayout.ADDRESS,        // A: doublecomplex*
        ValueLayout.ADDRESS,        // LDA: int*
        ValueLayout.ADDRESS,        // IPIV: int*
        ValueLayout.ADDRESS,        // WORK: doublecomplex*
        ValueLayout.ADDRESS,        // LWORK: int*
        ValueLayout.ADDRESS         // INFO: int*
    );

    public static MethodHandle zgetri() {
        if (zgetriHandle == null) {
            synchronized (MethodHandles.class) {
                if (zgetriHandle == null) {
                    zgetriHandle = AccelerateLoader.downcall("zgetri_", ZGETRI_DESC);
                }
            }
        }
        return zgetriHandle;
    }

    /**
     * Compute complex matrix inverse using LU factorization
     */
    public static void callZgetri(MemorySegment n, MemorySegment a, MemorySegment lda,
                                  MemorySegment ipiv, MemorySegment work, MemorySegment lwork,
                                  MemorySegment info) throws Throwable {
        zgetri().invokeExact(n, a, lda, ipiv, work, lwork, info);
    }

    // Private constructor to prevent instantiation
    private MethodHandles() {
        throw new AssertionError("MethodHandles is a utility class and should not be instantiated");
    }
}
