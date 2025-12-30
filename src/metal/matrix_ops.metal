//
// matrix_ops.metal
// Metal shader library for element-wise matrix operations
//
// Part of the metalmatrix project - Phase 5.3.1
// Custom kernels for operations not provided by MPS
//
// NOTE: Metal Shading Language does not support 64-bit double precision.
// Only 32-bit float and 16-bit half precision are available.
// For applications requiring double precision, consider using CPU-based
// computation with BLAS/LAPACK or splitting operations.
//

#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Float (32-bit) Precision Kernels
// ============================================================================

/// Element-wise addition: C = A + B
kernel void matrix_add(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    uint id [[thread_position_in_grid]])
{
    C[id] = A[id] + B[id];
}

/// Element-wise subtraction: C = A - B
kernel void matrix_sub(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    uint id [[thread_position_in_grid]])
{
    C[id] = A[id] - B[id];
}

/// Element-wise multiplication: C = A * B (Hadamard product)
kernel void matrix_mul_elementwise(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    uint id [[thread_position_in_grid]])
{
    C[id] = A[id] * B[id];
}

/// Element-wise division: C = A / B
kernel void matrix_div(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    uint id [[thread_position_in_grid]])
{
    C[id] = A[id] / B[id];
}

/// Scalar multiplication: B = alpha * A
kernel void matrix_scale(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant float& alpha [[buffer(2)]],
    uint id [[thread_position_in_grid]])
{
    B[id] = alpha * A[id];
}

/// Scalar addition: B = A + alpha
kernel void matrix_add_scalar(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant float& alpha [[buffer(2)]],
    uint id [[thread_position_in_grid]])
{
    B[id] = A[id] + alpha;
}

/// Negate: B = -A
kernel void matrix_negate(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    uint id [[thread_position_in_grid]])
{
    B[id] = -A[id];
}

/// Absolute value: B = |A|
kernel void matrix_abs(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    uint id [[thread_position_in_grid]])
{
    B[id] = abs(A[id]);
}

/// Square root: B = sqrt(A)
kernel void matrix_sqrt(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    uint id [[thread_position_in_grid]])
{
    B[id] = sqrt(A[id]);
}

/// Exponential: B = exp(A)
kernel void matrix_exp(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    uint id [[thread_position_in_grid]])
{
    B[id] = exp(A[id]);
}

/// Natural log: B = ln(A)
kernel void matrix_log(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    uint id [[thread_position_in_grid]])
{
    B[id] = log(A[id]);
}

/// Power: C = A^B (element-wise)
kernel void matrix_pow(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    uint id [[thread_position_in_grid]])
{
    C[id] = pow(A[id], B[id]);
}

/// Clamp: B = clamp(A, min, max)
kernel void matrix_clamp(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant float& min_val [[buffer(2)]],
    constant float& max_val [[buffer(3)]],
    uint id [[thread_position_in_grid]])
{
    B[id] = clamp(A[id], min_val, max_val);
}

// ============================================================================
// Half (16-bit) Precision Kernels
// Metal supports half precision for improved performance and reduced memory
// ============================================================================

/// Element-wise addition: C = A + B (half precision)
kernel void matrix_add_half(
    device const half* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device half* C [[buffer(2)]],
    uint id [[thread_position_in_grid]])
{
    C[id] = A[id] + B[id];
}

/// Element-wise subtraction: C = A - B (half precision)
kernel void matrix_sub_half(
    device const half* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device half* C [[buffer(2)]],
    uint id [[thread_position_in_grid]])
{
    C[id] = A[id] - B[id];
}

/// Element-wise multiplication: C = A * B (Hadamard product, half precision)
kernel void matrix_mul_elementwise_half(
    device const half* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device half* C [[buffer(2)]],
    uint id [[thread_position_in_grid]])
{
    C[id] = A[id] * B[id];
}

/// Element-wise division: C = A / B (half precision)
kernel void matrix_div_half(
    device const half* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device half* C [[buffer(2)]],
    uint id [[thread_position_in_grid]])
{
    C[id] = A[id] / B[id];
}

/// Scalar multiplication: B = alpha * A (half precision)
kernel void matrix_scale_half(
    device const half* A [[buffer(0)]],
    device half* B [[buffer(1)]],
    constant half& alpha [[buffer(2)]],
    uint id [[thread_position_in_grid]])
{
    B[id] = alpha * A[id];
}

/// Scalar addition: B = A + alpha (half precision)
kernel void matrix_add_scalar_half(
    device const half* A [[buffer(0)]],
    device half* B [[buffer(1)]],
    constant half& alpha [[buffer(2)]],
    uint id [[thread_position_in_grid]])
{
    B[id] = A[id] + alpha;
}

/// Negate: B = -A (half precision)
kernel void matrix_negate_half(
    device const half* A [[buffer(0)]],
    device half* B [[buffer(1)]],
    uint id [[thread_position_in_grid]])
{
    B[id] = -A[id];
}

/// Absolute value: B = |A| (half precision)
kernel void matrix_abs_half(
    device const half* A [[buffer(0)]],
    device half* B [[buffer(1)]],
    uint id [[thread_position_in_grid]])
{
    B[id] = abs(A[id]);
}

/// Square root: B = sqrt(A) (half precision)
kernel void matrix_sqrt_half(
    device const half* A [[buffer(0)]],
    device half* B [[buffer(1)]],
    uint id [[thread_position_in_grid]])
{
    B[id] = sqrt(A[id]);
}

/// Exponential: B = exp(A) (half precision)
kernel void matrix_exp_half(
    device const half* A [[buffer(0)]],
    device half* B [[buffer(1)]],
    uint id [[thread_position_in_grid]])
{
    B[id] = exp(A[id]);
}

/// Natural log: B = ln(A) (half precision)
kernel void matrix_log_half(
    device const half* A [[buffer(0)]],
    device half* B [[buffer(1)]],
    uint id [[thread_position_in_grid]])
{
    B[id] = log(A[id]);
}

/// Power: C = A^B (element-wise, half precision)
kernel void matrix_pow_half(
    device const half* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device half* C [[buffer(2)]],
    uint id [[thread_position_in_grid]])
{
    C[id] = pow(A[id], B[id]);
}

/// Clamp: B = clamp(A, min, max) (half precision)
kernel void matrix_clamp_half(
    device const half* A [[buffer(0)]],
    device half* B [[buffer(1)]],
    constant half& min_val [[buffer(2)]],
    constant half& max_val [[buffer(3)]],
    uint id [[thread_position_in_grid]])
{
    B[id] = clamp(A[id], min_val, max_val);
}
