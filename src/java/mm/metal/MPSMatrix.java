package mm.metal;

import java.lang.foreign.*;
import java.lang.invoke.MethodHandle;
import java.nio.charset.StandardCharsets;
import java.util.Optional;

/**
 * FFM bindings for Metal Performance Shaders (MPS) matrix types.
 *
 * MPS provides optimized GPU-accelerated linear algebra operations.
 * This class provides bindings for:
 * - MPSMatrixDescriptor: Describes matrix dimensions and layout
 * - MPSMatrix: GPU matrix backed by MTLBuffer
 * - MPSVectorDescriptor: Describes vector dimensions
 * - MPSVector: GPU vector backed by MTLBuffer
 *
 * Memory Layout Notes:
 * - MPS uses row-major storage (unlike BLAS column-major)
 * - rowBytes must be aligned (typically 256 bytes for best performance)
 *
 * Thread Safety: Uses lazy initialization with double-checked locking
 * for thread-safe singleton handles.
 */
public class MPSMatrix {

    // ========== MPSDataType Constants ==========
    // These match Apple's MPSDataType enum values

    /** 32-bit floating point (float) */
    public static final int MPSDataTypeFloat32 = 0x10000000 | 32;  // 268435488

    /** 16-bit floating point (half) */
    public static final int MPSDataTypeFloat16 = 0x10000000 | 16;  // 268435472

    /** 32-bit signed integer */
    public static final int MPSDataTypeInt32 = 0x20000000 | 32;    // 536870944

    /** 16-bit signed integer */
    public static final int MPSDataTypeInt16 = 0x20000000 | 16;    // 536870928

    /** 8-bit signed integer */
    public static final int MPSDataTypeInt8 = 0x20000000 | 8;      // 536870920

    /** 32-bit unsigned integer */
    public static final int MPSDataTypeUInt32 = 0x40000000 | 32;   // 1073741856

    /** 16-bit unsigned integer */
    public static final int MPSDataTypeUInt16 = 0x40000000 | 16;   // 1073741840

    /** 8-bit unsigned integer */
    public static final int MPSDataTypeUInt8 = 0x40000000 | 8;     // 1073741832

    // ========== Framework Loader ==========

    private static volatile SymbolLookup mpsLookup;

    /**
     * Get symbol lookup for Metal Performance Shaders framework.
     */
    public static SymbolLookup mpsFramework() {
        if (mpsLookup == null) {
            synchronized (MPSMatrix.class) {
                if (mpsLookup == null) {
                    try {
                        mpsLookup = SymbolLookup.libraryLookup(
                            "/System/Library/Frameworks/MetalPerformanceShaders.framework/MetalPerformanceShaders",
                            Arena.global()
                        );
                    } catch (Exception e) {
                        // Fall back to default lookup
                        mpsLookup = MetalDevice.linker().defaultLookup();
                    }
                }
            }
        }
        return mpsLookup;
    }

    /**
     * Combined lookup that searches MPS framework, Metal, and Obj-C runtime.
     */
    public static SymbolLookup combined() {
        return name -> {
            Optional<MemorySegment> result = mpsFramework().find(name);
            if (result.isPresent()) {
                return result;
            }
            return MetalDevice.combined().find(name);
        };
    }

    // ========== Objective-C Class Handles ==========

    private static volatile MethodHandle objcGetClassHandle;
    private static final FunctionDescriptor OBJC_GET_CLASS_DESC = FunctionDescriptor.of(
        ValueLayout.ADDRESS,    // return: Class
        ValueLayout.ADDRESS     // name: const char*
    );

    /**
     * Get handle for objc_getClass.
     */
    public static MethodHandle objcGetClass() {
        if (objcGetClassHandle == null) {
            synchronized (MPSMatrix.class) {
                if (objcGetClassHandle == null) {
                    MemorySegment addr = MetalDevice.objcRuntime().find("objc_getClass")
                        .orElseThrow(() -> new RuntimeException("objc_getClass not found"));
                    objcGetClassHandle = MetalDevice.linker().downcallHandle(addr, OBJC_GET_CLASS_DESC);
                }
            }
        }
        return objcGetClassHandle;
    }

    // ========== Cached Classes ==========

    private static volatile MemorySegment mpsMatrixDescriptorClass;
    private static volatile MemorySegment mpsMatrixClass;
    private static volatile MemorySegment mpsVectorDescriptorClass;
    private static volatile MemorySegment mpsVectorClass;

    /**
     * Get the MPSMatrixDescriptor class.
     */
    public static MemorySegment getMPSMatrixDescriptorClass() throws Throwable {
        if (mpsMatrixDescriptorClass == null) {
            synchronized (MPSMatrix.class) {
                if (mpsMatrixDescriptorClass == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("MPSMatrixDescriptor", StandardCharsets.UTF_8);
                        mpsMatrixDescriptorClass = (MemorySegment) objcGetClass().invokeExact(nameStr);
                    }
                }
            }
        }
        return mpsMatrixDescriptorClass;
    }

    /**
     * Get the MPSMatrix class.
     */
    public static MemorySegment getMPSMatrixClass() throws Throwable {
        if (mpsMatrixClass == null) {
            synchronized (MPSMatrix.class) {
                if (mpsMatrixClass == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("MPSMatrix", StandardCharsets.UTF_8);
                        mpsMatrixClass = (MemorySegment) objcGetClass().invokeExact(nameStr);
                    }
                }
            }
        }
        return mpsMatrixClass;
    }

    /**
     * Get the MPSVectorDescriptor class.
     */
    public static MemorySegment getMPSVectorDescriptorClass() throws Throwable {
        if (mpsVectorDescriptorClass == null) {
            synchronized (MPSMatrix.class) {
                if (mpsVectorDescriptorClass == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("MPSVectorDescriptor", StandardCharsets.UTF_8);
                        mpsVectorDescriptorClass = (MemorySegment) objcGetClass().invokeExact(nameStr);
                    }
                }
            }
        }
        return mpsVectorDescriptorClass;
    }

    /**
     * Get the MPSVector class.
     */
    public static MemorySegment getMPSVectorClass() throws Throwable {
        if (mpsVectorClass == null) {
            synchronized (MPSMatrix.class) {
                if (mpsVectorClass == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("MPSVector", StandardCharsets.UTF_8);
                        mpsVectorClass = (MemorySegment) objcGetClass().invokeExact(nameStr);
                    }
                }
            }
        }
        return mpsVectorClass;
    }

    // ========== Cached Selectors ==========

    private static volatile MemorySegment matrixDescriptorWithRowsSelector;
    private static volatile MemorySegment initWithBufferDescriptorSelector;
    private static volatile MemorySegment dataSelector;
    private static volatile MemorySegment rowsSelector;
    private static volatile MemorySegment columnsSelector;
    private static volatile MemorySegment rowBytesSelector;
    private static volatile MemorySegment vectorDescriptorWithLengthSelector;
    private static volatile MemorySegment initWithBufferDescriptorOffsetSelector;
    private static volatile MemorySegment allocSelector;

    /**
     * Get selector for "matrixDescriptorWithRows:columns:rowBytes:dataType:" class method.
     */
    public static MemorySegment matrixDescriptorWithRowsSelector() throws Throwable {
        if (matrixDescriptorWithRowsSelector == null) {
            synchronized (MPSMatrix.class) {
                if (matrixDescriptorWithRowsSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom(
                            "matrixDescriptorWithRows:columns:rowBytes:dataType:",
                            StandardCharsets.UTF_8);
                        matrixDescriptorWithRowsSelector = (MemorySegment) MetalDevice.selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return matrixDescriptorWithRowsSelector;
    }

    /**
     * Get selector for "initWithBuffer:descriptor:" instance method on MPSMatrix.
     */
    public static MemorySegment initWithBufferDescriptorSelector() throws Throwable {
        if (initWithBufferDescriptorSelector == null) {
            synchronized (MPSMatrix.class) {
                if (initWithBufferDescriptorSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom(
                            "initWithBuffer:descriptor:",
                            StandardCharsets.UTF_8);
                        initWithBufferDescriptorSelector = (MemorySegment) MetalDevice.selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return initWithBufferDescriptorSelector;
    }

    /**
     * Get selector for "data" property on MPSMatrix (returns underlying MTLBuffer).
     */
    public static MemorySegment dataSelector() throws Throwable {
        if (dataSelector == null) {
            synchronized (MPSMatrix.class) {
                if (dataSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("data", StandardCharsets.UTF_8);
                        dataSelector = (MemorySegment) MetalDevice.selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return dataSelector;
    }

    /**
     * Get selector for "rows" property on MPSMatrix.
     */
    public static MemorySegment rowsSelector() throws Throwable {
        if (rowsSelector == null) {
            synchronized (MPSMatrix.class) {
                if (rowsSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("rows", StandardCharsets.UTF_8);
                        rowsSelector = (MemorySegment) MetalDevice.selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return rowsSelector;
    }

    /**
     * Get selector for "columns" property on MPSMatrix.
     */
    public static MemorySegment columnsSelector() throws Throwable {
        if (columnsSelector == null) {
            synchronized (MPSMatrix.class) {
                if (columnsSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("columns", StandardCharsets.UTF_8);
                        columnsSelector = (MemorySegment) MetalDevice.selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return columnsSelector;
    }

    /**
     * Get selector for "rowBytes" property on MPSMatrix.
     */
    public static MemorySegment rowBytesSelector() throws Throwable {
        if (rowBytesSelector == null) {
            synchronized (MPSMatrix.class) {
                if (rowBytesSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("rowBytes", StandardCharsets.UTF_8);
                        rowBytesSelector = (MemorySegment) MetalDevice.selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return rowBytesSelector;
    }

    /**
     * Get selector for "vectorDescriptorWithLength:dataType:" class method.
     */
    public static MemorySegment vectorDescriptorWithLengthSelector() throws Throwable {
        if (vectorDescriptorWithLengthSelector == null) {
            synchronized (MPSMatrix.class) {
                if (vectorDescriptorWithLengthSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom(
                            "vectorDescriptorWithLength:dataType:",
                            StandardCharsets.UTF_8);
                        vectorDescriptorWithLengthSelector = (MemorySegment) MetalDevice.selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return vectorDescriptorWithLengthSelector;
    }

    /**
     * Get selector for "initWithBuffer:descriptor:" on MPSVector.
     * Note: MPSVector uses same selector name but different implementation.
     */
    public static MemorySegment initWithBufferDescriptorOffsetSelector() throws Throwable {
        if (initWithBufferDescriptorOffsetSelector == null) {
            synchronized (MPSMatrix.class) {
                if (initWithBufferDescriptorOffsetSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom(
                            "initWithBuffer:descriptor:",
                            StandardCharsets.UTF_8);
                        initWithBufferDescriptorOffsetSelector = (MemorySegment) MetalDevice.selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return initWithBufferDescriptorOffsetSelector;
    }

    /**
     * Get selector for "alloc" class method.
     */
    public static MemorySegment allocSelector() throws Throwable {
        if (allocSelector == null) {
            synchronized (MPSMatrix.class) {
                if (allocSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("alloc", StandardCharsets.UTF_8);
                        allocSelector = (MemorySegment) MetalDevice.selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return allocSelector;
    }

    // ========== Method Handle Variants ==========

    // Variant for matrixDescriptorWithRows:columns:rowBytes:dataType:
    // Class method: (Class, SEL, NSUInteger, NSUInteger, NSUInteger, MPSDataType) -> id
    private static volatile MethodHandle msgSendMatrixDescriptorHandle;
    private static final FunctionDescriptor MSG_SEND_MATRIX_DESCRIPTOR_DESC = FunctionDescriptor.of(
        ValueLayout.ADDRESS,    // return: MPSMatrixDescriptor*
        ValueLayout.ADDRESS,    // self: Class
        ValueLayout.ADDRESS,    // _cmd: SEL
        ValueLayout.JAVA_LONG,  // rows: NSUInteger
        ValueLayout.JAVA_LONG,  // columns: NSUInteger
        ValueLayout.JAVA_LONG,  // rowBytes: NSUInteger
        ValueLayout.JAVA_INT    // dataType: MPSDataType (32-bit enum)
    );

    /**
     * Get handle for objc_msgSend for matrix descriptor creation.
     */
    public static MethodHandle objcMsgSendMatrixDescriptor() {
        if (msgSendMatrixDescriptorHandle == null) {
            synchronized (MPSMatrix.class) {
                if (msgSendMatrixDescriptorHandle == null) {
                    MemorySegment addr = MetalDevice.objcRuntime().find("objc_msgSend")
                        .orElseThrow(() -> new RuntimeException("objc_msgSend not found"));
                    msgSendMatrixDescriptorHandle = MetalDevice.linker().downcallHandle(addr, MSG_SEND_MATRIX_DESCRIPTOR_DESC);
                }
            }
        }
        return msgSendMatrixDescriptorHandle;
    }

    // Variant for initWithBuffer:descriptor:
    // Instance method: (id, SEL, id<MTLBuffer>, MPSMatrixDescriptor*) -> id
    private static volatile MethodHandle msgSendInitWithBufferHandle;
    private static final FunctionDescriptor MSG_SEND_INIT_WITH_BUFFER_DESC = FunctionDescriptor.of(
        ValueLayout.ADDRESS,    // return: id (MPSMatrix*)
        ValueLayout.ADDRESS,    // self: id (allocated MPSMatrix)
        ValueLayout.ADDRESS,    // _cmd: SEL
        ValueLayout.ADDRESS,    // buffer: id<MTLBuffer>
        ValueLayout.ADDRESS     // descriptor: MPSMatrixDescriptor*
    );

    /**
     * Get handle for objc_msgSend for initWithBuffer:descriptor:.
     */
    public static MethodHandle objcMsgSendInitWithBuffer() {
        if (msgSendInitWithBufferHandle == null) {
            synchronized (MPSMatrix.class) {
                if (msgSendInitWithBufferHandle == null) {
                    MemorySegment addr = MetalDevice.objcRuntime().find("objc_msgSend")
                        .orElseThrow(() -> new RuntimeException("objc_msgSend not found"));
                    msgSendInitWithBufferHandle = MetalDevice.linker().downcallHandle(addr, MSG_SEND_INIT_WITH_BUFFER_DESC);
                }
            }
        }
        return msgSendInitWithBufferHandle;
    }

    // Variant for vectorDescriptorWithLength:dataType:
    // Class method: (Class, SEL, NSUInteger, MPSDataType) -> id
    private static volatile MethodHandle msgSendVectorDescriptorHandle;
    private static final FunctionDescriptor MSG_SEND_VECTOR_DESCRIPTOR_DESC = FunctionDescriptor.of(
        ValueLayout.ADDRESS,    // return: MPSVectorDescriptor*
        ValueLayout.ADDRESS,    // self: Class
        ValueLayout.ADDRESS,    // _cmd: SEL
        ValueLayout.JAVA_LONG,  // length: NSUInteger
        ValueLayout.JAVA_INT    // dataType: MPSDataType
    );

    /**
     * Get handle for objc_msgSend for vector descriptor creation.
     */
    public static MethodHandle objcMsgSendVectorDescriptor() {
        if (msgSendVectorDescriptorHandle == null) {
            synchronized (MPSMatrix.class) {
                if (msgSendVectorDescriptorHandle == null) {
                    MemorySegment addr = MetalDevice.objcRuntime().find("objc_msgSend")
                        .orElseThrow(() -> new RuntimeException("objc_msgSend not found"));
                    msgSendVectorDescriptorHandle = MetalDevice.linker().downcallHandle(addr, MSG_SEND_VECTOR_DESCRIPTOR_DESC);
                }
            }
        }
        return msgSendVectorDescriptorHandle;
    }

    // ========== Public API: Matrix Descriptor ==========

    /**
     * Create an MPS matrix descriptor.
     *
     * The descriptor defines the dimensions and memory layout of a matrix.
     *
     * @param rows Number of rows in the matrix
     * @param cols Number of columns in the matrix
     * @param rowBytes Number of bytes per row (must be >= cols * sizeof(dataType))
     *                 Should be 256-byte aligned for best performance
     * @param dataType The MPS data type (use MPSDataType* constants)
     * @return MemorySegment pointing to the MPSMatrixDescriptor
     * @throws Throwable if the native call fails
     */
    public static MemorySegment createMatrixDescriptor(long rows, long cols, long rowBytes, int dataType) throws Throwable {
        return (MemorySegment) objcMsgSendMatrixDescriptor().invokeExact(
            getMPSMatrixDescriptorClass(),
            matrixDescriptorWithRowsSelector(),
            rows,
            cols,
            rowBytes,
            dataType
        );
    }

    /**
     * Create an MPS matrix descriptor with auto-calculated rowBytes.
     *
     * rowBytes is calculated as cols * sizeof(dataType), aligned to 256 bytes.
     *
     * @param rows Number of rows in the matrix
     * @param cols Number of columns in the matrix
     * @param dataType The MPS data type (use MPSDataType* constants)
     * @return MemorySegment pointing to the MPSMatrixDescriptor
     * @throws Throwable if the native call fails
     */
    public static MemorySegment createMatrixDescriptor(long rows, long cols, int dataType) throws Throwable {
        long elementSize = getDataTypeSize(dataType);
        long rowBytes = alignTo256(cols * elementSize);
        return createMatrixDescriptor(rows, cols, rowBytes, dataType);
    }

    // ========== Public API: Matrix Creation ==========

    /**
     * Create an MPS matrix from a Metal buffer and descriptor.
     *
     * The buffer must be large enough to hold all matrix data:
     * buffer.length >= rows * rowBytes
     *
     * @param device The Metal device (not currently used, kept for API consistency)
     * @param buffer The MTLBuffer backing the matrix data
     * @param descriptor The MPSMatrixDescriptor defining the matrix layout
     * @return MemorySegment pointing to the MPSMatrix
     * @throws Throwable if the native call fails
     */
    public static MemorySegment createMatrix(MemorySegment device, MemorySegment buffer, MemorySegment descriptor) throws Throwable {
        // Allocate MPSMatrix instance
        MemorySegment allocated = (MemorySegment) MetalDevice.objcMsgSend().invokeExact(
            getMPSMatrixClass(),
            allocSelector()
        );

        // Initialize with buffer and descriptor
        return (MemorySegment) objcMsgSendInitWithBuffer().invokeExact(
            allocated,
            initWithBufferDescriptorSelector(),
            buffer,
            descriptor
        );
    }

    // ========== Public API: Matrix Accessors ==========

    /**
     * Get the underlying MTLBuffer from an MPS matrix.
     *
     * @param matrix The MPSMatrix
     * @return MemorySegment pointing to the MTLBuffer
     * @throws Throwable if the native call fails
     */
    public static MemorySegment getMatrixBuffer(MemorySegment matrix) throws Throwable {
        return (MemorySegment) MetalDevice.objcMsgSend().invokeExact(matrix, dataSelector());
    }

    /**
     * Get the number of rows in an MPS matrix.
     *
     * @param matrix The MPSMatrix
     * @return Number of rows
     * @throws Throwable if the native call fails
     */
    public static long getMatrixRows(MemorySegment matrix) throws Throwable {
        return (long) MetalDevice.objcMsgSendLong().invokeExact(matrix, rowsSelector());
    }

    /**
     * Get the number of columns in an MPS matrix.
     *
     * @param matrix The MPSMatrix
     * @return Number of columns
     * @throws Throwable if the native call fails
     */
    public static long getMatrixColumns(MemorySegment matrix) throws Throwable {
        return (long) MetalDevice.objcMsgSendLong().invokeExact(matrix, columnsSelector());
    }

    /**
     * Get the row stride in bytes of an MPS matrix.
     *
     * @param matrix The MPSMatrix
     * @return Number of bytes per row
     * @throws Throwable if the native call fails
     */
    public static long getMatrixRowBytes(MemorySegment matrix) throws Throwable {
        return (long) MetalDevice.objcMsgSendLong().invokeExact(matrix, rowBytesSelector());
    }

    // ========== Public API: Vector Descriptor ==========

    /**
     * Create an MPS vector descriptor.
     *
     * @param length Number of elements in the vector
     * @param dataType The MPS data type (use MPSDataType* constants)
     * @return MemorySegment pointing to the MPSVectorDescriptor
     * @throws Throwable if the native call fails
     */
    public static MemorySegment createVectorDescriptor(long length, int dataType) throws Throwable {
        return (MemorySegment) objcMsgSendVectorDescriptor().invokeExact(
            getMPSVectorDescriptorClass(),
            vectorDescriptorWithLengthSelector(),
            length,
            dataType
        );
    }

    // ========== Public API: Vector Creation ==========

    /**
     * Create an MPS vector from a Metal buffer and descriptor.
     *
     * @param device The Metal device (not currently used, kept for API consistency)
     * @param buffer The MTLBuffer backing the vector data
     * @param descriptor The MPSVectorDescriptor defining the vector layout
     * @return MemorySegment pointing to the MPSVector
     * @throws Throwable if the native call fails
     */
    public static MemorySegment createVector(MemorySegment device, MemorySegment buffer, MemorySegment descriptor) throws Throwable {
        // Allocate MPSVector instance
        MemorySegment allocated = (MemorySegment) MetalDevice.objcMsgSend().invokeExact(
            getMPSVectorClass(),
            allocSelector()
        );

        // Initialize with buffer and descriptor
        return (MemorySegment) objcMsgSendInitWithBuffer().invokeExact(
            allocated,
            initWithBufferDescriptorOffsetSelector(),
            buffer,
            descriptor
        );
    }

    // ========== Utility Methods ==========

    /**
     * Get the size in bytes of an MPS data type.
     *
     * @param dataType The MPS data type
     * @return Size in bytes
     */
    public static long getDataTypeSize(int dataType) {
        // Extract bit count from data type (lower bits)
        int bits = dataType & 0xFF;
        return bits / 8;
    }

    /**
     * Align a byte count to 256 bytes (optimal for MPS).
     *
     * @param bytes The byte count to align
     * @return Aligned byte count
     */
    public static long alignTo256(long bytes) {
        return ((bytes + 255) / 256) * 256;
    }

    /**
     * Calculate the minimum buffer size needed for an MPS matrix.
     *
     * @param rows Number of rows
     * @param cols Number of columns
     * @param dataType The MPS data type
     * @return Minimum buffer size in bytes
     */
    public static long calculateMatrixBufferSize(long rows, long cols, int dataType) {
        long elementSize = getDataTypeSize(dataType);
        long rowBytes = alignTo256(cols * elementSize);
        return rows * rowBytes;
    }


    // ========== MPSMatrixMultiplication Bindings ==========

    private static volatile MemorySegment mpsMatrixMultiplicationClass;

    /**
     * Get the MPSMatrixMultiplication class.
     */
    public static MemorySegment getMPSMatrixMultiplicationClass() throws Throwable {
        if (mpsMatrixMultiplicationClass == null) {
            synchronized (MPSMatrix.class) {
                if (mpsMatrixMultiplicationClass == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("MPSMatrixMultiplication", StandardCharsets.UTF_8);
                        mpsMatrixMultiplicationClass = (MemorySegment) objcGetClass().invokeExact(nameStr);
                    }
                }
            }
        }
        return mpsMatrixMultiplicationClass;
    }

    // Cached selectors for MPSMatrixMultiplication
    private static volatile MemorySegment initWithDeviceTransposeSelector;
    private static volatile MemorySegment encodeToCommandBufferSelector;

    /**
     * Get selector for "initWithDevice:transposeLeft:transposeRight:resultRows:resultColumns:interiorColumns:alpha:beta:"
     */
    public static MemorySegment initWithDeviceTransposeSelector() throws Throwable {
        if (initWithDeviceTransposeSelector == null) {
            synchronized (MPSMatrix.class) {
                if (initWithDeviceTransposeSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom(
                            "initWithDevice:transposeLeft:transposeRight:resultRows:resultColumns:interiorColumns:alpha:beta:",
                            StandardCharsets.UTF_8);
                        initWithDeviceTransposeSelector = (MemorySegment) MetalDevice.selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return initWithDeviceTransposeSelector;
    }

    /**
     * Get selector for "encodeToCommandBuffer:leftMatrix:rightMatrix:resultMatrix:"
     */
    public static MemorySegment encodeToCommandBufferSelector() throws Throwable {
        if (encodeToCommandBufferSelector == null) {
            synchronized (MPSMatrix.class) {
                if (encodeToCommandBufferSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom(
                            "encodeToCommandBuffer:leftMatrix:rightMatrix:resultMatrix:",
                            StandardCharsets.UTF_8);
                        encodeToCommandBufferSelector = (MemorySegment) MetalDevice.selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return encodeToCommandBufferSelector;
    }

    // Method handle for initWithDevice:transposeLeft:transposeRight:resultRows:resultColumns:interiorColumns:alpha:beta:
    // (id, SEL, id<MTLDevice>, BOOL, BOOL, NSUInteger, NSUInteger, NSUInteger, double, double) -> id
    private static volatile MethodHandle msgSendInitMatMulHandle;
    private static final FunctionDescriptor MSG_SEND_INIT_MAT_MUL_DESC = FunctionDescriptor.of(
        ValueLayout.ADDRESS,    // return: id (MPSMatrixMultiplication*)
        ValueLayout.ADDRESS,    // self: id (allocated MPSMatrixMultiplication)
        ValueLayout.ADDRESS,    // _cmd: SEL
        ValueLayout.ADDRESS,    // device: id<MTLDevice>
        ValueLayout.JAVA_BYTE,  // transposeLeft: BOOL (1 byte on arm64)
        ValueLayout.JAVA_BYTE,  // transposeRight: BOOL
        ValueLayout.JAVA_LONG,  // resultRows: NSUInteger
        ValueLayout.JAVA_LONG,  // resultColumns: NSUInteger
        ValueLayout.JAVA_LONG,  // interiorColumns: NSUInteger
        ValueLayout.JAVA_DOUBLE, // alpha: double
        ValueLayout.JAVA_DOUBLE  // beta: double
    );

    /**
     * Get handle for objc_msgSend for MPSMatrixMultiplication initialization.
     */
    public static MethodHandle objcMsgSendInitMatMul() {
        if (msgSendInitMatMulHandle == null) {
            synchronized (MPSMatrix.class) {
                if (msgSendInitMatMulHandle == null) {
                    MemorySegment addr = MetalDevice.objcRuntime().find("objc_msgSend")
                        .orElseThrow(() -> new RuntimeException("objc_msgSend not found"));
                    msgSendInitMatMulHandle = MetalDevice.linker().downcallHandle(addr, MSG_SEND_INIT_MAT_MUL_DESC);
                }
            }
        }
        return msgSendInitMatMulHandle;
    }

    // Method handle for encodeToCommandBuffer:leftMatrix:rightMatrix:resultMatrix:
    // void (id, SEL, id<MTLCommandBuffer>, MPSMatrix*, MPSMatrix*, MPSMatrix*)
    private static volatile MethodHandle msgSendEncodeMatMulHandle;
    private static final FunctionDescriptor MSG_SEND_ENCODE_MAT_MUL_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,    // self: id (MPSMatrixMultiplication*)
        ValueLayout.ADDRESS,    // _cmd: SEL
        ValueLayout.ADDRESS,    // commandBuffer: id<MTLCommandBuffer>
        ValueLayout.ADDRESS,    // leftMatrix: MPSMatrix*
        ValueLayout.ADDRESS,    // rightMatrix: MPSMatrix*
        ValueLayout.ADDRESS     // resultMatrix: MPSMatrix*
    );

    /**
     * Get handle for objc_msgSend for encoding matrix multiplication.
     */
    public static MethodHandle objcMsgSendEncodeMatMul() {
        if (msgSendEncodeMatMulHandle == null) {
            synchronized (MPSMatrix.class) {
                if (msgSendEncodeMatMulHandle == null) {
                    MemorySegment addr = MetalDevice.objcRuntime().find("objc_msgSend")
                        .orElseThrow(() -> new RuntimeException("objc_msgSend not found"));
                    msgSendEncodeMatMulHandle = MetalDevice.linker().downcallHandle(addr, MSG_SEND_ENCODE_MAT_MUL_DESC);
                }
            }
        }
        return msgSendEncodeMatMulHandle;
    }

    // ========== Public API: Matrix Multiplication ==========

    /**
     * Create an MPSMatrixMultiplication kernel.
     *
     * Performs: C = alpha * op(A) * op(B) + beta * C
     * where op(X) is X or X^T depending on transpose flags.
     *
     * @param device The Metal device
     * @param transposeLeft Whether to transpose the left matrix A
     * @param transposeRight Whether to transpose the right matrix B
     * @param resultRows Number of rows in the result matrix C (= rows of op(A))
     * @param resultColumns Number of columns in the result matrix C (= columns of op(B))
     * @param innerDimension Inner dimension K (= columns of op(A) = rows of op(B))
     * @param alpha Scalar multiplier for the product
     * @param beta Scalar multiplier for the existing C values
     * @return MemorySegment pointing to the MPSMatrixMultiplication kernel
     * @throws Throwable if the native call fails
     */
    public static MemorySegment createMatrixMultiplication(
            MemorySegment device,
            boolean transposeLeft,
            boolean transposeRight,
            long resultRows,
            long resultColumns,
            long innerDimension,
            double alpha,
            double beta) throws Throwable {

        // Allocate MPSMatrixMultiplication instance
        MemorySegment allocated = (MemorySegment) MetalDevice.objcMsgSend().invokeExact(
            getMPSMatrixMultiplicationClass(),
            allocSelector()
        );

        // Initialize with parameters
        byte transLeft = transposeLeft ? (byte) 1 : (byte) 0;
        byte transRight = transposeRight ? (byte) 1 : (byte) 0;

        return (MemorySegment) objcMsgSendInitMatMul().invokeExact(
            allocated,
            initWithDeviceTransposeSelector(),
            device,
            transLeft,
            transRight,
            resultRows,
            resultColumns,
            innerDimension,
            alpha,
            beta
        );
    }

    /**
     * Encode a matrix multiplication operation to a command buffer.
     *
     * The multiplication computes: C = alpha * op(A) * op(B) + beta * C
     * using the parameters specified when the kernel was created.
     *
     * @param kernel The MPSMatrixMultiplication kernel
     * @param commandBuffer The command buffer to encode into
     * @param leftMatrix The left input matrix A
     * @param rightMatrix The right input matrix B
     * @param resultMatrix The result matrix C (also used as accumulator if beta != 0)
     * @throws Throwable if the native call fails
     */
    public static void encodeMatrixMultiplication(
            MemorySegment kernel,
            MemorySegment commandBuffer,
            MemorySegment leftMatrix,
            MemorySegment rightMatrix,
            MemorySegment resultMatrix) throws Throwable {

        objcMsgSendEncodeMatMul().invokeExact(
            kernel,
            encodeToCommandBufferSelector(),
            commandBuffer,
            leftMatrix,
            rightMatrix,
            resultMatrix
        );
    }


    // ========== MPSMatrixVectorMultiplication Bindings ==========

    private static volatile MemorySegment mpsMatrixVectorMultiplicationClass;

    /**
     * Get the MPSMatrixVectorMultiplication class.
     */
    public static MemorySegment getMPSMatrixVectorMultiplicationClass() throws Throwable {
        if (mpsMatrixVectorMultiplicationClass == null) {
            synchronized (MPSMatrix.class) {
                if (mpsMatrixVectorMultiplicationClass == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("MPSMatrixVectorMultiplication", StandardCharsets.UTF_8);
                        mpsMatrixVectorMultiplicationClass = (MemorySegment) objcGetClass().invokeExact(nameStr);
                    }
                }
            }
        }
        return mpsMatrixVectorMultiplicationClass;
    }

    // Cached selectors for MPSMatrixVectorMultiplication
    private static volatile MemorySegment initMatVecMulSelector;
    private static volatile MemorySegment encodeMatVecMulSelector;

    /**
     * Get selector for "initWithDevice:transpose:rows:columns:alpha:beta:"
     */
    public static MemorySegment initMatVecMulSelector() throws Throwable {
        if (initMatVecMulSelector == null) {
            synchronized (MPSMatrix.class) {
                if (initMatVecMulSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom(
                            "initWithDevice:transpose:rows:columns:alpha:beta:",
                            StandardCharsets.UTF_8);
                        initMatVecMulSelector = (MemorySegment) MetalDevice.selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return initMatVecMulSelector;
    }

    /**
     * Get selector for "encodeToCommandBuffer:inputMatrix:inputVector:resultVector:"
     */
    public static MemorySegment encodeMatVecMulSelector() throws Throwable {
        if (encodeMatVecMulSelector == null) {
            synchronized (MPSMatrix.class) {
                if (encodeMatVecMulSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom(
                            "encodeToCommandBuffer:inputMatrix:inputVector:resultVector:",
                            StandardCharsets.UTF_8);
                        encodeMatVecMulSelector = (MemorySegment) MetalDevice.selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return encodeMatVecMulSelector;
    }

    // Method handle for initWithDevice:transpose:rows:columns:alpha:beta:
    // (id, SEL, id<MTLDevice>, BOOL, NSUInteger, NSUInteger, double, double) -> id
    private static volatile MethodHandle msgSendInitMatVecMulHandle;
    private static final FunctionDescriptor MSG_SEND_INIT_MAT_VEC_MUL_DESC = FunctionDescriptor.of(
        ValueLayout.ADDRESS,    // return: id (MPSMatrixVectorMultiplication*)
        ValueLayout.ADDRESS,    // self: id (allocated)
        ValueLayout.ADDRESS,    // _cmd: SEL
        ValueLayout.ADDRESS,    // device: id<MTLDevice>
        ValueLayout.JAVA_BYTE,  // transpose: BOOL (1 byte on arm64)
        ValueLayout.JAVA_LONG,  // rows: NSUInteger
        ValueLayout.JAVA_LONG,  // columns: NSUInteger
        ValueLayout.JAVA_DOUBLE, // alpha: double
        ValueLayout.JAVA_DOUBLE  // beta: double
    );

    /**
     * Get handle for objc_msgSend for MPSMatrixVectorMultiplication initialization.
     */
    public static MethodHandle objcMsgSendInitMatVecMul() {
        if (msgSendInitMatVecMulHandle == null) {
            synchronized (MPSMatrix.class) {
                if (msgSendInitMatVecMulHandle == null) {
                    MemorySegment addr = MetalDevice.objcRuntime().find("objc_msgSend")
                        .orElseThrow(() -> new RuntimeException("objc_msgSend not found"));
                    msgSendInitMatVecMulHandle = MetalDevice.linker().downcallHandle(addr, MSG_SEND_INIT_MAT_VEC_MUL_DESC);
                }
            }
        }
        return msgSendInitMatVecMulHandle;
    }

    // Method handle for encodeToCommandBuffer:inputMatrix:inputVector:resultVector:
    // void (id, SEL, id<MTLCommandBuffer>, MPSMatrix*, MPSVector*, MPSVector*)
    private static volatile MethodHandle msgSendEncodeMatVecMulHandle;
    private static final FunctionDescriptor MSG_SEND_ENCODE_MAT_VEC_MUL_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,    // self: id (MPSMatrixVectorMultiplication*)
        ValueLayout.ADDRESS,    // _cmd: SEL
        ValueLayout.ADDRESS,    // commandBuffer: id<MTLCommandBuffer>
        ValueLayout.ADDRESS,    // inputMatrix: MPSMatrix*
        ValueLayout.ADDRESS,    // inputVector: MPSVector*
        ValueLayout.ADDRESS     // resultVector: MPSVector*
    );

    /**
     * Get handle for objc_msgSend for encoding matrix-vector multiplication.
     */
    public static MethodHandle objcMsgSendEncodeMatVecMul() {
        if (msgSendEncodeMatVecMulHandle == null) {
            synchronized (MPSMatrix.class) {
                if (msgSendEncodeMatVecMulHandle == null) {
                    MemorySegment addr = MetalDevice.objcRuntime().find("objc_msgSend")
                        .orElseThrow(() -> new RuntimeException("objc_msgSend not found"));
                    msgSendEncodeMatVecMulHandle = MetalDevice.linker().downcallHandle(addr, MSG_SEND_ENCODE_MAT_VEC_MUL_DESC);
                }
            }
        }
        return msgSendEncodeMatVecMulHandle;
    }

    // ========== Public API: Matrix-Vector Multiplication ==========

    /**
     * Create an MPSMatrixVectorMultiplication kernel.
     *
     * Performs: y = alpha * op(A) * x + beta * y
     * where op(A) is A or A^T depending on transpose flag.
     *
     * @param device The Metal device
     * @param transpose Whether to transpose the matrix A
     * @param rows Number of rows in the matrix A
     * @param columns Number of columns in the matrix A
     * @param alpha Scalar multiplier for the product
     * @param beta Scalar multiplier for the existing y values
     * @return MemorySegment pointing to the MPSMatrixVectorMultiplication kernel
     * @throws Throwable if the native call fails
     */
    public static MemorySegment createMatrixVectorMultiplication(
            MemorySegment device,
            boolean transpose,
            long rows,
            long columns,
            double alpha,
            double beta) throws Throwable {

        // Allocate MPSMatrixVectorMultiplication instance
        MemorySegment allocated = (MemorySegment) MetalDevice.objcMsgSend().invokeExact(
            getMPSMatrixVectorMultiplicationClass(),
            allocSelector()
        );

        // Initialize with parameters
        byte trans = transpose ? (byte) 1 : (byte) 0;

        return (MemorySegment) objcMsgSendInitMatVecMul().invokeExact(
            allocated,
            initMatVecMulSelector(),
            device,
            trans,
            rows,
            columns,
            alpha,
            beta
        );
    }

    /**
     * Encode a matrix-vector multiplication operation to a command buffer.
     *
     * The multiplication computes: y = alpha * op(A) * x + beta * y
     * using the parameters specified when the kernel was created.
     *
     * @param kernel The MPSMatrixVectorMultiplication kernel
     * @param commandBuffer The command buffer to encode into
     * @param matrix The input matrix A
     * @param inputVector The input vector x
     * @param resultVector The result vector y (also used as accumulator if beta != 0)
     * @throws Throwable if the native call fails
     */
    public static void encodeMatrixVectorMultiplication(
            MemorySegment kernel,
            MemorySegment commandBuffer,
            MemorySegment matrix,
            MemorySegment inputVector,
            MemorySegment resultVector) throws Throwable {

        objcMsgSendEncodeMatVecMul().invokeExact(
            kernel,
            encodeMatVecMulSelector(),
            commandBuffer,
            matrix,
            inputVector,
            resultVector
        );
    }

    // ========== MPSMatrixSoftMax Bindings ==========

    private static volatile MemorySegment mpsMatrixSoftMaxClass;

    /**
     * Get the MPSMatrixSoftMax class.
     */
    public static MemorySegment getMPSMatrixSoftMaxClass() throws Throwable {
        if (mpsMatrixSoftMaxClass == null) {
            synchronized (MPSMatrix.class) {
                if (mpsMatrixSoftMaxClass == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("MPSMatrixSoftMax", StandardCharsets.UTF_8);
                        mpsMatrixSoftMaxClass = (MemorySegment) objcGetClass().invokeExact(nameStr);
                    }
                }
            }
        }
        return mpsMatrixSoftMaxClass;
    }

    // Cached selectors for MPSMatrixSoftMax
    private static volatile MemorySegment initWithDeviceSelector;
    private static volatile MemorySegment encodeSoftMaxSelector;

    /**
     * Get selector for "initWithDevice:"
     */
    public static MemorySegment initWithDeviceSelector() throws Throwable {
        if (initWithDeviceSelector == null) {
            synchronized (MPSMatrix.class) {
                if (initWithDeviceSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom(
                            "initWithDevice:",
                            StandardCharsets.UTF_8);
                        initWithDeviceSelector = (MemorySegment) MetalDevice.selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return initWithDeviceSelector;
    }

    /**
     * Get selector for "encodeToCommandBuffer:inputMatrix:resultMatrix:"
     */
    public static MemorySegment encodeSoftMaxSelector() throws Throwable {
        if (encodeSoftMaxSelector == null) {
            synchronized (MPSMatrix.class) {
                if (encodeSoftMaxSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom(
                            "encodeToCommandBuffer:inputMatrix:resultMatrix:",
                            StandardCharsets.UTF_8);
                        encodeSoftMaxSelector = (MemorySegment) MetalDevice.selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return encodeSoftMaxSelector;
    }

    // Method handle for initWithDevice:
    // (id, SEL, id<MTLDevice>) -> id
    private static volatile MethodHandle msgSendInitWithDeviceHandle;
    private static final FunctionDescriptor MSG_SEND_INIT_WITH_DEVICE_DESC = FunctionDescriptor.of(
        ValueLayout.ADDRESS,    // return: id
        ValueLayout.ADDRESS,    // self: id (allocated)
        ValueLayout.ADDRESS,    // _cmd: SEL
        ValueLayout.ADDRESS     // device: id<MTLDevice>
    );

    /**
     * Get handle for objc_msgSend for initWithDevice: pattern.
     */
    public static MethodHandle objcMsgSendInitWithDevice() {
        if (msgSendInitWithDeviceHandle == null) {
            synchronized (MPSMatrix.class) {
                if (msgSendInitWithDeviceHandle == null) {
                    MemorySegment addr = MetalDevice.objcRuntime().find("objc_msgSend")
                        .orElseThrow(() -> new RuntimeException("objc_msgSend not found"));
                    msgSendInitWithDeviceHandle = MetalDevice.linker().downcallHandle(addr, MSG_SEND_INIT_WITH_DEVICE_DESC);
                }
            }
        }
        return msgSendInitWithDeviceHandle;
    }

    // Method handle for encodeToCommandBuffer:inputMatrix:resultMatrix:
    // void (id, SEL, id<MTLCommandBuffer>, MPSMatrix*, MPSMatrix*)
    private static volatile MethodHandle msgSendEncodeSoftMaxHandle;
    private static final FunctionDescriptor MSG_SEND_ENCODE_SOFT_MAX_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,    // self: id (MPSMatrixSoftMax*)
        ValueLayout.ADDRESS,    // _cmd: SEL
        ValueLayout.ADDRESS,    // commandBuffer: id<MTLCommandBuffer>
        ValueLayout.ADDRESS,    // inputMatrix: MPSMatrix*
        ValueLayout.ADDRESS     // resultMatrix: MPSMatrix*
    );

    /**
     * Get handle for objc_msgSend for encoding softmax.
     */
    public static MethodHandle objcMsgSendEncodeSoftMax() {
        if (msgSendEncodeSoftMaxHandle == null) {
            synchronized (MPSMatrix.class) {
                if (msgSendEncodeSoftMaxHandle == null) {
                    MemorySegment addr = MetalDevice.objcRuntime().find("objc_msgSend")
                        .orElseThrow(() -> new RuntimeException("objc_msgSend not found"));
                    msgSendEncodeSoftMaxHandle = MetalDevice.linker().downcallHandle(addr, MSG_SEND_ENCODE_SOFT_MAX_DESC);
                }
            }
        }
        return msgSendEncodeSoftMaxHandle;
    }

    // ========== Public API: SoftMax ==========

    /**
     * Create an MPSMatrixSoftMax kernel for row-wise softmax.
     *
     * Computes softmax(x_i) = exp(x_i) / sum(exp(x_j)) for each row.
     *
     * @param device The Metal device
     * @return MemorySegment pointing to the MPSMatrixSoftMax kernel
     * @throws Throwable if the native call fails
     */
    public static MemorySegment createSoftMax(MemorySegment device) throws Throwable {
        // Allocate MPSMatrixSoftMax instance
        MemorySegment allocated = (MemorySegment) MetalDevice.objcMsgSend().invokeExact(
            getMPSMatrixSoftMaxClass(),
            allocSelector()
        );

        // Initialize with device
        return (MemorySegment) objcMsgSendInitWithDevice().invokeExact(
            allocated,
            initWithDeviceSelector(),
            device
        );
    }

    /**
     * Encode a softmax operation to a command buffer.
     *
     * Computes row-wise softmax on the input matrix.
     *
     * @param kernel The MPSMatrixSoftMax kernel
     * @param commandBuffer The command buffer to encode into
     * @param inputMatrix The input matrix
     * @param resultMatrix The result matrix
     * @throws Throwable if the native call fails
     */
    public static void encodeSoftMax(
            MemorySegment kernel,
            MemorySegment commandBuffer,
            MemorySegment inputMatrix,
            MemorySegment resultMatrix) throws Throwable {

        objcMsgSendEncodeSoftMax().invokeExact(
            kernel,
            encodeSoftMaxSelector(),
            commandBuffer,
            inputMatrix,
            resultMatrix
        );
    }

    // ========== MPSMatrixFindTopK Bindings ==========

    private static volatile MemorySegment mpsMatrixFindTopKClass;

    /**
     * Get the MPSMatrixFindTopK class.
     */
    public static MemorySegment getMPSMatrixFindTopKClass() throws Throwable {
        if (mpsMatrixFindTopKClass == null) {
            synchronized (MPSMatrix.class) {
                if (mpsMatrixFindTopKClass == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("MPSMatrixFindTopK", StandardCharsets.UTF_8);
                        mpsMatrixFindTopKClass = (MemorySegment) objcGetClass().invokeExact(nameStr);
                    }
                }
            }
        }
        return mpsMatrixFindTopKClass;
    }

    // Cached selectors for MPSMatrixFindTopK
    private static volatile MemorySegment initWithDeviceTopKSelector;
    private static volatile MemorySegment encodeTopKSelector;

    /**
     * Get selector for "initWithDevice:numberOfTopKValues:"
     */
    public static MemorySegment initWithDeviceTopKSelector() throws Throwable {
        if (initWithDeviceTopKSelector == null) {
            synchronized (MPSMatrix.class) {
                if (initWithDeviceTopKSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom(
                            "initWithDevice:numberOfTopKValues:",
                            StandardCharsets.UTF_8);
                        initWithDeviceTopKSelector = (MemorySegment) MetalDevice.selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return initWithDeviceTopKSelector;
    }

    /**
     * Get selector for "encodeToCommandBuffer:inputMatrix:resultIndexMatrix:resultValueMatrix:"
     */
    public static MemorySegment encodeTopKSelector() throws Throwable {
        if (encodeTopKSelector == null) {
            synchronized (MPSMatrix.class) {
                if (encodeTopKSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom(
                            "encodeToCommandBuffer:inputMatrix:resultIndexMatrix:resultValueMatrix:",
                            StandardCharsets.UTF_8);
                        encodeTopKSelector = (MemorySegment) MetalDevice.selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return encodeTopKSelector;
    }

    // Method handle for initWithDevice:numberOfTopKValues:
    // (id, SEL, id<MTLDevice>, NSUInteger) -> id
    private static volatile MethodHandle msgSendInitTopKHandle;
    private static final FunctionDescriptor MSG_SEND_INIT_TOP_K_DESC = FunctionDescriptor.of(
        ValueLayout.ADDRESS,    // return: id
        ValueLayout.ADDRESS,    // self: id (allocated)
        ValueLayout.ADDRESS,    // _cmd: SEL
        ValueLayout.ADDRESS,    // device: id<MTLDevice>
        ValueLayout.JAVA_LONG   // numberOfTopKValues: NSUInteger
    );

    /**
     * Get handle for objc_msgSend for MPSMatrixFindTopK initialization.
     */
    public static MethodHandle objcMsgSendInitTopK() {
        if (msgSendInitTopKHandle == null) {
            synchronized (MPSMatrix.class) {
                if (msgSendInitTopKHandle == null) {
                    MemorySegment addr = MetalDevice.objcRuntime().find("objc_msgSend")
                        .orElseThrow(() -> new RuntimeException("objc_msgSend not found"));
                    msgSendInitTopKHandle = MetalDevice.linker().downcallHandle(addr, MSG_SEND_INIT_TOP_K_DESC);
                }
            }
        }
        return msgSendInitTopKHandle;
    }

    // Method handle for encodeToCommandBuffer:inputMatrix:resultIndexMatrix:resultValueMatrix:
    // void (id, SEL, id<MTLCommandBuffer>, MPSMatrix*, MPSMatrix*, MPSMatrix*)
    private static volatile MethodHandle msgSendEncodeTopKHandle;
    private static final FunctionDescriptor MSG_SEND_ENCODE_TOP_K_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,    // self: id (MPSMatrixFindTopK*)
        ValueLayout.ADDRESS,    // _cmd: SEL
        ValueLayout.ADDRESS,    // commandBuffer: id<MTLCommandBuffer>
        ValueLayout.ADDRESS,    // inputMatrix: MPSMatrix*
        ValueLayout.ADDRESS,    // resultIndexMatrix: MPSMatrix*
        ValueLayout.ADDRESS     // resultValueMatrix: MPSMatrix*
    );

    /**
     * Get handle for objc_msgSend for encoding find top-k.
     */
    public static MethodHandle objcMsgSendEncodeTopK() {
        if (msgSendEncodeTopKHandle == null) {
            synchronized (MPSMatrix.class) {
                if (msgSendEncodeTopKHandle == null) {
                    MemorySegment addr = MetalDevice.objcRuntime().find("objc_msgSend")
                        .orElseThrow(() -> new RuntimeException("objc_msgSend not found"));
                    msgSendEncodeTopKHandle = MetalDevice.linker().downcallHandle(addr, MSG_SEND_ENCODE_TOP_K_DESC);
                }
            }
        }
        return msgSendEncodeTopKHandle;
    }

    // ========== Public API: Find Top-K ==========

    /**
     * Create an MPSMatrixFindTopK kernel for finding top K elements per row.
     *
     * Finds the K largest elements in each row of the input matrix.
     *
     * @param device The Metal device
     * @param k Number of top values to find per row
     * @return MemorySegment pointing to the MPSMatrixFindTopK kernel
     * @throws Throwable if the native call fails
     */
    public static MemorySegment createFindTopK(MemorySegment device, long k) throws Throwable {
        // Allocate MPSMatrixFindTopK instance
        MemorySegment allocated = (MemorySegment) MetalDevice.objcMsgSend().invokeExact(
            getMPSMatrixFindTopKClass(),
            allocSelector()
        );

        // Initialize with device and k
        return (MemorySegment) objcMsgSendInitTopK().invokeExact(
            allocated,
            initWithDeviceTopKSelector(),
            device,
            k
        );
    }

    /**
     * Encode a find top-K operation to a command buffer.
     *
     * Finds the K largest elements per row and stores their indices and values.
     *
     * @param kernel The MPSMatrixFindTopK kernel
     * @param commandBuffer The command buffer to encode into
     * @param inputMatrix The input matrix to search
     * @param resultIndexMatrix Matrix to store the indices of top K elements (must use Int32 type)
     * @param resultValueMatrix Matrix to store the values of top K elements
     * @throws Throwable if the native call fails
     */
    public static void encodeFindTopK(
            MemorySegment kernel,
            MemorySegment commandBuffer,
            MemorySegment inputMatrix,
            MemorySegment resultIndexMatrix,
            MemorySegment resultValueMatrix) throws Throwable {

        objcMsgSendEncodeTopK().invokeExact(
            kernel,
            encodeTopKSelector(),
            commandBuffer,
            inputMatrix,
            resultIndexMatrix,
            resultValueMatrix
        );
    }

    // ========== MPS Class Availability Check ==========

    /**
     * Check if an Objective-C class is available at runtime.
     *
     * This is useful for checking MPS decomposition class availability
     * since they may not be present on all macOS versions.
     *
     * @param className The name of the Objective-C class to check
     * @return true if the class exists, false otherwise
     */
    public static boolean isClassAvailable(String className) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment nameStr = arena.allocateFrom(className, StandardCharsets.UTF_8);
            MemorySegment cls = (MemorySegment) objcGetClass().invokeExact(nameStr);
            return !cls.equals(MemorySegment.NULL);
        } catch (Throwable t) {
            return false;
        }
    }

    // ========== MPSMatrixDecompositionLU Bindings ==========

    private static volatile MemorySegment mpsMatrixDecompositionLUClass;

    /**
     * Get the MPSMatrixDecompositionLU class.
     */
    public static MemorySegment getMPSMatrixDecompositionLUClass() throws Throwable {
        if (mpsMatrixDecompositionLUClass == null) {
            synchronized (MPSMatrix.class) {
                if (mpsMatrixDecompositionLUClass == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("MPSMatrixDecompositionLU", StandardCharsets.UTF_8);
                        mpsMatrixDecompositionLUClass = (MemorySegment) objcGetClass().invokeExact(nameStr);
                    }
                }
            }
        }
        return mpsMatrixDecompositionLUClass;
    }

    // Cached selectors for MPSMatrixDecompositionLU
    private static volatile MemorySegment initLUDecompositionSelector;
    private static volatile MemorySegment encodeLUDecompositionSelector;

    /**
     * Get selector for "initWithDevice:rows:columns:"
     */
    public static MemorySegment initLUDecompositionSelector() throws Throwable {
        if (initLUDecompositionSelector == null) {
            synchronized (MPSMatrix.class) {
                if (initLUDecompositionSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom(
                            "initWithDevice:rows:columns:",
                            StandardCharsets.UTF_8);
                        initLUDecompositionSelector = (MemorySegment) MetalDevice.selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return initLUDecompositionSelector;
    }

    /**
     * Get selector for "encodeToCommandBuffer:sourceMatrix:resultMatrix:pivotIndices:status:"
     */
    public static MemorySegment encodeLUDecompositionSelector() throws Throwable {
        if (encodeLUDecompositionSelector == null) {
            synchronized (MPSMatrix.class) {
                if (encodeLUDecompositionSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom(
                            "encodeToCommandBuffer:sourceMatrix:resultMatrix:pivotIndices:status:",
                            StandardCharsets.UTF_8);
                        encodeLUDecompositionSelector = (MemorySegment) MetalDevice.selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return encodeLUDecompositionSelector;
    }

    // Method handle for initWithDevice:rows:columns:
    // (id, SEL, id<MTLDevice>, NSUInteger, NSUInteger) -> id
    private static volatile MethodHandle msgSendInitLUHandle;
    private static final FunctionDescriptor MSG_SEND_INIT_LU_DESC = FunctionDescriptor.of(
        ValueLayout.ADDRESS,    // return: id
        ValueLayout.ADDRESS,    // self: id (allocated)
        ValueLayout.ADDRESS,    // _cmd: SEL
        ValueLayout.ADDRESS,    // device: id<MTLDevice>
        ValueLayout.JAVA_LONG,  // rows: NSUInteger
        ValueLayout.JAVA_LONG   // columns: NSUInteger
    );

    /**
     * Get handle for objc_msgSend for LU decomposition initialization.
     */
    public static MethodHandle objcMsgSendInitLU() {
        if (msgSendInitLUHandle == null) {
            synchronized (MPSMatrix.class) {
                if (msgSendInitLUHandle == null) {
                    MemorySegment addr = MetalDevice.objcRuntime().find("objc_msgSend")
                        .orElseThrow(() -> new RuntimeException("objc_msgSend not found"));
                    msgSendInitLUHandle = MetalDevice.linker().downcallHandle(addr, MSG_SEND_INIT_LU_DESC);
                }
            }
        }
        return msgSendInitLUHandle;
    }

    // Method handle for encodeToCommandBuffer:sourceMatrix:resultMatrix:pivotIndices:status:
    // void (id, SEL, id<MTLCommandBuffer>, MPSMatrix*, MPSMatrix*, MPSMatrix*, id<MTLBuffer>)
    private static volatile MethodHandle msgSendEncodeLUHandle;
    private static final FunctionDescriptor MSG_SEND_ENCODE_LU_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,    // self: id (MPSMatrixDecompositionLU*)
        ValueLayout.ADDRESS,    // _cmd: SEL
        ValueLayout.ADDRESS,    // commandBuffer: id<MTLCommandBuffer>
        ValueLayout.ADDRESS,    // sourceMatrix: MPSMatrix*
        ValueLayout.ADDRESS,    // resultMatrix: MPSMatrix*
        ValueLayout.ADDRESS,    // pivotIndices: MPSMatrix* (row vector of UInt32)
        ValueLayout.ADDRESS     // status: id<MTLBuffer> (for status reporting)
    );

    /**
     * Get handle for objc_msgSend for encoding LU decomposition.
     */
    public static MethodHandle objcMsgSendEncodeLU() {
        if (msgSendEncodeLUHandle == null) {
            synchronized (MPSMatrix.class) {
                if (msgSendEncodeLUHandle == null) {
                    MemorySegment addr = MetalDevice.objcRuntime().find("objc_msgSend")
                        .orElseThrow(() -> new RuntimeException("objc_msgSend not found"));
                    msgSendEncodeLUHandle = MetalDevice.linker().downcallHandle(addr, MSG_SEND_ENCODE_LU_DESC);
                }
            }
        }
        return msgSendEncodeLUHandle;
    }

    // ========== Public API: LU Decomposition ==========

    /**
     * Create an MPSMatrixDecompositionLU kernel for LU factorization.
     *
     * Performs LU decomposition with partial pivoting: PA = LU
     *
     * @param device The Metal device
     * @param rows Number of rows in the matrix
     * @param columns Number of columns in the matrix
     * @return MemorySegment pointing to the MPSMatrixDecompositionLU kernel
     * @throws Throwable if the native call fails
     */
    public static MemorySegment createLUDecomposition(
            MemorySegment device,
            long rows,
            long columns) throws Throwable {

        // Allocate MPSMatrixDecompositionLU instance
        MemorySegment allocated = (MemorySegment) MetalDevice.objcMsgSend().invokeExact(
            getMPSMatrixDecompositionLUClass(),
            allocSelector()
        );

        // Initialize with device, rows, and columns
        return (MemorySegment) objcMsgSendInitLU().invokeExact(
            allocated,
            initLUDecompositionSelector(),
            device,
            rows,
            columns
        );
    }

    /**
     * Encode an LU decomposition operation to a command buffer.
     *
     * The decomposition computes: PA = LU where:
     * - P is a permutation matrix (stored as pivot indices)
     * - L is lower triangular with unit diagonal
     * - U is upper triangular
     *
     * The result matrix stores L (below diagonal) and U (on and above diagonal).
     *
     * @param kernel The MPSMatrixDecompositionLU kernel
     * @param commandBuffer The command buffer to encode into
     * @param sourceMatrix The input matrix A to decompose
     * @param resultMatrix The output matrix for L and U
     * @param pivotIndices MPSMatrix (row vector) for storing pivot indices (UInt32 type)
     * @param statusBuffer MTLBuffer to store decomposition status (Int32 type)
     * @throws Throwable if the native call fails
     */
    public static void encodeLUDecomposition(
            MemorySegment kernel,
            MemorySegment commandBuffer,
            MemorySegment sourceMatrix,
            MemorySegment resultMatrix,
            MemorySegment pivotIndices,
            MemorySegment statusBuffer) throws Throwable {

        objcMsgSendEncodeLU().invokeExact(
            kernel,
            encodeLUDecompositionSelector(),
            commandBuffer,
            sourceMatrix,
            resultMatrix,
            pivotIndices,
            statusBuffer
        );
    }

    // ========== MPSMatrixDecompositionCholesky Bindings ==========

    private static volatile MemorySegment mpsMatrixDecompositionCholeskyClass;

    /**
     * Get the MPSMatrixDecompositionCholesky class.
     */
    public static MemorySegment getMPSMatrixDecompositionCholeskyClass() throws Throwable {
        if (mpsMatrixDecompositionCholeskyClass == null) {
            synchronized (MPSMatrix.class) {
                if (mpsMatrixDecompositionCholeskyClass == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("MPSMatrixDecompositionCholesky", StandardCharsets.UTF_8);
                        mpsMatrixDecompositionCholeskyClass = (MemorySegment) objcGetClass().invokeExact(nameStr);
                    }
                }
            }
        }
        return mpsMatrixDecompositionCholeskyClass;
    }

    // Cached selectors for MPSMatrixDecompositionCholesky
    private static volatile MemorySegment initCholeskySelector;
    private static volatile MemorySegment encodeCholeskySelector;

    /**
     * Get selector for "initWithDevice:lower:order:"
     */
    public static MemorySegment initCholeskySelector() throws Throwable {
        if (initCholeskySelector == null) {
            synchronized (MPSMatrix.class) {
                if (initCholeskySelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom(
                            "initWithDevice:lower:order:",
                            StandardCharsets.UTF_8);
                        initCholeskySelector = (MemorySegment) MetalDevice.selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return initCholeskySelector;
    }

    /**
     * Get selector for "encodeToCommandBuffer:sourceMatrix:resultMatrix:status:"
     */
    public static MemorySegment encodeCholeskySelector() throws Throwable {
        if (encodeCholeskySelector == null) {
            synchronized (MPSMatrix.class) {
                if (encodeCholeskySelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom(
                            "encodeToCommandBuffer:sourceMatrix:resultMatrix:status:",
                            StandardCharsets.UTF_8);
                        encodeCholeskySelector = (MemorySegment) MetalDevice.selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return encodeCholeskySelector;
    }

    // Method handle for initWithDevice:lower:order:
    // (id, SEL, id<MTLDevice>, BOOL, NSUInteger) -> id
    private static volatile MethodHandle msgSendInitCholeskyHandle;
    private static final FunctionDescriptor MSG_SEND_INIT_CHOLESKY_DESC = FunctionDescriptor.of(
        ValueLayout.ADDRESS,    // return: id
        ValueLayout.ADDRESS,    // self: id (allocated)
        ValueLayout.ADDRESS,    // _cmd: SEL
        ValueLayout.ADDRESS,    // device: id<MTLDevice>
        ValueLayout.JAVA_BYTE,  // lower: BOOL (compute lower triangular if true)
        ValueLayout.JAVA_LONG   // order: NSUInteger (matrix dimension N)
    );

    /**
     * Get handle for objc_msgSend for Cholesky decomposition initialization.
     */
    public static MethodHandle objcMsgSendInitCholesky() {
        if (msgSendInitCholeskyHandle == null) {
            synchronized (MPSMatrix.class) {
                if (msgSendInitCholeskyHandle == null) {
                    MemorySegment addr = MetalDevice.objcRuntime().find("objc_msgSend")
                        .orElseThrow(() -> new RuntimeException("objc_msgSend not found"));
                    msgSendInitCholeskyHandle = MetalDevice.linker().downcallHandle(addr, MSG_SEND_INIT_CHOLESKY_DESC);
                }
            }
        }
        return msgSendInitCholeskyHandle;
    }

    // Method handle for encodeToCommandBuffer:sourceMatrix:resultMatrix:status:
    // void (id, SEL, id<MTLCommandBuffer>, MPSMatrix*, MPSMatrix*, id<MTLBuffer>)
    private static volatile MethodHandle msgSendEncodeCholeskyHandle;
    private static final FunctionDescriptor MSG_SEND_ENCODE_CHOLESKY_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,    // self: id (MPSMatrixDecompositionCholesky*)
        ValueLayout.ADDRESS,    // _cmd: SEL
        ValueLayout.ADDRESS,    // commandBuffer: id<MTLCommandBuffer>
        ValueLayout.ADDRESS,    // sourceMatrix: MPSMatrix*
        ValueLayout.ADDRESS,    // resultMatrix: MPSMatrix*
        ValueLayout.ADDRESS     // status: id<MTLBuffer>
    );

    /**
     * Get handle for objc_msgSend for encoding Cholesky decomposition.
     */
    public static MethodHandle objcMsgSendEncodeCholesky() {
        if (msgSendEncodeCholeskyHandle == null) {
            synchronized (MPSMatrix.class) {
                if (msgSendEncodeCholeskyHandle == null) {
                    MemorySegment addr = MetalDevice.objcRuntime().find("objc_msgSend")
                        .orElseThrow(() -> new RuntimeException("objc_msgSend not found"));
                    msgSendEncodeCholeskyHandle = MetalDevice.linker().downcallHandle(addr, MSG_SEND_ENCODE_CHOLESKY_DESC);
                }
            }
        }
        return msgSendEncodeCholeskyHandle;
    }

    // ========== Public API: Cholesky Decomposition ==========

    /**
     * Create an MPSMatrixDecompositionCholesky kernel for Cholesky factorization.
     *
     * Performs Cholesky decomposition: A = L * L^T (lower) or A = U^T * U (upper)
     *
     * @param device The Metal device
     * @param lower If true, compute lower triangular L; if false, compute upper triangular U
     * @param order The dimension N of the square matrix A (NxN)
     * @return MemorySegment pointing to the MPSMatrixDecompositionCholesky kernel
     * @throws Throwable if the native call fails
     */
    public static MemorySegment createCholeskyDecomposition(
            MemorySegment device,
            boolean lower,
            long order) throws Throwable {

        // Allocate MPSMatrixDecompositionCholesky instance
        MemorySegment allocated = (MemorySegment) MetalDevice.objcMsgSend().invokeExact(
            getMPSMatrixDecompositionCholeskyClass(),
            allocSelector()
        );

        // Initialize with device, lower, and order
        byte lowerByte = lower ? (byte) 1 : (byte) 0;

        return (MemorySegment) objcMsgSendInitCholesky().invokeExact(
            allocated,
            initCholeskySelector(),
            device,
            lowerByte,
            order
        );
    }

    /**
     * Encode a Cholesky decomposition operation to a command buffer.
     *
     * The decomposition computes either:
     * - A = L * L^T (if lower=true) where L is lower triangular
     * - A = U^T * U (if lower=false) where U is upper triangular
     *
     * The matrix must be symmetric positive definite.
     *
     * @param kernel The MPSMatrixDecompositionCholesky kernel
     * @param commandBuffer The command buffer to encode into
     * @param sourceMatrix The input matrix A (symmetric positive definite)
     * @param resultMatrix The output matrix for L or U
     * @param statusBuffer MTLBuffer to store decomposition status (Int32 type)
     * @throws Throwable if the native call fails
     */
    public static void encodeCholeskyDecomposition(
            MemorySegment kernel,
            MemorySegment commandBuffer,
            MemorySegment sourceMatrix,
            MemorySegment resultMatrix,
            MemorySegment statusBuffer) throws Throwable {

        objcMsgSendEncodeCholesky().invokeExact(
            kernel,
            encodeCholeskySelector(),
            commandBuffer,
            sourceMatrix,
            resultMatrix,
            statusBuffer
        );
    }

    // ========== MPSMatrixSolveTriangular Bindings ==========

    private static volatile MemorySegment mpsMatrixSolveTriangularClass;

    /**
     * Get the MPSMatrixSolveTriangular class.
     */
    public static MemorySegment getMPSMatrixSolveTriangularClass() throws Throwable {
        if (mpsMatrixSolveTriangularClass == null) {
            synchronized (MPSMatrix.class) {
                if (mpsMatrixSolveTriangularClass == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("MPSMatrixSolveTriangular", StandardCharsets.UTF_8);
                        mpsMatrixSolveTriangularClass = (MemorySegment) objcGetClass().invokeExact(nameStr);
                    }
                }
            }
        }
        return mpsMatrixSolveTriangularClass;
    }

    // Cached selectors for MPSMatrixSolveTriangular
    private static volatile MemorySegment initSolveTriangularSelector;
    private static volatile MemorySegment encodeSolveTriangularSelector;

    /**
     * Get selector for "initWithDevice:right:upper:transpose:unit:order:numberOfRightHandSides:alpha:"
     */
    public static MemorySegment initSolveTriangularSelector() throws Throwable {
        if (initSolveTriangularSelector == null) {
            synchronized (MPSMatrix.class) {
                if (initSolveTriangularSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom(
                            "initWithDevice:right:upper:transpose:unit:order:numberOfRightHandSides:alpha:",
                            StandardCharsets.UTF_8);
                        initSolveTriangularSelector = (MemorySegment) MetalDevice.selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return initSolveTriangularSelector;
    }

    /**
     * Get selector for "encodeToCommandBuffer:sourceMatrix:rightHandSideMatrix:solutionMatrix:"
     */
    public static MemorySegment encodeSolveTriangularSelector() throws Throwable {
        if (encodeSolveTriangularSelector == null) {
            synchronized (MPSMatrix.class) {
                if (encodeSolveTriangularSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom(
                            "encodeToCommandBuffer:sourceMatrix:rightHandSideMatrix:solutionMatrix:",
                            StandardCharsets.UTF_8);
                        encodeSolveTriangularSelector = (MemorySegment) MetalDevice.selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return encodeSolveTriangularSelector;
    }

    // Method handle for initWithDevice:right:upper:transpose:unit:order:numberOfRightHandSides:alpha:
    // (id, SEL, id<MTLDevice>, BOOL, BOOL, BOOL, BOOL, NSUInteger, NSUInteger, double) -> id
    private static volatile MethodHandle msgSendInitSolveTriangularHandle;
    private static final FunctionDescriptor MSG_SEND_INIT_SOLVE_TRI_DESC = FunctionDescriptor.of(
        ValueLayout.ADDRESS,    // return: id
        ValueLayout.ADDRESS,    // self: id (allocated)
        ValueLayout.ADDRESS,    // _cmd: SEL
        ValueLayout.ADDRESS,    // device: id<MTLDevice>
        ValueLayout.JAVA_BYTE,  // right: BOOL (solve XA=B if true, else AX=B)
        ValueLayout.JAVA_BYTE,  // upper: BOOL (A is upper triangular if true)
        ValueLayout.JAVA_BYTE,  // transpose: BOOL (use A^T if true)
        ValueLayout.JAVA_BYTE,  // unit: BOOL (A has unit diagonal if true)
        ValueLayout.JAVA_LONG,  // order: NSUInteger (dimension of A)
        ValueLayout.JAVA_LONG,  // numberOfRightHandSides: NSUInteger
        ValueLayout.JAVA_DOUBLE // alpha: double (scalar multiplier)
    );

    /**
     * Get handle for objc_msgSend for triangular solve initialization.
     */
    public static MethodHandle objcMsgSendInitSolveTriangular() {
        if (msgSendInitSolveTriangularHandle == null) {
            synchronized (MPSMatrix.class) {
                if (msgSendInitSolveTriangularHandle == null) {
                    MemorySegment addr = MetalDevice.objcRuntime().find("objc_msgSend")
                        .orElseThrow(() -> new RuntimeException("objc_msgSend not found"));
                    msgSendInitSolveTriangularHandle = MetalDevice.linker().downcallHandle(addr, MSG_SEND_INIT_SOLVE_TRI_DESC);
                }
            }
        }
        return msgSendInitSolveTriangularHandle;
    }

    // Method handle for encodeToCommandBuffer:sourceMatrix:rightHandSideMatrix:solutionMatrix:
    // void (id, SEL, id<MTLCommandBuffer>, MPSMatrix*, MPSMatrix*, MPSMatrix*)
    private static volatile MethodHandle msgSendEncodeSolveTriangularHandle;
    private static final FunctionDescriptor MSG_SEND_ENCODE_SOLVE_TRI_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,    // self: id (MPSMatrixSolveTriangular*)
        ValueLayout.ADDRESS,    // _cmd: SEL
        ValueLayout.ADDRESS,    // commandBuffer: id<MTLCommandBuffer>
        ValueLayout.ADDRESS,    // sourceMatrix: MPSMatrix* (triangular A)
        ValueLayout.ADDRESS,    // rightHandSideMatrix: MPSMatrix* (B)
        ValueLayout.ADDRESS     // solutionMatrix: MPSMatrix* (X)
    );

    /**
     * Get handle for objc_msgSend for encoding triangular solve.
     */
    public static MethodHandle objcMsgSendEncodeSolveTriangular() {
        if (msgSendEncodeSolveTriangularHandle == null) {
            synchronized (MPSMatrix.class) {
                if (msgSendEncodeSolveTriangularHandle == null) {
                    MemorySegment addr = MetalDevice.objcRuntime().find("objc_msgSend")
                        .orElseThrow(() -> new RuntimeException("objc_msgSend not found"));
                    msgSendEncodeSolveTriangularHandle = MetalDevice.linker().downcallHandle(addr, MSG_SEND_ENCODE_SOLVE_TRI_DESC);
                }
            }
        }
        return msgSendEncodeSolveTriangularHandle;
    }

    // ========== Public API: Triangular Solve ==========

    /**
     * Create an MPSMatrixSolveTriangular kernel for solving triangular systems.
     *
     * Solves either AX = alpha*B or XA = alpha*B where A is triangular.
     *
     * @param device The Metal device
     * @param right If true, solve XA = alpha*B; if false, solve AX = alpha*B
     * @param upper If true, A is upper triangular; if false, A is lower triangular
     * @param transpose If true, use A^T instead of A
     * @param unit If true, A has unit diagonal (ones on diagonal)
     * @param order The dimension N of the square matrix A (NxN)
     * @param numberOfRightHandSides Number of columns in B and X
     * @param alpha Scalar multiplier for B
     * @return MemorySegment pointing to the MPSMatrixSolveTriangular kernel
     * @throws Throwable if the native call fails
     */
    public static MemorySegment createSolveTriangular(
            MemorySegment device,
            boolean right,
            boolean upper,
            boolean transpose,
            boolean unit,
            long order,
            long numberOfRightHandSides,
            double alpha) throws Throwable {

        // Allocate MPSMatrixSolveTriangular instance
        MemorySegment allocated = (MemorySegment) MetalDevice.objcMsgSend().invokeExact(
            getMPSMatrixSolveTriangularClass(),
            allocSelector()
        );

        // Initialize with parameters
        byte rightByte = right ? (byte) 1 : (byte) 0;
        byte upperByte = upper ? (byte) 1 : (byte) 0;
        byte transposeByte = transpose ? (byte) 1 : (byte) 0;
        byte unitByte = unit ? (byte) 1 : (byte) 0;

        return (MemorySegment) objcMsgSendInitSolveTriangular().invokeExact(
            allocated,
            initSolveTriangularSelector(),
            device,
            rightByte,
            upperByte,
            transposeByte,
            unitByte,
            order,
            numberOfRightHandSides,
            alpha
        );
    }

    /**
     * Encode a triangular solve operation to a command buffer.
     *
     * Solves either AX = alpha*B or XA = alpha*B depending on kernel configuration.
     *
     * @param kernel The MPSMatrixSolveTriangular kernel
     * @param commandBuffer The command buffer to encode into
     * @param sourceMatrix The triangular matrix A
     * @param rightHandSideMatrix The right-hand side matrix B
     * @param solutionMatrix The output solution matrix X
     * @throws Throwable if the native call fails
     */
    public static void encodeSolveTriangular(
            MemorySegment kernel,
            MemorySegment commandBuffer,
            MemorySegment sourceMatrix,
            MemorySegment rightHandSideMatrix,
            MemorySegment solutionMatrix) throws Throwable {

        objcMsgSendEncodeSolveTriangular().invokeExact(
            kernel,
            encodeSolveTriangularSelector(),
            commandBuffer,
            sourceMatrix,
            rightHandSideMatrix,
            solutionMatrix
        );
    }

    // ========== MPSMatrixSolveLU Bindings ==========

    private static volatile MemorySegment mpsMatrixSolveLUClass;

    /**
     * Get the MPSMatrixSolveLU class.
     */
    public static MemorySegment getMPSMatrixSolveLUClass() throws Throwable {
        if (mpsMatrixSolveLUClass == null) {
            synchronized (MPSMatrix.class) {
                if (mpsMatrixSolveLUClass == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("MPSMatrixSolveLU", StandardCharsets.UTF_8);
                        mpsMatrixSolveLUClass = (MemorySegment) objcGetClass().invokeExact(nameStr);
                    }
                }
            }
        }
        return mpsMatrixSolveLUClass;
    }

    // Cached selectors for MPSMatrixSolveLU
    private static volatile MemorySegment initSolveLUSelector;
    private static volatile MemorySegment encodeSolveLUSelector;

    /**
     * Get selector for "initWithDevice:transpose:order:numberOfRightHandSides:"
     */
    public static MemorySegment initSolveLUSelector() throws Throwable {
        if (initSolveLUSelector == null) {
            synchronized (MPSMatrix.class) {
                if (initSolveLUSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom(
                            "initWithDevice:transpose:order:numberOfRightHandSides:",
                            StandardCharsets.UTF_8);
                        initSolveLUSelector = (MemorySegment) MetalDevice.selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return initSolveLUSelector;
    }

    /**
     * Get selector for "encodeToCommandBuffer:sourceMatrix:rightHandSideMatrix:pivotIndices:solutionMatrix:"
     */
    public static MemorySegment encodeSolveLUSelector() throws Throwable {
        if (encodeSolveLUSelector == null) {
            synchronized (MPSMatrix.class) {
                if (encodeSolveLUSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom(
                            "encodeToCommandBuffer:sourceMatrix:rightHandSideMatrix:pivotIndices:solutionMatrix:",
                            StandardCharsets.UTF_8);
                        encodeSolveLUSelector = (MemorySegment) MetalDevice.selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return encodeSolveLUSelector;
    }

    // Method handle for initWithDevice:transpose:order:numberOfRightHandSides:
    // (id, SEL, id<MTLDevice>, BOOL, NSUInteger, NSUInteger) -> id
    private static volatile MethodHandle msgSendInitSolveLUHandle;
    private static final FunctionDescriptor MSG_SEND_INIT_SOLVE_LU_DESC = FunctionDescriptor.of(
        ValueLayout.ADDRESS,    // return: id
        ValueLayout.ADDRESS,    // self: id (allocated)
        ValueLayout.ADDRESS,    // _cmd: SEL
        ValueLayout.ADDRESS,    // device: id<MTLDevice>
        ValueLayout.JAVA_BYTE,  // transpose: BOOL (solve A^T X = B if true)
        ValueLayout.JAVA_LONG,  // order: NSUInteger (dimension N of A)
        ValueLayout.JAVA_LONG   // numberOfRightHandSides: NSUInteger
    );

    /**
     * Get handle for objc_msgSend for LU solve initialization.
     */
    public static MethodHandle objcMsgSendInitSolveLU() {
        if (msgSendInitSolveLUHandle == null) {
            synchronized (MPSMatrix.class) {
                if (msgSendInitSolveLUHandle == null) {
                    MemorySegment addr = MetalDevice.objcRuntime().find("objc_msgSend")
                        .orElseThrow(() -> new RuntimeException("objc_msgSend not found"));
                    msgSendInitSolveLUHandle = MetalDevice.linker().downcallHandle(addr, MSG_SEND_INIT_SOLVE_LU_DESC);
                }
            }
        }
        return msgSendInitSolveLUHandle;
    }

    // Method handle for encodeToCommandBuffer:sourceMatrix:rightHandSideMatrix:pivotIndices:solutionMatrix:
    // void (id, SEL, id<MTLCommandBuffer>, MPSMatrix*, MPSMatrix*, MPSMatrix*, MPSMatrix*)
    private static volatile MethodHandle msgSendEncodeSolveLUHandle;
    private static final FunctionDescriptor MSG_SEND_ENCODE_SOLVE_LU_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,    // self: id (MPSMatrixSolveLU*)
        ValueLayout.ADDRESS,    // _cmd: SEL
        ValueLayout.ADDRESS,    // commandBuffer: id<MTLCommandBuffer>
        ValueLayout.ADDRESS,    // sourceMatrix: MPSMatrix* (LU factorization)
        ValueLayout.ADDRESS,    // rightHandSideMatrix: MPSMatrix* (B)
        ValueLayout.ADDRESS,    // pivotIndices: MPSMatrix* (from LU decomposition)
        ValueLayout.ADDRESS     // solutionMatrix: MPSMatrix* (X)
    );

    /**
     * Get handle for objc_msgSend for encoding LU solve.
     */
    public static MethodHandle objcMsgSendEncodeSolveLU() {
        if (msgSendEncodeSolveLUHandle == null) {
            synchronized (MPSMatrix.class) {
                if (msgSendEncodeSolveLUHandle == null) {
                    MemorySegment addr = MetalDevice.objcRuntime().find("objc_msgSend")
                        .orElseThrow(() -> new RuntimeException("objc_msgSend not found"));
                    msgSendEncodeSolveLUHandle = MetalDevice.linker().downcallHandle(addr, MSG_SEND_ENCODE_SOLVE_LU_DESC);
                }
            }
        }
        return msgSendEncodeSolveLUHandle;
    }

    // ========== Public API: LU Solve ==========

    /**
     * Create an MPSMatrixSolveLU kernel for solving systems using LU factorization.
     *
     * Solves AX = B (or A^T X = B if transpose=true) using precomputed LU factors.
     *
     * @param device The Metal device
     * @param transpose If true, solve A^T X = B; if false, solve AX = B
     * @param order The dimension N of the square matrix A (NxN)
     * @param numberOfRightHandSides Number of columns in B and X
     * @return MemorySegment pointing to the MPSMatrixSolveLU kernel
     * @throws Throwable if the native call fails
     */
    public static MemorySegment createSolveLU(
            MemorySegment device,
            boolean transpose,
            long order,
            long numberOfRightHandSides) throws Throwable {

        // Allocate MPSMatrixSolveLU instance
        MemorySegment allocated = (MemorySegment) MetalDevice.objcMsgSend().invokeExact(
            getMPSMatrixSolveLUClass(),
            allocSelector()
        );

        // Initialize with parameters
        byte transposeByte = transpose ? (byte) 1 : (byte) 0;

        return (MemorySegment) objcMsgSendInitSolveLU().invokeExact(
            allocated,
            initSolveLUSelector(),
            device,
            transposeByte,
            order,
            numberOfRightHandSides
        );
    }

    /**
     * Encode an LU solve operation to a command buffer.
     *
     * Solves AX = B using the LU factorization and pivot indices.
     *
     * @param kernel The MPSMatrixSolveLU kernel
     * @param commandBuffer The command buffer to encode into
     * @param luFactorMatrix The LU factorization from MPSMatrixDecompositionLU
     * @param rightHandSideMatrix The right-hand side matrix B
     * @param pivotIndices The pivot indices from LU decomposition
     * @param solutionMatrix The output solution matrix X
     * @throws Throwable if the native call fails
     */
    public static void encodeSolveLU(
            MemorySegment kernel,
            MemorySegment commandBuffer,
            MemorySegment luFactorMatrix,
            MemorySegment rightHandSideMatrix,
            MemorySegment pivotIndices,
            MemorySegment solutionMatrix) throws Throwable {

        objcMsgSendEncodeSolveLU().invokeExact(
            kernel,
            encodeSolveLUSelector(),
            commandBuffer,
            luFactorMatrix,
            rightHandSideMatrix,
            pivotIndices,
            solutionMatrix
        );
    }

    // ========== MPSMatrixSolveCholesky Bindings ==========

    private static volatile MemorySegment mpsMatrixSolveCholeskyClass;

    /**
     * Get the MPSMatrixSolveCholesky class.
     */
    public static MemorySegment getMPSMatrixSolveCholeskyClass() throws Throwable {
        if (mpsMatrixSolveCholeskyClass == null) {
            synchronized (MPSMatrix.class) {
                if (mpsMatrixSolveCholeskyClass == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("MPSMatrixSolveCholesky", StandardCharsets.UTF_8);
                        mpsMatrixSolveCholeskyClass = (MemorySegment) objcGetClass().invokeExact(nameStr);
                    }
                }
            }
        }
        return mpsMatrixSolveCholeskyClass;
    }

    // Cached selectors for MPSMatrixSolveCholesky
    private static volatile MemorySegment initSolveCholeskySelector;
    private static volatile MemorySegment encodeSolveCholeskySelector;

    /**
     * Get selector for "initWithDevice:upper:order:numberOfRightHandSides:"
     */
    public static MemorySegment initSolveCholeskySelector() throws Throwable {
        if (initSolveCholeskySelector == null) {
            synchronized (MPSMatrix.class) {
                if (initSolveCholeskySelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom(
                            "initWithDevice:upper:order:numberOfRightHandSides:",
                            StandardCharsets.UTF_8);
                        initSolveCholeskySelector = (MemorySegment) MetalDevice.selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return initSolveCholeskySelector;
    }

    /**
     * Get selector for "encodeToCommandBuffer:sourceMatrix:rightHandSideMatrix:solutionMatrix:"
     */
    public static MemorySegment encodeSolveCholeskySelector() throws Throwable {
        if (encodeSolveCholeskySelector == null) {
            synchronized (MPSMatrix.class) {
                if (encodeSolveCholeskySelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom(
                            "encodeToCommandBuffer:sourceMatrix:rightHandSideMatrix:solutionMatrix:",
                            StandardCharsets.UTF_8);
                        encodeSolveCholeskySelector = (MemorySegment) MetalDevice.selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return encodeSolveCholeskySelector;
    }

    // Method handle for initWithDevice:upper:order:numberOfRightHandSides:
    // (id, SEL, id<MTLDevice>, BOOL, NSUInteger, NSUInteger) -> id
    private static volatile MethodHandle msgSendInitSolveCholeskyHandle;
    private static final FunctionDescriptor MSG_SEND_INIT_SOLVE_CHOL_DESC = FunctionDescriptor.of(
        ValueLayout.ADDRESS,    // return: id
        ValueLayout.ADDRESS,    // self: id (allocated)
        ValueLayout.ADDRESS,    // _cmd: SEL
        ValueLayout.ADDRESS,    // device: id<MTLDevice>
        ValueLayout.JAVA_BYTE,  // upper: BOOL (factor is upper triangular if true)
        ValueLayout.JAVA_LONG,  // order: NSUInteger (dimension N of A)
        ValueLayout.JAVA_LONG   // numberOfRightHandSides: NSUInteger
    );

    /**
     * Get handle for objc_msgSend for Cholesky solve initialization.
     */
    public static MethodHandle objcMsgSendInitSolveCholesky() {
        if (msgSendInitSolveCholeskyHandle == null) {
            synchronized (MPSMatrix.class) {
                if (msgSendInitSolveCholeskyHandle == null) {
                    MemorySegment addr = MetalDevice.objcRuntime().find("objc_msgSend")
                        .orElseThrow(() -> new RuntimeException("objc_msgSend not found"));
                    msgSendInitSolveCholeskyHandle = MetalDevice.linker().downcallHandle(addr, MSG_SEND_INIT_SOLVE_CHOL_DESC);
                }
            }
        }
        return msgSendInitSolveCholeskyHandle;
    }

    // Method handle for encodeToCommandBuffer:sourceMatrix:rightHandSideMatrix:solutionMatrix:
    // void (id, SEL, id<MTLCommandBuffer>, MPSMatrix*, MPSMatrix*, MPSMatrix*)
    private static volatile MethodHandle msgSendEncodeSolveCholeskyHandle;
    private static final FunctionDescriptor MSG_SEND_ENCODE_SOLVE_CHOL_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,    // self: id (MPSMatrixSolveCholesky*)
        ValueLayout.ADDRESS,    // _cmd: SEL
        ValueLayout.ADDRESS,    // commandBuffer: id<MTLCommandBuffer>
        ValueLayout.ADDRESS,    // sourceMatrix: MPSMatrix* (Cholesky factor L or U)
        ValueLayout.ADDRESS,    // rightHandSideMatrix: MPSMatrix* (B)
        ValueLayout.ADDRESS     // solutionMatrix: MPSMatrix* (X)
    );

    /**
     * Get handle for objc_msgSend for encoding Cholesky solve.
     */
    public static MethodHandle objcMsgSendEncodeSolveCholesky() {
        if (msgSendEncodeSolveCholeskyHandle == null) {
            synchronized (MPSMatrix.class) {
                if (msgSendEncodeSolveCholeskyHandle == null) {
                    MemorySegment addr = MetalDevice.objcRuntime().find("objc_msgSend")
                        .orElseThrow(() -> new RuntimeException("objc_msgSend not found"));
                    msgSendEncodeSolveCholeskyHandle = MetalDevice.linker().downcallHandle(addr, MSG_SEND_ENCODE_SOLVE_CHOL_DESC);
                }
            }
        }
        return msgSendEncodeSolveCholeskyHandle;
    }

    // ========== Public API: Cholesky Solve ==========

    /**
     * Create an MPSMatrixSolveCholesky kernel for solving systems using Cholesky factorization.
     *
     * Solves AX = B using precomputed Cholesky factor (L or U).
     *
     * @param device The Metal device
     * @param upper If true, factor is upper triangular U (A = U^T * U);
     *              if false, factor is lower triangular L (A = L * L^T)
     * @param order The dimension N of the square matrix A (NxN)
     * @param numberOfRightHandSides Number of columns in B and X
     * @return MemorySegment pointing to the MPSMatrixSolveCholesky kernel
     * @throws Throwable if the native call fails
     */
    public static MemorySegment createSolveCholesky(
            MemorySegment device,
            boolean upper,
            long order,
            long numberOfRightHandSides) throws Throwable {

        // Allocate MPSMatrixSolveCholesky instance
        MemorySegment allocated = (MemorySegment) MetalDevice.objcMsgSend().invokeExact(
            getMPSMatrixSolveCholeskyClass(),
            allocSelector()
        );

        // Initialize with parameters
        byte upperByte = upper ? (byte) 1 : (byte) 0;

        return (MemorySegment) objcMsgSendInitSolveCholesky().invokeExact(
            allocated,
            initSolveCholeskySelector(),
            device,
            upperByte,
            order,
            numberOfRightHandSides
        );
    }

    /**
     * Encode a Cholesky solve operation to a command buffer.
     *
     * Solves AX = B using the Cholesky factorization.
     *
     * @param kernel The MPSMatrixSolveCholesky kernel
     * @param commandBuffer The command buffer to encode into
     * @param choleskyFactorMatrix The Cholesky factor (L or U) from MPSMatrixDecompositionCholesky
     * @param rightHandSideMatrix The right-hand side matrix B
     * @param solutionMatrix The output solution matrix X
     * @throws Throwable if the native call fails
     */
    public static void encodeSolveCholesky(
            MemorySegment kernel,
            MemorySegment commandBuffer,
            MemorySegment choleskyFactorMatrix,
            MemorySegment rightHandSideMatrix,
            MemorySegment solutionMatrix) throws Throwable {

        objcMsgSendEncodeSolveCholesky().invokeExact(
            kernel,
            encodeSolveCholeskySelector(),
            commandBuffer,
            choleskyFactorMatrix,
            rightHandSideMatrix,
            solutionMatrix
        );
    }

    // ========== Decomposition Status Constants ==========

    /** Decomposition completed successfully */
    public static final int MPSMatrixDecompositionStatusSuccess = 0;

    /** Matrix is singular (for LU decomposition) */
    public static final int MPSMatrixDecompositionStatusSingular = -1;

    /** Matrix is not positive definite (for Cholesky decomposition) */
    public static final int MPSMatrixDecompositionStatusNonPositiveDefinite = -1;

    // Prevent instantiation
    private MPSMatrix() {
    }
}
