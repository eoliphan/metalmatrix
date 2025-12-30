package mm.metal;

import java.lang.foreign.*;
import java.lang.invoke.MethodHandle;
import java.nio.charset.StandardCharsets;
import java.util.Optional;

/**
 * FFM bindings for Apple Metal framework.
 * Uses Objective-C runtime for Metal API calls.
 *
 * Metal is an Objective-C framework, so we need to:
 * 1. Load the Objective-C runtime (libobjc.dylib)
 * 2. Load the Metal framework
 * 3. Use objc_msgSend for method dispatch
 * 4. Use sel_registerName to get selectors
 *
 * Thread Safety: Uses lazy initialization with double-checked locking
 * for thread-safe singleton handles.
 */
public class MetalDevice {

    // ========== Storage Mode Constants ==========
    // MTLResourceStorageMode values for buffer allocation

    /** GPU and CPU can access; automatically synchronized (iOS) or manually (macOS) */
    public static final int MTLResourceStorageModeShared = 0;

    /** GPU and CPU can access; requires explicit synchronization (macOS only) */
    public static final int MTLResourceStorageModeManaged = 1 << 4;  // 16

    /** GPU only access; best performance for GPU-only data */
    public static final int MTLResourceStorageModePrivate = 2 << 4;  // 32

    /** Memoryless storage; contents exist only during render pass (iOS only) */
    public static final int MTLResourceStorageModeMemoryless = 3 << 4;  // 48

    // CPU cache mode options (can be OR'd with storage mode)
    public static final int MTLResourceCPUCacheModeDefaultCache = 0;
    public static final int MTLResourceCPUCacheModeWriteCombined = 1;

    // Hazard tracking mode (macOS 10.15+)
    public static final int MTLResourceHazardTrackingModeDefault = 0;
    public static final int MTLResourceHazardTrackingModeUntracked = 1 << 8;
    public static final int MTLResourceHazardTrackingModeTracked = 2 << 8;

    // ========== Framework and Runtime Loaders ==========

    private static volatile Linker linker;
    private static volatile SymbolLookup objcLookup;
    private static volatile SymbolLookup metalLookup;
    private static volatile Boolean metalAvailable;

    /**
     * Get the native linker instance.
     */
    public static Linker linker() {
        if (linker == null) {
            synchronized (MetalDevice.class) {
                if (linker == null) {
                    linker = Linker.nativeLinker();
                }
            }
        }
        return linker;
    }

    /**
     * Get symbol lookup for Objective-C runtime.
     * This is needed for objc_msgSend and selector registration.
     */
    public static SymbolLookup objcRuntime() {
        if (objcLookup == null) {
            synchronized (MetalDevice.class) {
                if (objcLookup == null) {
                    // Need to explicitly load libobjc on macOS
                    // The default lookup may not include Obj-C runtime symbols
                    try {
                        objcLookup = SymbolLookup.libraryLookup(
                            "/usr/lib/libobjc.A.dylib",
                            Arena.global()
                        );
                    } catch (Exception e) {
                        // Fall back to default lookup
                        objcLookup = linker().defaultLookup();
                    }
                }
            }
        }
        return objcLookup;
    }

    /**
     * Get symbol lookup for Metal framework.
     * Metal functions like MTLCreateSystemDefaultDevice are C functions.
     */
    public static SymbolLookup metalFramework() {
        if (metalLookup == null) {
            synchronized (MetalDevice.class) {
                if (metalLookup == null) {
                    try {
                        // Try loading Metal framework explicitly
                        metalLookup = SymbolLookup.libraryLookup(
                            "/System/Library/Frameworks/Metal.framework/Metal",
                            Arena.global()
                        );
                    } catch (Exception e) {
                        // Fall back to default lookup (Metal may be in dyld cache)
                        metalLookup = linker().defaultLookup();
                    }
                }
            }
        }
        return metalLookup;
    }

    /**
     * Combined lookup that searches both Metal framework and Obj-C runtime.
     */
    public static SymbolLookup combined() {
        return name -> {
            Optional<MemorySegment> result = metalFramework().find(name);
            if (result.isPresent()) {
                return result;
            }
            return objcRuntime().find(name);
        };
    }

    // ========== Objective-C Runtime Bindings ==========

    // sel_registerName: const char* -> SEL
    private static volatile MethodHandle selRegisterNameHandle;
    private static final FunctionDescriptor SEL_REGISTER_NAME_DESC = FunctionDescriptor.of(
        ValueLayout.ADDRESS,    // return: SEL (pointer)
        ValueLayout.ADDRESS     // name: const char*
    );

    /**
     * Get handle for sel_registerName.
     */
    public static MethodHandle selRegisterName() {
        if (selRegisterNameHandle == null) {
            synchronized (MetalDevice.class) {
                if (selRegisterNameHandle == null) {
                    MemorySegment addr = objcRuntime().find("sel_registerName")
                        .orElseThrow(() -> new RuntimeException("sel_registerName not found"));
                    selRegisterNameHandle = linker().downcallHandle(addr, SEL_REGISTER_NAME_DESC);
                }
            }
        }
        return selRegisterNameHandle;
    }

    // objc_msgSend: id, SEL, ... -> id
    // We need multiple variants for different return types and argument counts

    // Variant: returns pointer (id), takes (id, SEL)
    private static volatile MethodHandle msgSendHandle;
    private static final FunctionDescriptor MSG_SEND_DESC = FunctionDescriptor.of(
        ValueLayout.ADDRESS,    // return: id
        ValueLayout.ADDRESS,    // self: id
        ValueLayout.ADDRESS     // _cmd: SEL
    );

    /**
     * Get handle for objc_msgSend (returns pointer, no additional args).
     */
    public static MethodHandle objcMsgSend() {
        if (msgSendHandle == null) {
            synchronized (MetalDevice.class) {
                if (msgSendHandle == null) {
                    MemorySegment addr = objcRuntime().find("objc_msgSend")
                        .orElseThrow(() -> new RuntimeException("objc_msgSend not found"));
                    msgSendHandle = linker().downcallHandle(addr, MSG_SEND_DESC);
                }
            }
        }
        return msgSendHandle;
    }

    // Variant: returns pointer, takes (id, SEL, long, int) - for newBufferWithLength:options:
    private static volatile MethodHandle msgSendBufferHandle;
    private static final FunctionDescriptor MSG_SEND_BUFFER_DESC = FunctionDescriptor.of(
        ValueLayout.ADDRESS,    // return: id (MTLBuffer)
        ValueLayout.ADDRESS,    // self: id (MTLDevice)
        ValueLayout.ADDRESS,    // _cmd: SEL
        ValueLayout.JAVA_LONG,  // length: NSUInteger (64-bit on modern macOS)
        ValueLayout.JAVA_INT    // options: MTLResourceOptions (32-bit)
    );

    /**
     * Get handle for objc_msgSend for buffer creation.
     */
    public static MethodHandle objcMsgSendBuffer() {
        if (msgSendBufferHandle == null) {
            synchronized (MetalDevice.class) {
                if (msgSendBufferHandle == null) {
                    MemorySegment addr = objcRuntime().find("objc_msgSend")
                        .orElseThrow(() -> new RuntimeException("objc_msgSend not found"));
                    msgSendBufferHandle = linker().downcallHandle(addr, MSG_SEND_BUFFER_DESC);
                }
            }
        }
        return msgSendBufferHandle;
    }

    // Variant: returns long, takes (id, SEL) - for maxBufferLength
    private static volatile MethodHandle msgSendLongHandle;
    private static final FunctionDescriptor MSG_SEND_LONG_DESC = FunctionDescriptor.of(
        ValueLayout.JAVA_LONG,  // return: NSUInteger (64-bit)
        ValueLayout.ADDRESS,    // self: id
        ValueLayout.ADDRESS     // _cmd: SEL
    );

    /**
     * Get handle for objc_msgSend that returns a long.
     */
    public static MethodHandle objcMsgSendLong() {
        if (msgSendLongHandle == null) {
            synchronized (MetalDevice.class) {
                if (msgSendLongHandle == null) {
                    MemorySegment addr = objcRuntime().find("objc_msgSend")
                        .orElseThrow(() -> new RuntimeException("objc_msgSend not found"));
                    msgSendLongHandle = linker().downcallHandle(addr, MSG_SEND_LONG_DESC);
                }
            }
        }
        return msgSendLongHandle;
    }

    // Variant: void return, takes (id, SEL, long, long) - for didModifyRange:
    // NSRange is passed as two longs: location and length
    private static volatile MethodHandle msgSendRangeHandle;
    private static final FunctionDescriptor MSG_SEND_RANGE_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,    // self: id (MTLBuffer)
        ValueLayout.ADDRESS,    // _cmd: SEL
        ValueLayout.JAVA_LONG,  // location: NSUInteger
        ValueLayout.JAVA_LONG   // length: NSUInteger
    );

    /**
     * Get handle for objc_msgSend for didModifyRange: (NSRange as two longs).
     */
    public static MethodHandle objcMsgSendRange() {
        if (msgSendRangeHandle == null) {
            synchronized (MetalDevice.class) {
                if (msgSendRangeHandle == null) {
                    MemorySegment addr = objcRuntime().find("objc_msgSend")
                        .orElseThrow(() -> new RuntimeException("objc_msgSend not found"));
                    msgSendRangeHandle = linker().downcallHandle(addr, MSG_SEND_RANGE_DESC);
                }
            }
        }
        return msgSendRangeHandle;
    }

    // Variant: void return, takes (id, SEL) - for commit, waitUntilCompleted, endEncoding
    private static volatile MethodHandle msgSendVoidHandle;
    private static final FunctionDescriptor MSG_SEND_VOID_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,    // self: id
        ValueLayout.ADDRESS     // _cmd: SEL
    );

    /**
     * Get handle for objc_msgSend with void return and no additional args.
     */
    public static MethodHandle objcMsgSendVoid() {
        if (msgSendVoidHandle == null) {
            synchronized (MetalDevice.class) {
                if (msgSendVoidHandle == null) {
                    MemorySegment addr = objcRuntime().find("objc_msgSend")
                        .orElseThrow(() -> new RuntimeException("objc_msgSend not found"));
                    msgSendVoidHandle = linker().downcallHandle(addr, MSG_SEND_VOID_DESC);
                }
            }
        }
        return msgSendVoidHandle;
    }

    // Variant: returns int (for status)
    private static volatile MethodHandle msgSendIntHandle;
    private static final FunctionDescriptor MSG_SEND_INT_DESC = FunctionDescriptor.of(
        ValueLayout.JAVA_INT,   // return: int (MTLCommandBufferStatus)
        ValueLayout.ADDRESS,    // self: id
        ValueLayout.ADDRESS     // _cmd: SEL
    );

    /**
     * Get handle for objc_msgSend that returns an int (e.g., status).
     */
    public static MethodHandle objcMsgSendInt() {
        if (msgSendIntHandle == null) {
            synchronized (MetalDevice.class) {
                if (msgSendIntHandle == null) {
                    MemorySegment addr = objcRuntime().find("objc_msgSend")
                        .orElseThrow(() -> new RuntimeException("objc_msgSend not found"));
                    msgSendIntHandle = linker().downcallHandle(addr, MSG_SEND_INT_DESC);
                }
            }
        }
        return msgSendIntHandle;
    }

    // Variant: void return, takes (id, SEL, id, long, id, long, long) - for copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:
    private static volatile MethodHandle msgSendCopyBufferHandle;
    private static final FunctionDescriptor MSG_SEND_COPY_BUFFER_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,    // self: id (MTLBlitCommandEncoder)
        ValueLayout.ADDRESS,    // _cmd: SEL
        ValueLayout.ADDRESS,    // sourceBuffer: id (MTLBuffer)
        ValueLayout.JAVA_LONG,  // sourceOffset: NSUInteger
        ValueLayout.ADDRESS,    // destinationBuffer: id (MTLBuffer)
        ValueLayout.JAVA_LONG,  // destinationOffset: NSUInteger
        ValueLayout.JAVA_LONG   // size: NSUInteger
    );

    /**
     * Get handle for objc_msgSend for buffer copy operations.
     */
    public static MethodHandle objcMsgSendCopyBuffer() {
        if (msgSendCopyBufferHandle == null) {
            synchronized (MetalDevice.class) {
                if (msgSendCopyBufferHandle == null) {
                    MemorySegment addr = objcRuntime().find("objc_msgSend")
                        .orElseThrow(() -> new RuntimeException("objc_msgSend not found"));
                    msgSendCopyBufferHandle = linker().downcallHandle(addr, MSG_SEND_COPY_BUFFER_DESC);
                }
            }
        }
        return msgSendCopyBufferHandle;
    }

    // ========== Metal Framework Bindings ==========

    // MTLCreateSystemDefaultDevice: void -> id<MTLDevice>
    private static volatile MethodHandle mtlCreateDeviceHandle;
    private static final FunctionDescriptor MTL_CREATE_DEVICE_DESC = FunctionDescriptor.of(
        ValueLayout.ADDRESS     // return: id<MTLDevice>
    );

    /**
     * Get handle for MTLCreateSystemDefaultDevice.
     */
    public static MethodHandle mtlCreateSystemDefaultDevice() {
        if (mtlCreateDeviceHandle == null) {
            synchronized (MetalDevice.class) {
                if (mtlCreateDeviceHandle == null) {
                    MemorySegment addr = metalFramework().find("MTLCreateSystemDefaultDevice")
                        .orElseThrow(() -> new RuntimeException(
                            "MTLCreateSystemDefaultDevice not found - Metal may not be available"));
                    mtlCreateDeviceHandle = linker().downcallHandle(addr, MTL_CREATE_DEVICE_DESC);
                }
            }
        }
        return mtlCreateDeviceHandle;
    }

    // ========== Cached Selectors ==========

    private static volatile MemorySegment nameSelector;
    private static volatile MemorySegment newCommandQueueSelector;
    private static volatile MemorySegment newBufferWithLengthSelector;
    private static volatile MemorySegment maxBufferLengthSelector;
    private static volatile MemorySegment utf8StringSelector;
    private static volatile MemorySegment recommendedMaxWorkingSetSizeSelector;
    private static volatile MemorySegment contentsSelector;
    private static volatile MemorySegment lengthSelector;
    private static volatile MemorySegment didModifyRangeSelector;
    private static volatile MemorySegment commandBufferSelector;
    private static volatile MemorySegment commitSelector;
    private static volatile MemorySegment waitUntilCompletedSelector;
    private static volatile MemorySegment statusSelector;
    private static volatile MemorySegment blitCommandEncoderSelector;
    private static volatile MemorySegment endEncodingSelector;
    private static volatile MemorySegment copyFromBufferSelector;

    /**
     * Get selector for "name" property.
     */
    public static MemorySegment nameSelector() throws Throwable {
        if (nameSelector == null) {
            synchronized (MetalDevice.class) {
                if (nameSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("name", StandardCharsets.UTF_8);
                        nameSelector = (MemorySegment) selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return nameSelector;
    }

    /**
     * Get selector for "newCommandQueue" method.
     */
    public static MemorySegment newCommandQueueSelector() throws Throwable {
        if (newCommandQueueSelector == null) {
            synchronized (MetalDevice.class) {
                if (newCommandQueueSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("newCommandQueue", StandardCharsets.UTF_8);
                        newCommandQueueSelector = (MemorySegment) selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return newCommandQueueSelector;
    }

    /**
     * Get selector for "newBufferWithLength:options:" method.
     */
    public static MemorySegment newBufferWithLengthSelector() throws Throwable {
        if (newBufferWithLengthSelector == null) {
            synchronized (MetalDevice.class) {
                if (newBufferWithLengthSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("newBufferWithLength:options:", StandardCharsets.UTF_8);
                        newBufferWithLengthSelector = (MemorySegment) selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return newBufferWithLengthSelector;
    }

    /**
     * Get selector for "maxBufferLength" property.
     */
    public static MemorySegment maxBufferLengthSelector() throws Throwable {
        if (maxBufferLengthSelector == null) {
            synchronized (MetalDevice.class) {
                if (maxBufferLengthSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("maxBufferLength", StandardCharsets.UTF_8);
                        maxBufferLengthSelector = (MemorySegment) selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return maxBufferLengthSelector;
    }

    /**
     * Get selector for "UTF8String" method on NSString.
     */
    public static MemorySegment utf8StringSelector() throws Throwable {
        if (utf8StringSelector == null) {
            synchronized (MetalDevice.class) {
                if (utf8StringSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("UTF8String", StandardCharsets.UTF_8);
                        utf8StringSelector = (MemorySegment) selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return utf8StringSelector;
    }

    /**
     * Get selector for "recommendedMaxWorkingSetSize" property.
     */
    public static MemorySegment recommendedMaxWorkingSetSizeSelector() throws Throwable {
        if (recommendedMaxWorkingSetSizeSelector == null) {
            synchronized (MetalDevice.class) {
                if (recommendedMaxWorkingSetSizeSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("recommendedMaxWorkingSetSize", StandardCharsets.UTF_8);
                        recommendedMaxWorkingSetSizeSelector = (MemorySegment) selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return recommendedMaxWorkingSetSizeSelector;
    }

    /**
     * Get selector for "contents" property on MTLBuffer.
     * Returns a pointer to the buffer's contents.
     */
    public static MemorySegment contentsSelector() throws Throwable {
        if (contentsSelector == null) {
            synchronized (MetalDevice.class) {
                if (contentsSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("contents", StandardCharsets.UTF_8);
                        contentsSelector = (MemorySegment) selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return contentsSelector;
    }

    /**
     * Get selector for "length" property on MTLBuffer.
     * Returns the size of the buffer in bytes.
     */
    public static MemorySegment lengthSelector() throws Throwable {
        if (lengthSelector == null) {
            synchronized (MetalDevice.class) {
                if (lengthSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("length", StandardCharsets.UTF_8);
                        lengthSelector = (MemorySegment) selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return lengthSelector;
    }

    /**
     * Get selector for "didModifyRange:" method on MTLBuffer.
     * Used to notify the GPU that a range of managed buffer contents was modified.
     */
    public static MemorySegment didModifyRangeSelector() throws Throwable {
        if (didModifyRangeSelector == null) {
            synchronized (MetalDevice.class) {
                if (didModifyRangeSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("didModifyRange:", StandardCharsets.UTF_8);
                        didModifyRangeSelector = (MemorySegment) selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return didModifyRangeSelector;
    }

    // ========== Command Buffer Selectors ==========

    /**
     * Get selector for "commandBuffer" method on MTLCommandQueue.
     * Creates a new command buffer.
     */
    public static MemorySegment commandBufferSelector() throws Throwable {
        if (commandBufferSelector == null) {
            synchronized (MetalDevice.class) {
                if (commandBufferSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("commandBuffer", StandardCharsets.UTF_8);
                        commandBufferSelector = (MemorySegment) selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return commandBufferSelector;
    }

    /**
     * Get selector for "commit" method on MTLCommandBuffer.
     * Commits the command buffer for execution.
     */
    public static MemorySegment commitSelector() throws Throwable {
        if (commitSelector == null) {
            synchronized (MetalDevice.class) {
                if (commitSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("commit", StandardCharsets.UTF_8);
                        commitSelector = (MemorySegment) selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return commitSelector;
    }

    /**
     * Get selector for "waitUntilCompleted" method on MTLCommandBuffer.
     * Blocks until the command buffer has finished executing.
     */
    public static MemorySegment waitUntilCompletedSelector() throws Throwable {
        if (waitUntilCompletedSelector == null) {
            synchronized (MetalDevice.class) {
                if (waitUntilCompletedSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("waitUntilCompleted", StandardCharsets.UTF_8);
                        waitUntilCompletedSelector = (MemorySegment) selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return waitUntilCompletedSelector;
    }

    /**
     * Get selector for "status" property on MTLCommandBuffer.
     * Returns the current status of the command buffer.
     */
    public static MemorySegment statusSelector() throws Throwable {
        if (statusSelector == null) {
            synchronized (MetalDevice.class) {
                if (statusSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("status", StandardCharsets.UTF_8);
                        statusSelector = (MemorySegment) selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return statusSelector;
    }

    /**
     * Get selector for "blitCommandEncoder" method on MTLCommandBuffer.
     * Creates a blit command encoder for memory operations.
     */
    public static MemorySegment blitCommandEncoderSelector() throws Throwable {
        if (blitCommandEncoderSelector == null) {
            synchronized (MetalDevice.class) {
                if (blitCommandEncoderSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("blitCommandEncoder", StandardCharsets.UTF_8);
                        blitCommandEncoderSelector = (MemorySegment) selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return blitCommandEncoderSelector;
    }

    /**
     * Get selector for "endEncoding" method on command encoders.
     * Finishes encoding commands.
     */
    public static MemorySegment endEncodingSelector() throws Throwable {
        if (endEncodingSelector == null) {
            synchronized (MetalDevice.class) {
                if (endEncodingSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("endEncoding", StandardCharsets.UTF_8);
                        endEncodingSelector = (MemorySegment) selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return endEncodingSelector;
    }

    /**
     * Get selector for "copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:" method.
     * Encodes a buffer-to-buffer copy operation.
     */
    public static MemorySegment copyFromBufferSelector() throws Throwable {
        if (copyFromBufferSelector == null) {
            synchronized (MetalDevice.class) {
                if (copyFromBufferSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom(
                            "copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:",
                            StandardCharsets.UTF_8);
                        copyFromBufferSelector = (MemorySegment) selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return copyFromBufferSelector;
    }

    // ========== Public API ==========

    /**
     * Check if Metal is available on this system.
     * Metal requires macOS with a compatible GPU.
     *
     * @return true if Metal is available, false otherwise
     */
    public static boolean isMetalAvailable() {
        if (metalAvailable == null) {
            synchronized (MetalDevice.class) {
                if (metalAvailable == null) {
                    try {
                        MemorySegment device = getDefaultDevice();
                        metalAvailable = device != null && !device.equals(MemorySegment.NULL);
                    } catch (Throwable e) {
                        metalAvailable = false;
                    }
                }
            }
        }
        return metalAvailable;
    }

    /**
     * Get the default Metal device.
     * This is typically the discrete GPU on systems with multiple GPUs,
     * or the integrated GPU on systems with only one GPU.
     *
     * @return MemorySegment pointing to the MTLDevice, or NULL if unavailable
     * @throws Throwable if the native call fails
     */
    public static MemorySegment getDefaultDevice() throws Throwable {
        return (MemorySegment) mtlCreateSystemDefaultDevice().invokeExact();
    }

    /**
     * Get the name of a Metal device.
     *
     * @param device The MTLDevice pointer
     * @return The device name as a String
     * @throws Throwable if the native call fails
     */
    public static String getDeviceName(MemorySegment device) throws Throwable {
        // Get the NSString* name property
        MemorySegment nsString = (MemorySegment) objcMsgSend().invokeExact(device, nameSelector());

        if (nsString == null || nsString.equals(MemorySegment.NULL)) {
            return "Unknown Device";
        }

        // Get UTF8String from NSString (returns const char*)
        MemorySegment utf8Ptr = (MemorySegment) objcMsgSend().invokeExact(nsString, utf8StringSelector());

        if (utf8Ptr == null || utf8Ptr.equals(MemorySegment.NULL)) {
            return "Unknown Device";
        }

        // Reinterpret with a reasonable max size and read the string
        return utf8Ptr.reinterpret(256).getString(0, StandardCharsets.UTF_8);
    }

    /**
     * Get the maximum buffer size supported by the device.
     *
     * @param device The MTLDevice pointer
     * @return The maximum buffer length in bytes
     * @throws Throwable if the native call fails
     */
    public static long getMaxBufferLength(MemorySegment device) throws Throwable {
        return (long) objcMsgSendLong().invokeExact(device, maxBufferLengthSelector());
    }

    /**
     * Get the recommended maximum working set size for the device.
     * This is the recommended maximum total size of all resources.
     *
     * @param device The MTLDevice pointer
     * @return The recommended max working set size in bytes
     * @throws Throwable if the native call fails
     */
    public static long getRecommendedMaxWorkingSetSize(MemorySegment device) throws Throwable {
        return (long) objcMsgSendLong().invokeExact(device, recommendedMaxWorkingSetSizeSelector());
    }

    /**
     * Create a new command queue for the device.
     * Command queues are used to submit command buffers to the GPU.
     *
     * @param device The MTLDevice pointer
     * @return MemorySegment pointing to the new MTLCommandQueue
     * @throws Throwable if the native call fails
     */
    public static MemorySegment createCommandQueue(MemorySegment device) throws Throwable {
        return (MemorySegment) objcMsgSend().invokeExact(device, newCommandQueueSelector());
    }

    /**
     * Create a new buffer with the specified size and options.
     *
     * @param device The MTLDevice pointer
     * @param size The size of the buffer in bytes
     * @param options Resource options (storage mode, cache mode, etc.)
     *                Use MTLResourceStorageMode* constants
     * @return MemorySegment pointing to the new MTLBuffer
     * @throws Throwable if the native call fails
     */
    public static MemorySegment createBuffer(MemorySegment device, long size, int options) throws Throwable {
        return (MemorySegment) objcMsgSendBuffer().invokeExact(
            device,
            newBufferWithLengthSelector(),
            size,
            options
        );
    }

    /**
     * Create a shared buffer (CPU and GPU accessible).
     * This is the most common buffer type for data transfer.
     *
     * @param device The MTLDevice pointer
     * @param size The size of the buffer in bytes
     * @return MemorySegment pointing to the new MTLBuffer
     * @throws Throwable if the native call fails
     */
    public static MemorySegment createSharedBuffer(MemorySegment device, long size) throws Throwable {
        return createBuffer(device, size, MTLResourceStorageModeShared);
    }

    /**
     * Create a private buffer (GPU only accessible).
     * Best performance for GPU-only data.
     *
     * @param device The MTLDevice pointer
     * @param size The size of the buffer in bytes
     * @return MemorySegment pointing to the new MTLBuffer
     * @throws Throwable if the native call fails
     */
    public static MemorySegment createPrivateBuffer(MemorySegment device, long size) throws Throwable {
        return createBuffer(device, size, MTLResourceStorageModePrivate);
    }

    /**
     * Create a managed buffer (CPU and GPU accessible with explicit sync).
     * macOS only - requires explicit synchronization with didModifyRange:.
     *
     * @param device The MTLDevice pointer
     * @param size The size of the buffer in bytes
     * @return MemorySegment pointing to the new MTLBuffer
     * @throws Throwable if the native call fails
     */
    public static MemorySegment createManagedBuffer(MemorySegment device, long size) throws Throwable {
        return createBuffer(device, size, MTLResourceStorageModeManaged);
    }

    // ========== Buffer Operations ==========

    /**
     * Get a pointer to the buffer's contents.
     * This allows direct CPU access to the buffer memory for shared/managed buffers.
     * For private buffers, this returns NULL.
     *
     * @param buffer The MTLBuffer pointer
     * @return MemorySegment pointing to the buffer contents
     * @throws Throwable if the native call fails
     */
    public static MemorySegment getBufferContents(MemorySegment buffer) throws Throwable {
        return (MemorySegment) objcMsgSend().invokeExact(buffer, contentsSelector());
    }

    /**
     * Get the length of the buffer in bytes.
     *
     * @param buffer The MTLBuffer pointer
     * @return The buffer length in bytes
     * @throws Throwable if the native call fails
     */
    public static long getBufferLength(MemorySegment buffer) throws Throwable {
        return (long) objcMsgSendLong().invokeExact(buffer, lengthSelector());
    }

    /**
     * Notify the GPU that a range of the buffer contents was modified by the CPU.
     * This is required for managed buffers before GPU reads the data.
     * For shared buffers, this is a no-op but safe to call.
     *
     * @param buffer The MTLBuffer pointer
     * @param location The starting byte offset of the modified range
     * @param length The number of bytes modified
     * @throws Throwable if the native call fails
     */
    public static void didModifyRange(MemorySegment buffer, long location, long length) throws Throwable {
        objcMsgSendRange().invokeExact(buffer, didModifyRangeSelector(), location, length);
    }

    // ========== Command Buffer Operations ==========

    // MTLCommandBufferStatus constants
    /** Command buffer is not enqueued yet */
    public static final int MTLCommandBufferStatusNotEnqueued = 0;
    /** Command buffer is enqueued */
    public static final int MTLCommandBufferStatusEnqueued = 1;
    /** Command buffer is committed for execution */
    public static final int MTLCommandBufferStatusCommitted = 2;
    /** Command buffer is scheduled for execution */
    public static final int MTLCommandBufferStatusScheduled = 3;
    /** Command buffer has completed execution successfully */
    public static final int MTLCommandBufferStatusCompleted = 4;
    /** Command buffer has failed with an error */
    public static final int MTLCommandBufferStatusError = 5;

    /**
     * Create a new command buffer from a command queue.
     * Command buffers are used to encode GPU commands.
     *
     * @param commandQueue The MTLCommandQueue pointer
     * @return MemorySegment pointing to the new MTLCommandBuffer
     * @throws Throwable if the native call fails
     */
    public static MemorySegment createCommandBuffer(MemorySegment commandQueue) throws Throwable {
        return (MemorySegment) objcMsgSend().invokeExact(commandQueue, commandBufferSelector());
    }

    /**
     * Commit a command buffer for execution.
     * After committing, no more commands can be encoded into the buffer.
     *
     * @param cmdBuffer The MTLCommandBuffer pointer
     * @throws Throwable if the native call fails
     */
    public static void commitCommandBuffer(MemorySegment cmdBuffer) throws Throwable {
        objcMsgSendVoid().invokeExact(cmdBuffer, commitSelector());
    }

    /**
     * Wait until a command buffer has finished executing.
     * Blocks the calling thread until GPU execution completes.
     *
     * @param cmdBuffer The MTLCommandBuffer pointer
     * @throws Throwable if the native call fails
     */
    public static void waitUntilCompleted(MemorySegment cmdBuffer) throws Throwable {
        objcMsgSendVoid().invokeExact(cmdBuffer, waitUntilCompletedSelector());
    }

    /**
     * Get the current status of a command buffer.
     *
     * @param cmdBuffer The MTLCommandBuffer pointer
     * @return The status code (one of MTLCommandBufferStatus* constants)
     * @throws Throwable if the native call fails
     */
    public static int getCommandBufferStatus(MemorySegment cmdBuffer) throws Throwable {
        return (int) objcMsgSendInt().invokeExact(cmdBuffer, statusSelector());
    }

    /**
     * Create a blit command encoder from a command buffer.
     * Blit encoders are used for memory operations like buffer copies.
     *
     * @param cmdBuffer The MTLCommandBuffer pointer
     * @return MemorySegment pointing to the MTLBlitCommandEncoder
     * @throws Throwable if the native call fails
     */
    public static MemorySegment createBlitCommandEncoder(MemorySegment cmdBuffer) throws Throwable {
        return (MemorySegment) objcMsgSend().invokeExact(cmdBuffer, blitCommandEncoderSelector());
    }

    /**
     * End encoding on a command encoder.
     * Must be called when done encoding commands.
     *
     * @param encoder The command encoder pointer (MTLBlitCommandEncoder, etc.)
     * @throws Throwable if the native call fails
     */
    public static void endEncoding(MemorySegment encoder) throws Throwable {
        objcMsgSendVoid().invokeExact(encoder, endEncodingSelector());
    }

    /**
     * Encode a buffer-to-buffer copy operation.
     *
     * @param encoder The MTLBlitCommandEncoder pointer
     * @param srcBuffer The source MTLBuffer pointer
     * @param srcOffset Byte offset in source buffer
     * @param dstBuffer The destination MTLBuffer pointer
     * @param dstOffset Byte offset in destination buffer
     * @param size Number of bytes to copy
     * @throws Throwable if the native call fails
     */
    public static void copyFromBuffer(MemorySegment encoder,
                                       MemorySegment srcBuffer, long srcOffset,
                                       MemorySegment dstBuffer, long dstOffset,
                                       long size) throws Throwable {
        objcMsgSendCopyBuffer().invokeExact(
            encoder,
            copyFromBufferSelector(),
            srcBuffer,
            srcOffset,
            dstBuffer,
            dstOffset,
            size
        );
    }


    // ========== Shader/Library Operations ==========

    // Additional msgSend variants for library operations

    // Variant: returns pointer, takes (id, SEL, id, id) - for newLibraryWithURL:error:
    private static volatile MethodHandle msgSendLibraryURLHandle;
    private static final FunctionDescriptor MSG_SEND_LIBRARY_URL_DESC = FunctionDescriptor.of(
        ValueLayout.ADDRESS,    // return: id (MTLLibrary)
        ValueLayout.ADDRESS,    // self: id (MTLDevice)
        ValueLayout.ADDRESS,    // _cmd: SEL
        ValueLayout.ADDRESS,    // url: NSURL*
        ValueLayout.ADDRESS     // error: NSError** (pointer to pointer)
    );

    /**
     * Get handle for objc_msgSend for library loading with URL.
     */
    public static MethodHandle objcMsgSendLibraryURL() {
        if (msgSendLibraryURLHandle == null) {
            synchronized (MetalDevice.class) {
                if (msgSendLibraryURLHandle == null) {
                    MemorySegment addr = objcRuntime().find("objc_msgSend")
                        .orElseThrow(() -> new RuntimeException("objc_msgSend not found"));
                    msgSendLibraryURLHandle = linker().downcallHandle(addr, MSG_SEND_LIBRARY_URL_DESC);
                }
            }
        }
        return msgSendLibraryURLHandle;
    }

    // Variant: returns pointer, takes (id, SEL, id) - for newFunctionWithName:
    private static volatile MethodHandle msgSendFunctionHandle;
    private static final FunctionDescriptor MSG_SEND_FUNCTION_DESC = FunctionDescriptor.of(
        ValueLayout.ADDRESS,    // return: id (MTLFunction)
        ValueLayout.ADDRESS,    // self: id (MTLLibrary)
        ValueLayout.ADDRESS,    // _cmd: SEL
        ValueLayout.ADDRESS     // name: NSString*
    );

    /**
     * Get handle for objc_msgSend for function retrieval.
     */
    public static MethodHandle objcMsgSendFunction() {
        if (msgSendFunctionHandle == null) {
            synchronized (MetalDevice.class) {
                if (msgSendFunctionHandle == null) {
                    MemorySegment addr = objcRuntime().find("objc_msgSend")
                        .orElseThrow(() -> new RuntimeException("objc_msgSend not found"));
                    msgSendFunctionHandle = linker().downcallHandle(addr, MSG_SEND_FUNCTION_DESC);
                }
            }
        }
        return msgSendFunctionHandle;
    }

    // Variant: returns pointer, takes (id, SEL, id, id) - for newComputePipelineStateWithFunction:error:
    private static volatile MethodHandle msgSendPipelineHandle;
    private static final FunctionDescriptor MSG_SEND_PIPELINE_DESC = FunctionDescriptor.of(
        ValueLayout.ADDRESS,    // return: id (MTLComputePipelineState)
        ValueLayout.ADDRESS,    // self: id (MTLDevice)
        ValueLayout.ADDRESS,    // _cmd: SEL
        ValueLayout.ADDRESS,    // function: id (MTLFunction)
        ValueLayout.ADDRESS     // error: NSError**
    );

    /**
     * Get handle for objc_msgSend for pipeline creation.
     */
    public static MethodHandle objcMsgSendPipeline() {
        if (msgSendPipelineHandle == null) {
            synchronized (MetalDevice.class) {
                if (msgSendPipelineHandle == null) {
                    MemorySegment addr = objcRuntime().find("objc_msgSend")
                        .orElseThrow(() -> new RuntimeException("objc_msgSend not found"));
                    msgSendPipelineHandle = linker().downcallHandle(addr, MSG_SEND_PIPELINE_DESC);
                }
            }
        }
        return msgSendPipelineHandle;
    }

    // Variant: returns pointer, takes (id, SEL, id, id, id) - for setComputePipelineState and buffer bindings
    private static volatile MethodHandle msgSendSetPipelineHandle;
    private static final FunctionDescriptor MSG_SEND_SET_PIPELINE_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,    // self: id (MTLComputeCommandEncoder)
        ValueLayout.ADDRESS,    // _cmd: SEL
        ValueLayout.ADDRESS     // pipeline: id (MTLComputePipelineState)
    );

    /**
     * Get handle for objc_msgSend for setting compute pipeline state.
     */
    public static MethodHandle objcMsgSendSetPipeline() {
        if (msgSendSetPipelineHandle == null) {
            synchronized (MetalDevice.class) {
                if (msgSendSetPipelineHandle == null) {
                    MemorySegment addr = objcRuntime().find("objc_msgSend")
                        .orElseThrow(() -> new RuntimeException("objc_msgSend not found"));
                    msgSendSetPipelineHandle = linker().downcallHandle(addr, MSG_SEND_SET_PIPELINE_DESC);
                }
            }
        }
        return msgSendSetPipelineHandle;
    }

    // Variant: void return, takes (id, SEL, id, long, long) - for setBuffer:offset:atIndex:
    private static volatile MethodHandle msgSendSetBufferHandle;
    private static final FunctionDescriptor MSG_SEND_SET_BUFFER_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,    // self: id (MTLComputeCommandEncoder)
        ValueLayout.ADDRESS,    // _cmd: SEL
        ValueLayout.ADDRESS,    // buffer: id (MTLBuffer)
        ValueLayout.JAVA_LONG,  // offset: NSUInteger
        ValueLayout.JAVA_LONG   // index: NSUInteger
    );

    /**
     * Get handle for objc_msgSend for setting buffer at index.
     */
    public static MethodHandle objcMsgSendSetBuffer() {
        if (msgSendSetBufferHandle == null) {
            synchronized (MetalDevice.class) {
                if (msgSendSetBufferHandle == null) {
                    MemorySegment addr = objcRuntime().find("objc_msgSend")
                        .orElseThrow(() -> new RuntimeException("objc_msgSend not found"));
                    msgSendSetBufferHandle = linker().downcallHandle(addr, MSG_SEND_SET_BUFFER_DESC);
                }
            }
        }
        return msgSendSetBufferHandle;
    }

    // MTLSize layout for thread group dispatch
    // MTLSize is struct { NSUInteger width; NSUInteger height; NSUInteger depth; }
    public static final StructLayout MTL_SIZE_LAYOUT = MemoryLayout.structLayout(
        ValueLayout.JAVA_LONG.withName("width"),
        ValueLayout.JAVA_LONG.withName("height"),
        ValueLayout.JAVA_LONG.withName("depth")
    );

    // Variant for dispatchThreads:threadsPerThreadgroup: which takes MTLSize by value
    private static volatile MethodHandle msgSendDispatchHandle;
    private static final FunctionDescriptor MSG_SEND_DISPATCH_DESC = FunctionDescriptor.ofVoid(
        ValueLayout.ADDRESS,    // self: id (MTLComputeCommandEncoder)
        ValueLayout.ADDRESS,    // _cmd: SEL
        MTL_SIZE_LAYOUT,        // gridSize: MTLSize (by value)
        MTL_SIZE_LAYOUT         // threadgroupSize: MTLSize (by value)
    );

    /**
     * Get handle for objc_msgSend for dispatch threads.
     */
    public static MethodHandle objcMsgSendDispatch() {
        if (msgSendDispatchHandle == null) {
            synchronized (MetalDevice.class) {
                if (msgSendDispatchHandle == null) {
                    MemorySegment addr = objcRuntime().find("objc_msgSend")
                        .orElseThrow(() -> new RuntimeException("objc_msgSend not found"));
                    msgSendDispatchHandle = linker().downcallHandle(addr, MSG_SEND_DISPATCH_DESC);
                }
            }
        }
        return msgSendDispatchHandle;
    }

    // ========== Library/Shader Selectors ==========

    private static volatile MemorySegment newLibraryWithURLSelector;
    private static volatile MemorySegment newFunctionWithNameSelector;
    private static volatile MemorySegment newComputePipelineStateSelector;
    private static volatile MemorySegment computeCommandEncoderSelector;
    private static volatile MemorySegment setComputePipelineStateSelector;
    private static volatile MemorySegment setBufferSelector;
    private static volatile MemorySegment dispatchThreadsSelector;
    private static volatile MemorySegment maxTotalThreadsPerThreadgroupSelector;
    private static volatile MemorySegment threadExecutionWidthSelector;

    /**
     * Get selector for "newLibraryWithURL:error:" method.
     */
    public static MemorySegment newLibraryWithURLSelector() throws Throwable {
        if (newLibraryWithURLSelector == null) {
            synchronized (MetalDevice.class) {
                if (newLibraryWithURLSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("newLibraryWithURL:error:", StandardCharsets.UTF_8);
                        newLibraryWithURLSelector = (MemorySegment) selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return newLibraryWithURLSelector;
    }

    /**
     * Get selector for "newFunctionWithName:" method.
     */
    public static MemorySegment newFunctionWithNameSelector() throws Throwable {
        if (newFunctionWithNameSelector == null) {
            synchronized (MetalDevice.class) {
                if (newFunctionWithNameSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("newFunctionWithName:", StandardCharsets.UTF_8);
                        newFunctionWithNameSelector = (MemorySegment) selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return newFunctionWithNameSelector;
    }

    /**
     * Get selector for "newComputePipelineStateWithFunction:error:" method.
     */
    public static MemorySegment newComputePipelineStateSelector() throws Throwable {
        if (newComputePipelineStateSelector == null) {
            synchronized (MetalDevice.class) {
                if (newComputePipelineStateSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("newComputePipelineStateWithFunction:error:", StandardCharsets.UTF_8);
                        newComputePipelineStateSelector = (MemorySegment) selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return newComputePipelineStateSelector;
    }

    /**
     * Get selector for "computeCommandEncoder" method on MTLCommandBuffer.
     */
    public static MemorySegment computeCommandEncoderSelector() throws Throwable {
        if (computeCommandEncoderSelector == null) {
            synchronized (MetalDevice.class) {
                if (computeCommandEncoderSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("computeCommandEncoder", StandardCharsets.UTF_8);
                        computeCommandEncoderSelector = (MemorySegment) selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return computeCommandEncoderSelector;
    }

    /**
     * Get selector for "setComputePipelineState:" method.
     */
    public static MemorySegment setComputePipelineStateSelector() throws Throwable {
        if (setComputePipelineStateSelector == null) {
            synchronized (MetalDevice.class) {
                if (setComputePipelineStateSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("setComputePipelineState:", StandardCharsets.UTF_8);
                        setComputePipelineStateSelector = (MemorySegment) selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return setComputePipelineStateSelector;
    }

    /**
     * Get selector for "setBuffer:offset:atIndex:" method.
     */
    public static MemorySegment setBufferSelector() throws Throwable {
        if (setBufferSelector == null) {
            synchronized (MetalDevice.class) {
                if (setBufferSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("setBuffer:offset:atIndex:", StandardCharsets.UTF_8);
                        setBufferSelector = (MemorySegment) selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return setBufferSelector;
    }

    /**
     * Get selector for "dispatchThreads:threadsPerThreadgroup:" method.
     */
    public static MemorySegment dispatchThreadsSelector() throws Throwable {
        if (dispatchThreadsSelector == null) {
            synchronized (MetalDevice.class) {
                if (dispatchThreadsSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("dispatchThreads:threadsPerThreadgroup:", StandardCharsets.UTF_8);
                        dispatchThreadsSelector = (MemorySegment) selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return dispatchThreadsSelector;
    }

    /**
     * Get selector for "maxTotalThreadsPerThreadgroup" property.
     */
    public static MemorySegment maxTotalThreadsPerThreadgroupSelector() throws Throwable {
        if (maxTotalThreadsPerThreadgroupSelector == null) {
            synchronized (MetalDevice.class) {
                if (maxTotalThreadsPerThreadgroupSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("maxTotalThreadsPerThreadgroup", StandardCharsets.UTF_8);
                        maxTotalThreadsPerThreadgroupSelector = (MemorySegment) selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return maxTotalThreadsPerThreadgroupSelector;
    }

    /**
     * Get selector for "threadExecutionWidth" property.
     */
    public static MemorySegment threadExecutionWidthSelector() throws Throwable {
        if (threadExecutionWidthSelector == null) {
            synchronized (MetalDevice.class) {
                if (threadExecutionWidthSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("threadExecutionWidth", StandardCharsets.UTF_8);
                        threadExecutionWidthSelector = (MemorySegment) selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return threadExecutionWidthSelector;
    }

    // ========== NSURL Creation ==========

    private static volatile MemorySegment nsurlClass;
    private static volatile MemorySegment fileURLWithPathSelector;

    /**
     * Get the NSURL class object.
     */
    public static MemorySegment nsurlClass() throws Throwable {
        if (nsurlClass == null) {
            synchronized (MetalDevice.class) {
                if (nsurlClass == null) {
                    // objc_getClass("NSURL")
                    MethodHandle getClass = linker().downcallHandle(
                        objcRuntime().find("objc_getClass")
                            .orElseThrow(() -> new RuntimeException("objc_getClass not found")),
                        FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS)
                    );
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment className = arena.allocateFrom("NSURL", StandardCharsets.UTF_8);
                        nsurlClass = (MemorySegment) getClass.invokeExact(className);
                    }
                }
            }
        }
        return nsurlClass;
    }

    /**
     * Get selector for "fileURLWithPath:" class method.
     */
    public static MemorySegment fileURLWithPathSelector() throws Throwable {
        if (fileURLWithPathSelector == null) {
            synchronized (MetalDevice.class) {
                if (fileURLWithPathSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("fileURLWithPath:", StandardCharsets.UTF_8);
                        fileURLWithPathSelector = (MemorySegment) selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return fileURLWithPathSelector;
    }

    // ========== NSString Creation ==========

    private static volatile MemorySegment nsstringClass;
    private static volatile MemorySegment stringWithUTF8StringSelector;

    /**
     * Get the NSString class object.
     */
    public static MemorySegment nsstringClass() throws Throwable {
        if (nsstringClass == null) {
            synchronized (MetalDevice.class) {
                if (nsstringClass == null) {
                    MethodHandle getClass = linker().downcallHandle(
                        objcRuntime().find("objc_getClass")
                            .orElseThrow(() -> new RuntimeException("objc_getClass not found")),
                        FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS)
                    );
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment className = arena.allocateFrom("NSString", StandardCharsets.UTF_8);
                        nsstringClass = (MemorySegment) getClass.invokeExact(className);
                    }
                }
            }
        }
        return nsstringClass;
    }

    /**
     * Get selector for "stringWithUTF8String:" class method.
     */
    public static MemorySegment stringWithUTF8StringSelector() throws Throwable {
        if (stringWithUTF8StringSelector == null) {
            synchronized (MetalDevice.class) {
                if (stringWithUTF8StringSelector == null) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment nameStr = arena.allocateFrom("stringWithUTF8String:", StandardCharsets.UTF_8);
                        stringWithUTF8StringSelector = (MemorySegment) selRegisterName().invokeExact(nameStr);
                    }
                }
            }
        }
        return stringWithUTF8StringSelector;
    }

    /**
     * Create an NSString from a Java String.
     *
     * @param arena Arena for memory allocation
     * @param str The Java string
     * @return MemorySegment pointing to the NSString
     * @throws Throwable if the native call fails
     */
    public static MemorySegment createNSString(Arena arena, String str) throws Throwable {
        MemorySegment utf8Str = arena.allocateFrom(str, StandardCharsets.UTF_8);
        return (MemorySegment) objcMsgSendFunction().invokeExact(
            nsstringClass(),
            stringWithUTF8StringSelector(),
            utf8Str
        );
    }

    /**
     * Create an NSURL from a file path.
     *
     * @param arena Arena for memory allocation
     * @param path The file path
     * @return MemorySegment pointing to the NSURL
     * @throws Throwable if the native call fails
     */
    public static MemorySegment createFileURL(Arena arena, String path) throws Throwable {
        MemorySegment nsString = createNSString(arena, path);
        return (MemorySegment) objcMsgSendFunction().invokeExact(
            nsurlClass(),
            fileURLWithPathSelector(),
            nsString
        );
    }

    // ========== Public Shader API ==========

    /**
     * Load a compiled Metal library from a file path.
     * The file should be a .metallib file compiled from Metal shader source.
     *
     * @param device The MTLDevice pointer
     * @param path Absolute path to the .metallib file
     * @return MemorySegment pointing to the MTLLibrary, or NULL on error
     * @throws Throwable if the native call fails
     */
    public static MemorySegment loadLibraryFromFile(MemorySegment device, String path) throws Throwable {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment url = createFileURL(arena, path);
            // Allocate error pointer (starts as NULL)
            MemorySegment errorPtr = arena.allocate(ValueLayout.ADDRESS);
            errorPtr.set(ValueLayout.ADDRESS, 0, MemorySegment.NULL);

            MemorySegment library = (MemorySegment) objcMsgSendLibraryURL().invokeExact(
                device,
                newLibraryWithURLSelector(),
                url,
                errorPtr
            );

            if (library == null || library.equals(MemorySegment.NULL)) {
                MemorySegment error = errorPtr.get(ValueLayout.ADDRESS, 0);
                if (!error.equals(MemorySegment.NULL)) {
                    // Get error description for better error messages
                    throw new RuntimeException("Failed to load Metal library from: " + path);
                }
            }

            return library;
        }
    }

    /**
     * Get a compute function from a Metal library by name.
     *
     * @param library The MTLLibrary pointer
     * @param functionName Name of the kernel function
     * @return MemorySegment pointing to the MTLFunction, or NULL if not found
     * @throws Throwable if the native call fails
     */
    public static MemorySegment getFunction(MemorySegment library, String functionName) throws Throwable {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment nsName = createNSString(arena, functionName);
            return (MemorySegment) objcMsgSendFunction().invokeExact(
                library,
                newFunctionWithNameSelector(),
                nsName
            );
        }
    }

    /**
     * Create a compute pipeline state from a function.
     * The pipeline state encapsulates the compiled kernel and is used for dispatching.
     *
     * @param device The MTLDevice pointer
     * @param function The MTLFunction pointer (from getFunction)
     * @return MemorySegment pointing to the MTLComputePipelineState
     * @throws Throwable if the native call fails
     */
    public static MemorySegment createComputePipeline(MemorySegment device, MemorySegment function) throws Throwable {
        try (Arena arena = Arena.ofConfined()) {
            // Allocate error pointer
            MemorySegment errorPtr = arena.allocate(ValueLayout.ADDRESS);
            errorPtr.set(ValueLayout.ADDRESS, 0, MemorySegment.NULL);

            MemorySegment pipeline = (MemorySegment) objcMsgSendPipeline().invokeExact(
                device,
                newComputePipelineStateSelector(),
                function,
                errorPtr
            );

            if (pipeline == null || pipeline.equals(MemorySegment.NULL)) {
                throw new RuntimeException("Failed to create compute pipeline state");
            }

            return pipeline;
        }
    }

    /**
     * Get the maximum total threads per threadgroup for a compute pipeline.
     *
     * @param pipeline The MTLComputePipelineState pointer
     * @return The maximum threads per threadgroup
     * @throws Throwable if the native call fails
     */
    public static long getMaxTotalThreadsPerThreadgroup(MemorySegment pipeline) throws Throwable {
        return (long) objcMsgSendLong().invokeExact(pipeline, maxTotalThreadsPerThreadgroupSelector());
    }

    /**
     * Get the thread execution width for a compute pipeline.
     * This is the SIMD width (typically 32 on Apple GPUs).
     *
     * @param pipeline The MTLComputePipelineState pointer
     * @return The thread execution width
     * @throws Throwable if the native call fails
     */
    public static long getThreadExecutionWidth(MemorySegment pipeline) throws Throwable {
        return (long) objcMsgSendLong().invokeExact(pipeline, threadExecutionWidthSelector());
    }

    /**
     * Create a compute command encoder from a command buffer.
     *
     * @param cmdBuffer The MTLCommandBuffer pointer
     * @return MemorySegment pointing to the MTLComputeCommandEncoder
     * @throws Throwable if the native call fails
     */
    public static MemorySegment createComputeCommandEncoder(MemorySegment cmdBuffer) throws Throwable {
        return (MemorySegment) objcMsgSend().invokeExact(cmdBuffer, computeCommandEncoderSelector());
    }

    /**
     * Set the compute pipeline state on an encoder.
     *
     * @param encoder The MTLComputeCommandEncoder pointer
     * @param pipeline The MTLComputePipelineState pointer
     * @throws Throwable if the native call fails
     */
    public static void setComputePipelineState(MemorySegment encoder, MemorySegment pipeline) throws Throwable {
        objcMsgSendSetPipeline().invokeExact(encoder, setComputePipelineStateSelector(), pipeline);
    }

    /**
     * Set a buffer binding for a compute shader.
     *
     * @param encoder The MTLComputeCommandEncoder pointer
     * @param buffer The MTLBuffer pointer
     * @param offset Byte offset into the buffer
     * @param index The buffer index (matches buffer(N) in shader)
     * @throws Throwable if the native call fails
     */
    public static void setBuffer(MemorySegment encoder, MemorySegment buffer, long offset, long index) throws Throwable {
        objcMsgSendSetBuffer().invokeExact(encoder, setBufferSelector(), buffer, offset, index);
    }

    /**
     * Dispatch compute threads.
     * Uses dispatchThreads:threadsPerThreadgroup: which is available on macOS 10.14+.
     *
     * @param encoder The MTLComputeCommandEncoder pointer
     * @param gridSizeX Number of threads in X dimension
     * @param gridSizeY Number of threads in Y dimension
     * @param gridSizeZ Number of threads in Z dimension
     * @param threadgroupSizeX Threads per threadgroup in X
     * @param threadgroupSizeY Threads per threadgroup in Y
     * @param threadgroupSizeZ Threads per threadgroup in Z
     * @throws Throwable if the native call fails
     */
    public static void dispatchThreads(MemorySegment encoder,
                                        long gridSizeX, long gridSizeY, long gridSizeZ,
                                        long threadgroupSizeX, long threadgroupSizeY, long threadgroupSizeZ) throws Throwable {
        try (Arena arena = Arena.ofConfined()) {
            // Allocate MTLSize structs
            MemorySegment gridSize = arena.allocate(MTL_SIZE_LAYOUT);
            gridSize.set(ValueLayout.JAVA_LONG, 0, gridSizeX);
            gridSize.set(ValueLayout.JAVA_LONG, 8, gridSizeY);
            gridSize.set(ValueLayout.JAVA_LONG, 16, gridSizeZ);

            MemorySegment threadgroupSize = arena.allocate(MTL_SIZE_LAYOUT);
            threadgroupSize.set(ValueLayout.JAVA_LONG, 0, threadgroupSizeX);
            threadgroupSize.set(ValueLayout.JAVA_LONG, 8, threadgroupSizeY);
            threadgroupSize.set(ValueLayout.JAVA_LONG, 16, threadgroupSizeZ);

            objcMsgSendDispatch().invokeExact(
                encoder,
                dispatchThreadsSelector(),
                gridSize,
                threadgroupSize
            );
        }
    }

    /**
     * Helper to dispatch 1D compute threads with automatic threadgroup sizing.
     * Calculates optimal threadgroup size based on pipeline properties.
     *
     * @param encoder The MTLComputeCommandEncoder pointer
     * @param pipeline The MTLComputePipelineState pointer (for getting execution width)
     * @param elementCount Total number of elements to process
     * @throws Throwable if the native call fails
     */
    public static void dispatch1D(MemorySegment encoder, MemorySegment pipeline, long elementCount) throws Throwable {
        long threadWidth = getThreadExecutionWidth(pipeline);
        long maxThreads = getMaxTotalThreadsPerThreadgroup(pipeline);
        // Use thread width or max threads, whichever is smaller
        long threadgroupSize = Math.min(threadWidth, Math.min(maxThreads, 256));
        dispatchThreads(encoder, elementCount, 1, 1, threadgroupSize, 1, 1);
    }

    // Prevent instantiation
    private MetalDevice() {
    }
}
