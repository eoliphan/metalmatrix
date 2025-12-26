package mm.ffi;

import java.lang.foreign.*;

/**
 * Common ValueLayout constants and layout helpers for FFM API usage.
 * Provides convenient access to primitive layouts and utility methods
 * for creating compound layouts (sequences and structs).
 *
 * Uses Java 21+ Foreign Function & Memory API.
 */
public final class TypeLayouts {

    // Prevent instantiation
    private TypeLayouts() {}

    // ========== Primitive Value Layouts ==========

    /**
     * Layout for native double (8 bytes, IEEE 754 double-precision).
     */
    public static final ValueLayout.OfDouble JAVA_DOUBLE = ValueLayout.JAVA_DOUBLE;

    /**
     * Layout for native float (4 bytes, IEEE 754 single-precision).
     */
    public static final ValueLayout.OfFloat JAVA_FLOAT = ValueLayout.JAVA_FLOAT;

    /**
     * Layout for native int (4 bytes, signed 32-bit integer).
     */
    public static final ValueLayout.OfInt JAVA_INT = ValueLayout.JAVA_INT;

    /**
     * Layout for native long (8 bytes, signed 64-bit integer).
     */
    public static final ValueLayout.OfLong JAVA_LONG = ValueLayout.JAVA_LONG;

    /**
     * Layout for native pointers/addresses (platform-dependent size).
     */
    public static final AddressLayout ADDRESS = ValueLayout.ADDRESS;

    // ========== Additional Primitive Layouts ==========

    /**
     * Layout for native byte (1 byte, signed 8-bit integer).
     */
    public static final ValueLayout.OfByte JAVA_BYTE = ValueLayout.JAVA_BYTE;

    /**
     * Layout for native short (2 bytes, signed 16-bit integer).
     */
    public static final ValueLayout.OfShort JAVA_SHORT = ValueLayout.JAVA_SHORT;

    /**
     * Layout for native char (2 bytes, UTF-16 code unit).
     */
    public static final ValueLayout.OfChar JAVA_CHAR = ValueLayout.JAVA_CHAR;

    /**
     * Layout for native boolean (1 byte).
     */
    public static final ValueLayout.OfBoolean JAVA_BOOLEAN = ValueLayout.JAVA_BOOLEAN;

    // ========== Helper Methods ==========

    /**
     * Create a sequence layout for an array of elements.
     *
     * @param elementCount Number of elements in the array
     * @param elementLayout Layout of each element
     * @return A SequenceLayout representing the array
     */
    public static SequenceLayout sequenceLayout(long elementCount, MemoryLayout elementLayout) {
        return MemoryLayout.sequenceLayout(elementCount, elementLayout);
    }

    /**
     * Create a sequence layout for an array of doubles.
     *
     * @param elementCount Number of doubles in the array
     * @return A SequenceLayout for double[]
     */
    public static SequenceLayout doubleArray(long elementCount) {
        return MemoryLayout.sequenceLayout(elementCount, JAVA_DOUBLE);
    }

    /**
     * Create a sequence layout for an array of floats.
     *
     * @param elementCount Number of floats in the array
     * @return A SequenceLayout for float[]
     */
    public static SequenceLayout floatArray(long elementCount) {
        return MemoryLayout.sequenceLayout(elementCount, JAVA_FLOAT);
    }

    /**
     * Create a sequence layout for an array of ints.
     *
     * @param elementCount Number of ints in the array
     * @return A SequenceLayout for int[]
     */
    public static SequenceLayout intArray(long elementCount) {
        return MemoryLayout.sequenceLayout(elementCount, JAVA_INT);
    }

    /**
     * Create a sequence layout for an array of longs.
     *
     * @param elementCount Number of longs in the array
     * @return A SequenceLayout for long[]
     */
    public static SequenceLayout longArray(long elementCount) {
        return MemoryLayout.sequenceLayout(elementCount, JAVA_LONG);
    }

    /**
     * Create a struct layout from the given member layouts.
     * Members are laid out sequentially with appropriate padding for alignment.
     *
     * @param elements The member layouts
     * @return A StructLayout representing the struct
     */
    public static StructLayout structLayout(MemoryLayout... elements) {
        return MemoryLayout.structLayout(elements);
    }

    /**
     * Create a union layout from the given member layouts.
     * All members share the same starting address; size is the maximum member size.
     *
     * @param elements The member layouts
     * @return A UnionLayout representing the union
     */
    public static UnionLayout unionLayout(MemoryLayout... elements) {
        return MemoryLayout.unionLayout(elements);
    }

    /**
     * Create padding of the specified byte size.
     * Useful for aligning struct members.
     *
     * @param byteSize Number of padding bytes
     * @return A PaddingLayout of the specified size
     */
    public static PaddingLayout paddingLayout(long byteSize) {
        return MemoryLayout.paddingLayout(byteSize);
    }

    /**
     * Get the byte size of a layout.
     *
     * @param layout The layout to measure
     * @return Size in bytes
     */
    public static long sizeOf(MemoryLayout layout) {
        return layout.byteSize();
    }

    /**
     * Get the byte size of a double.
     */
    public static long sizeOfDouble() {
        return JAVA_DOUBLE.byteSize();
    }

    /**
     * Get the byte size of a float.
     */
    public static long sizeOfFloat() {
        return JAVA_FLOAT.byteSize();
    }

    /**
     * Get the byte size of an int.
     */
    public static long sizeOfInt() {
        return JAVA_INT.byteSize();
    }

    /**
     * Get the byte size of a long.
     */
    public static long sizeOfLong() {
        return JAVA_LONG.byteSize();
    }

    /**
     * Get the byte size of an address/pointer.
     */
    public static long sizeOfAddress() {
        return ADDRESS.byteSize();
    }
}
