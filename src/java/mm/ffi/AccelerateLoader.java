package mm.ffi;

import java.lang.foreign.*;
import java.lang.invoke.MethodHandle;
import java.nio.file.Path;
import java.util.Optional;

/**
 * Loader for Apple Accelerate framework and custom bridge library.
 * Uses Java 21+ Foreign Function & Memory API.
 */
public class AccelerateLoader {

    private static volatile SymbolLookup accelerateLookup;
    private static volatile SymbolLookup bridgeLookup;
    private static volatile Linker linker;

    // Flag to track if Accelerate was loaded via System.loadLibrary
    private static volatile boolean accelerateLoaded = false;

    private static final String[] BRIDGE_PATHS = {
        "./src/c/libaccelbridge.dylib",
        "./libaccelbridge.dylib",
        "/usr/local/lib/libaccelbridge.dylib"
    };

    /**
     * Get the native linker instance.
     */
    public static Linker linker() {
        if (linker == null) {
            synchronized (AccelerateLoader.class) {
                if (linker == null) {
                    linker = Linker.nativeLinker();
                }
            }
        }
        return linker;
    }

    /**
     * Get symbol lookup for Apple Accelerate framework.
     * Provides access to BLAS, LAPACK, vDSP, vForce functions.
     *
     * On modern macOS (11+), system frameworks are in the dyld shared cache
     * and must be loaded via the linker's default lookup.
     */
    public static SymbolLookup accelerate() {
        if (accelerateLookup == null) {
            synchronized (AccelerateLoader.class) {
                if (accelerateLookup == null) {
                    // On macOS Big Sur+, system frameworks are in dyld cache
                    // Use the linker's default lookup which includes the cache
                    accelerateLookup = linker().defaultLookup();
                }
            }
        }
        return accelerateLookup;
    }

    /**
     * Get symbol lookup for custom bridge library (libaccelbridge.dylib).
     * Provides wrapper functions for complex BLAS/LAPACK calls.
     */
    public static SymbolLookup bridge() {
        if (bridgeLookup == null) {
            synchronized (AccelerateLoader.class) {
                if (bridgeLookup == null) {
                    bridgeLookup = loadLibrary(BRIDGE_PATHS, "accelbridge");
                }
            }
        }
        return bridgeLookup;
    }

    /**
     * Combined lookup that searches both libraries.
     */
    public static SymbolLookup combined() {
        return name -> {
            Optional<MemorySegment> result = bridge().find(name);
            if (result.isPresent()) {
                return result;
            }
            return accelerate().find(name);
        };
    }

    /**
     * Look up a symbol by name, searching both libraries.
     */
    public static MemorySegment findSymbol(String name) {
        return combined().find(name)
            .orElseThrow(() -> new RuntimeException("Symbol not found: " + name));
    }

    /**
     * Create a downcall handle for a native function.
     */
    public static MethodHandle downcall(String name, FunctionDescriptor descriptor) {
        MemorySegment addr = findSymbol(name);
        return linker().downcallHandle(addr, descriptor);
    }

    /**
     * Create a downcall handle with specific linker options.
     */
    public static MethodHandle downcall(String name, FunctionDescriptor descriptor,
                                        Linker.Option... options) {
        MemorySegment addr = findSymbol(name);
        return linker().downcallHandle(addr, descriptor, options);
    }

    /**
     * Check if Accelerate/CBLAS functionality is available.
     * Uses the combined lookup which includes the bridge library that
     * brings in Accelerate framework symbols as dependencies.
     */
    public static boolean isAccelerateAvailable() {
        try {
            // Use combined lookup - bridge library loads Accelerate as dependency
            return combined().find("cblas_ddot").isPresent();
        } catch (Exception e) {
            return false;
        }
    }

    /**
     * Check if bridge library is available.
     */
    public static boolean isBridgeAvailable() {
        try {
            bridge();
            return true;
        } catch (Exception e) {
            return false;
        }
    }

    // Private helper to load library from multiple paths
    private static SymbolLookup loadLibrary(String[] paths, String name) {
        for (String path : paths) {
            try {
                Path libPath = Path.of(path);
                if (libPath.toFile().exists()) {
                    return SymbolLookup.libraryLookup(libPath, Arena.global());
                }
            } catch (Exception e) {
                // Try next path
            }
        }
        // Try system library lookup as fallback
        try {
            return SymbolLookup.libraryLookup(name, Arena.global());
        } catch (Exception e) {
            throw new RuntimeException("Could not load " + name + " library from any path", e);
        }
    }
}
