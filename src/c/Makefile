# Metal Matrix C Bridge Makefile
# Builds libaccelbridge.dylib for Apple Accelerate framework integration

CC = clang
CFLAGS = -shared -fPIC -O2 -Wall
FRAMEWORKS = -framework Accelerate
DEFINES = -DACCELERATE_NEW_LAPACK

# Output library
TARGET = libaccelbridge.dylib

# Source files
SOURCES = accelbridge.c

# Default target
all: $(TARGET)

$(TARGET): $(SOURCES) accelbridge.h
	$(CC) $(CFLAGS) $(FRAMEWORKS) $(DEFINES) -o $@ $(SOURCES)
	@echo "Built $(TARGET)"

# Clean build artifacts
clean:
	rm -f $(TARGET)

# Install to standard location (for development)
install: $(TARGET)
	cp $(TARGET) /usr/local/lib/
	@echo "Installed $(TARGET) to /usr/local/lib/"

# Test the library loads correctly
test: $(TARGET)
	@echo "Testing library load..."
	@otool -L $(TARGET)
	@echo "Library symbols:"
	@nm -g $(TARGET) | grep -E "^[0-9a-f]+ T"

# Show library info
info: $(TARGET)
	@file $(TARGET)
	@otool -L $(TARGET)

.PHONY: all clean install test info
