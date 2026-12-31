CC ?= cc
GLSLANG ?= glslangValidator
CPPFLAGS ?=
CFLAGS ?= -O3 -Wall -Wextra
LDLIBS ?= -lvulkan
SPIRV = $(patsubst shaders/%.comp,shaders/%.spv,$(wildcard shaders/*.comp))
all: libresident_vulkan.so $(SPIRV)
libresident_vulkan.so: resident.c shared-qpu.c shared-qpu.h sgemm-overwrite-kernel.h sgemm-batched-kernel.h sgemm-prefetch-kernel.h sgemm-batch-prefetch-kernel.h
	$(CC) $(CPPFLAGS) $(CFLAGS) -shared -fPIC resident.c shared-qpu.c -o $@ $(LDLIBS)
shaders/%.spv: shaders/%.comp
	$(GLSLANG) -V --target-env vulkan1.1 $< -o $@
clean:
	rm -f libresident_vulkan.so $(SPIRV) smoke
.PHONY: all clean

test: all
	python3 smoke.py
	python3 gather-smoke.py
	python3 shared-smoke.py
	python3 batch-smoke.py
	python3 adaptive-smoke.py
.PHONY: test
