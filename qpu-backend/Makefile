CC ?= cc
CFLAGS ?= -O3 -Wall -Wextra
all: liblisplighter_qpu.so smoke
liblisplighter_qpu.so: qpu.c sgemm-kernel.h sgemm-contiguous-kernel.h
	$(CC) $(CFLAGS) -shared -fPIC qpu.c -o $@
smoke: smoke.c liblisplighter_qpu.so
	$(CC) $(CFLAGS) -ffp-contract=off smoke.c -L. -Wl,-rpath,'$$ORIGIN' -llisplighter_qpu -lm -o $@
test: all
	./smoke
	./smoke --resident
clean:
	rm -f liblisplighter_qpu.so smoke
.PHONY: all test clean
