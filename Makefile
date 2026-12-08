CXX ?= g++
CXXFLAGS ?= -O3 -funroll-loops -std=c++17 -Wall -Wextra -Wpedantic
LDFLAGS ?=

# -march=native enables the AVX2 int8 kernel when the host has it; the scalar
# fallback compiles everywhere else.
ifeq ($(origin CXXFLAGS), environment)
else
CXXFLAGS += -march=native
endif

SRC := src/main.cpp src/model.cpp
HDR := src/model.h

dorm: $(SRC) $(HDR)
	$(CXX) $(CXXFLAGS) $(SRC) -o $@ $(LDFLAGS)

.PHONY: clean check
clean:
	rm -f dorm

check: dorm
	./dorm -m model/demo26m.bin -p "The capital of France is" -n 16 --greedy --stats
