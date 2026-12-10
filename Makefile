CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -g -Wall -Wextra -Iinclude -mavx2
LDFLAGS ?= -pthread

SRC := src/float16.cpp src/stats.cpp src/accumulator.cpp
OBJ := $(SRC:.cpp=.o)

.PHONY: all test bench clean

all: test_correctness bench_runner

test: test_correctness
	./test_correctness

test_correctness: $(OBJ) tests/test_correctness.cpp
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

bench: bench_runner

bench_runner: $(OBJ) bench/bench.cpp
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(OBJ) test_correctness bench_runner
