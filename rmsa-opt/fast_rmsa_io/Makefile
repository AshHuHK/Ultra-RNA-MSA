CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -pthread

all: fast_rmsa_io_v2 append_w2

fast_rmsa_io_v2: fast_rmsa_io_v2.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

append_w2: append_w2.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

clean:
	rm -f fast_rmsa_io_v2 append_w2

.PHONY: all clean
