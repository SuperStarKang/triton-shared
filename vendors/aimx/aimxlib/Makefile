CXX ?= g++
AR ?= ar

PIM_SW ?= /home/yonsei_park/pim_aimx_sw/pim_sw

BUILDDIR := build
LIBDIR := lib
BINDIR := bin
INCLUDEDIR := include

CXXFLAGS ?= -O2 -g
CXXFLAGS += -std=c++17 -Wall -Wextra -fPIC -I$(INCLUDEDIR) -I$(PIM_SW)/include
LDFLAGS += -L$(PIM_SW)/lib -Wl,-rpath,$(PIM_SW)/lib -lpim -pthread

LIB_STATIC := $(LIBDIR)/libaimxgemm.a
LIB_SHARED := $(LIBDIR)/libaimxgemm.so
BENCH := $(BINDIR)/benchmark_gemm

SRC := src/aimx_gemm.cpp
OBJ := $(BUILDDIR)/aimx_gemm.o

.PHONY: all clean test

all: $(LIB_STATIC) $(LIB_SHARED) $(BENCH)

$(BUILDDIR) $(LIBDIR) $(BINDIR):
	mkdir -p $@

$(OBJ): $(SRC) $(INCLUDEDIR)/aimx_gemm.h | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(LIB_STATIC): $(OBJ) | $(LIBDIR)
	$(AR) rcs $@ $<

$(LIB_SHARED): $(OBJ) | $(LIBDIR)
	$(CXX) -shared -o $@ $< $(LDFLAGS)

$(BENCH): examples/benchmark_gemm.cpp $(LIB_SHARED) | $(BINDIR)
	$(CXX) $(CXXFLAGS) $< -L$(LIBDIR) -Wl,-rpath,$(CURDIR)/$(LIBDIR) -laimxgemm $(LDFLAGS) -o $@

test: $(BENCH)
	$(BENCH) -b 1 -m 1 -k 256 -n 4096 -r 1 -v 0

clean:
	rm -rf $(BUILDDIR) $(LIBDIR)/libaimxgemm.a $(LIBDIR)/libaimxgemm.so $(BENCH)
