# ============================================================================
# tt-abiogenesis — Build System (C++20 Portable CPU + Dual Grayskull RISC-V)
#   make cpu        -> Portable standalone Linux binary (zero tt-metal deps)
#   make tt         -> Dual Tenstorrent Grayskull (e150 + e75) hardware binary
#   make test       -> CPU + ASan/UBSan unit, fuzz & adversarial test suite
#   make test-tt    -> Live Dual-Grayskull hardware parity & audit suite
#   make clean      -> Remove compiled binaries
# ============================================================================

TT_METAL_HOME ?= /home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/repos/tt-metal
TT_BUILD      ?= $(TT_METAL_HOME)/build_Release

CXX_CPU       ?= g++
CXX_TT        := /usr/bin/clang++-17

HEADERS       := $(wildcard include/*.hpp)
UNAME_M       := $(shell uname -m)
ARCH_FLAGS    := $(if $(filter x86_64 amd64,$(UNAME_M)),-mavx2 -mfma,)

CXXFLAGS_CPU  := -std=c++20 -O3 $(ARCH_FLAGS) -fPIC -Wall -Wextra -Wno-unused-parameter -Iinclude
LDFLAGS_CPU   := -lpthread

# Tenstorrent Grayskull tt-metal v0.55.0 flags (clang++-17 + LLVM libc++ ABI)
CPM_INCLUDES  := $(addprefix -I,$(wildcard $(TT_METAL_HOME)/.cpmcache/*/*/include))
REFLECT_INC   := $(addprefix -isystem ,$(wildcard $(TT_METAL_HOME)/.cpmcache/reflect/*))

CXXFLAGS_TT   := -stdlib=libc++ -std=c++20 -O3 -mavx2 -mfma -fPIC -DTT_METAL_ENABLED \
                 -Wno-deprecated-declarations -Wno-c99-designator -Wno-shift-op-parentheses \
                 -DBOOST_CONTAINER_NO_LIB -DBOOST_CONTAINER_STATIC_LINK -DFMT_HEADER_ONLY=1 \
                 -Iinclude \
                 -I$(TT_METAL_HOME)/ttnn \
                 -I$(TT_METAL_HOME)/ttnn/cpp \
                 -I$(TT_METAL_HOME)/ttnn/cpp/ttnn/deprecated \
                 -I$(TT_METAL_HOME)/ttnn/cpp/ttnn/experimental/tt_lib \
                 -I$(TT_METAL_HOME)/tt_metal \
                 -I$(TT_METAL_HOME)/tt_metal/api \
                 -I$(TT_METAL_HOME)/tt_metal/include \
                 -I$(TT_METAL_HOME)/tt_metal/hostdevcommon/api \
                 -I$(TT_METAL_HOME)/tt_metal/third_party/umd/device/api \
                 $(CPM_INCLUDES) \
                 -isystem $(TT_METAL_HOME)/tt_metal/third_party/tracy/public \
                 $(REFLECT_INC)

LDFLAGS_TT    := -stdlib=libc++ -lc++ -lc++abi \
                 -Wl,-rpath,$(TT_BUILD)/lib \
                 -Wl,-rpath,$(TT_BUILD)/ttnn \
                 -Wl,-rpath,$(TT_BUILD)/tt_metal \
                 -Wl,-rpath,$(TT_BUILD)/tt_metal/third_party/umd/device \
                 $(TT_BUILD)/lib/_ttnn.so \
                 $(TT_BUILD)/lib/libtt_metal.so \
                 $(TT_BUILD)/lib/libdevice.so \
                 -ldl -lpthread -latomic

.PHONY: all cpu tt test test-asan test-tt clean

all: cpu

bin:
	mkdir -p bin

cpu: bin/tt-abiogenesis
bin/tt-abiogenesis: src/main.cpp $(HEADERS) | bin
	$(CXX_CPU) $(CXXFLAGS_CPU) -o $@ src/main.cpp $(LDFLAGS_CPU)

tt: bin/tt-abiogenesis-tt
bin/tt-abiogenesis-tt: src/main.cpp $(HEADERS) | bin
	$(CXX_TT) $(CXXFLAGS_TT) -o $@ src/main.cpp $(LDFLAGS_TT)

bin/test_suite_asan: tests/test_suite.cpp $(HEADERS) | bin
	$(CXX_CPU) -std=c++20 -O2 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Wno-unused-parameter -Iinclude -o $@ tests/test_suite.cpp $(LDFLAGS_CPU)

test: cpu bin/test_suite_asan
	./bin/test_suite_asan
	./bin/tt-abiogenesis audit
	./bin/tt-abiogenesis hw-info

test-asan: bin/test_suite_asan
	./bin/test_suite_asan

test-tt: tt
	ARCH_NAME=grayskull TT_METAL_HOME=$(TT_METAL_HOME) ./bin/tt-abiogenesis-tt audit --mode dual

clean:
	rm -rf bin
