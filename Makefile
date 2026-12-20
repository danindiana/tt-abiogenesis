# ============================================================================
# tt-abiogenesis — Build System (C++20 CPU + Dual Grayskull + C-ABI + Ratatui)
#   make cpu        -> Portable standalone Linux binary (zero tt-metal deps)
#   make tt         -> Dual Tenstorrent Grayskull (e150 + e75) hardware binary
#   make capi       -> Portable CPU C99 FFI shared library (lib/libtt_abio_capi.so)
#   make capi-tt    -> Dual-Grayskull C99 FFI shared library (lib/libtt_abio_capi_tt.so)
#   make tui        -> Portable Ratatui Rust TUI (bin/tt-abio-tui)
#   make tui-tt     -> Live Dual-Grayskull Ratatui Rust TUI (bin/tt-abio-tui-tt)
#   make test       -> ASan/UBSan C++ suite + CPU audit + Rust Ratatui tests
#   make test-tt    -> Live Dual-Grayskull 196-core parity audit + TUI render check
#   make clean      -> Remove compiled artifacts
# ============================================================================

TT_METAL_HOME ?= /home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/repos/tt-metal
TT_BUILD      ?= $(TT_METAL_HOME)/build_Release

CXX_CPU       ?= g++
CXX_TT        := /usr/bin/clang++-17

HEADERS       := $(wildcard include/*.hpp include/*.h)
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

.PHONY: all cpu tt capi capi-tt tui tui-tt test test-asan test-tt clean

all: cpu capi tui

bin lib:
	mkdir -p $@

cpu: bin/tt-abiogenesis
bin/tt-abiogenesis: src/main.cpp $(HEADERS) | bin
	$(CXX_CPU) $(CXXFLAGS_CPU) -o $@ src/main.cpp $(LDFLAGS_CPU)

tt: bin/tt-abiogenesis-tt
bin/tt-abiogenesis-tt: src/main.cpp $(HEADERS) | bin
	$(CXX_TT) $(CXXFLAGS_TT) -o $@ src/main.cpp $(LDFLAGS_TT)

capi: lib/libtt_abio_capi.so
lib/libtt_abio_capi.so: src/tt_abio_capi.cpp $(HEADERS) | lib
	$(CXX_CPU) $(CXXFLAGS_CPU) -shared -o $@ $< $(LDFLAGS_CPU)

capi-tt: lib/libtt_abio_capi_tt.so
lib/libtt_abio_capi_tt.so: src/tt_abio_capi.cpp $(HEADERS) | lib
	$(CXX_TT) $(CXXFLAGS_TT) -shared -o $@ $< $(LDFLAGS_TT)

tui: lib/libtt_abio_capi.so | bin
	cd rust && TT_ABIO_CAPI_LIB=tt_abio_capi sh -c 'cargo build --release --offline || cargo build --release'
	cp rust/target/release/tt-abio-tui bin/tt-abio-tui

tui-tt: lib/libtt_abio_capi_tt.so | bin
	cd rust && TT_ABIO_CAPI_LIB=tt_abio_capi_tt sh -c 'cargo build --release --offline --target-dir target-tt || cargo build --release --target-dir target-tt'
	cp rust/target-tt/release/tt-abio-tui bin/tt-abio-tui-tt

bin/test_suite_asan: tests/test_suite.cpp $(HEADERS) | bin
	$(CXX_CPU) -std=c++20 -O2 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Wno-unused-parameter -Iinclude -o $@ tests/test_suite.cpp $(LDFLAGS_CPU)

test: cpu capi tui bin/test_suite_asan
	./bin/test_suite_asan
	./bin/tt-abiogenesis audit
	./bin/tt-abiogenesis hw-info
	./bin/tt-abio-tui --cpu-only --check-render
	cd rust && TT_ABIO_CAPI_LIB=tt_abio_capi sh -c 'cargo test --offline || cargo test'

test-asan: bin/test_suite_asan
	./bin/test_suite_asan

test-tt: tt tui-tt
	ARCH_NAME=grayskull TT_METAL_HOME=$(TT_METAL_HOME) ./bin/tt-abiogenesis-tt audit --mode dual
	ARCH_NAME=grayskull TT_METAL_HOME=$(TT_METAL_HOME) ./bin/tt-abio-tui-tt --check-render

clean:
	rm -rf bin lib rust/target rust/target-tt
