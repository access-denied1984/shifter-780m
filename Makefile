CXX ?= c++
CXXFLAGS ?= -O2 -g -std=c++20 -Wall -Wextra -Wshadow -Wno-missing-field-initializers
WITH_HSA ?= 0
BUILD := build
SRC := src
OBJS := $(BUILD)/vk.o $(BUILD)/checkpoint.o $(BUILD)/exl3_loader.o $(BUILD)/model.o $(BUILD)/prefill.o $(BUILD)/inkling.o $(BUILD)/qwen4.o $(BUILD)/vision.o $(BUILD)/dspark.o $(BUILD)/spec.o $(BUILD)/sampler.o $(BUILD)/tool_grammar.o $(BUILD)/serve.o $(BUILD)/main.o
SHADERS := $(wildcard $(SRC)/shaders/*.comp $(SRC)/shaders/*.glsl)

# ---- Optional native gfx1103 kernels (HIP via clang) on ROCr / ROCm ----
ROCR_PREFIX ?= $(if $(wildcard probes/rocr-local/root/opt/rocm/include),$(abspath probes/rocr-local/root)/opt/rocm,/opt/rocm)
ROCR_USR    ?= $(if $(wildcard probes/rocr-local/root/usr/lib),$(abspath probes/rocr-local/root)/usr/lib,)
HIPCC := clang -x hip --offload-arch=gfx1103 --offload-device-only --no-gpu-bundle-output -nogpulib -nogpuinc -O3 -std=c++17
HSA_INC := -I$(ROCR_PREFIX)/include
ifneq ($(ROCR_USR),)
  HSA_LINK := -L$(ROCR_PREFIX)/lib -Wl,-rpath-link,$(ROCR_USR) -lhsa-runtime64 -Wl,--disable-new-dtags,-rpath,$(ROCR_PREFIX)/lib:$(ROCR_USR)
else
  HSA_LINK := -L$(ROCR_PREFIX)/lib -lhsa-runtime64 -Wl,--disable-new-dtags,-rpath,$(ROCR_PREFIX)/lib
endif

ENGINE_FLAGS := -Ithird_party
ENGINE_DEPS :=
ENGINE_LIBS := -lvulkan
ifeq ($(WITH_HSA),1)
  OBJS += $(BUILD)/hsa_rt.o
  ENGINE_FLAGS += -DWITH_HSA $(HSA_INC)
  ENGINE_DEPS += $(BUILD)/hip/a4.hsaco $(BUILD)/hip/gemm.hsaco
  ENGINE_LIBS += $(HSA_LINK)
endif

all: $(BUILD)/engine $(BUILD)/spv/.stamp $(BUILD)/bench_attn $(BUILD)/bench_kvq8 $(BUILD)/bench_router $(BUILD)/bench_bf16b $(BUILD)/bench_exl3moe $(BUILD)/bench_fa $(BUILD)/bench_gemm_vk $(BUILD)/bench_moe_vk

$(BUILD)/%.o: $(SRC)/%.cpp $(wildcard $(SRC)/*.hpp)
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(ENGINE_FLAGS) -c $< -o $@

$(BUILD)/tool_grammar_test: tests/tool_grammar_test.cpp $(BUILD)/tool_grammar.o $(BUILD)/sampler.o
	$(CXX) $(CXXFLAGS) $< $(BUILD)/tool_grammar.o $(BUILD)/sampler.o -o $@

test-grammar: $(BUILD)/tool_grammar_test
	$(BUILD)/tool_grammar_test

$(BUILD)/engine: $(OBJS) $(ENGINE_DEPS)
	$(CXX) $(CXXFLAGS) $(OBJS) -o $@ $(ENGINE_LIBS)

$(BUILD)/bench_kvq8: bench/bench_kvq8.cpp $(BUILD)/vk.o
	$(CXX) $(CXXFLAGS) $< $(BUILD)/vk.o -o $@ -lvulkan

$(BUILD)/bench_attn: bench/bench_attn.cpp $(BUILD)/vk.o
	$(CXX) $(CXXFLAGS) $< $(BUILD)/vk.o -o $@ -lvulkan

$(BUILD)/bench_router: bench/bench_router.cpp $(BUILD)/vk.o
	$(CXX) $(CXXFLAGS) $< $(BUILD)/vk.o -o $@ -lvulkan

$(BUILD)/bench_bf16b: bench/bench_bf16b.cpp $(BUILD)/vk.o
	$(CXX) $(CXXFLAGS) $< $(BUILD)/vk.o -o $@ -lvulkan

$(BUILD)/bench_exl3moe: bench/bench_exl3moe.cpp $(BUILD)/vk.o
	$(CXX) $(CXXFLAGS) $< $(BUILD)/vk.o -o $@ -lvulkan

$(BUILD)/bench_fa: bench/bench_fa.cpp $(BUILD)/vk.o
	$(CXX) $(CXXFLAGS) $< $(BUILD)/vk.o -o $@ -lvulkan

$(BUILD)/bench_gemm_vk: bench/bench_gemm_vk.cpp $(BUILD)/vk.o
	$(CXX) $(CXXFLAGS) $< $(BUILD)/vk.o -o $@ -lvulkan

$(BUILD)/bench_moe_vk: bench/bench_moe_vk.cpp $(BUILD)/vk.o
	$(CXX) $(CXXFLAGS) $< $(BUILD)/vk.o -o $@ -lvulkan

$(BUILD)/spv/.stamp: $(SHADERS)
	sh $(SRC)/shaders/build.sh $(BUILD)/spv
	@touch $@

clean:
	rm -rf $(BUILD)

.PHONY: all clean hip test-grammar

$(BUILD)/hip/%.hsaco: hip/%.hip hip/hipmini.h
	@mkdir -p $(BUILD)/hip
	$(HIPCC) -o $@ $<

$(BUILD)/hsa_rt.o: $(SRC)/hsa_rt.cpp $(SRC)/hsa_rt.hpp
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(HSA_INC) -c $< -o $@

$(BUILD)/bench_gemm: hip/bench_gemm.cpp $(BUILD)/hsa_rt.o $(BUILD)/hip/gemm.hsaco
	$(CXX) $(CXXFLAGS) hip/bench_gemm.cpp $(BUILD)/hsa_rt.o -o $@ $(HSA_LINK)

$(BUILD)/shi4_fit.o: $(SRC)/shi4_fit.cpp $(SRC)/shi4_fit.hpp $(SRC)/hsa_rt.hpp
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/test_fit: hip/test_fit.cpp $(BUILD)/shi4_fit.o $(BUILD)/hsa_rt.o $(BUILD)/hip/fit.hsaco
	$(CXX) $(CXXFLAGS) hip/test_fit.cpp $(BUILD)/shi4_fit.o $(BUILD)/hsa_rt.o -o $@ $(HSA_LINK)

$(BUILD)/make_shi4: tools/make_shi4.cpp $(BUILD)/shi4_fit.o $(BUILD)/vk_fit.o $(BUILD)/vk.o $(BUILD)/hsa_rt.o $(BUILD)/hip/fit.hsaco $(BUILD)/spv/.stamp
	$(CXX) $(CXXFLAGS) -Ithird_party $(HSA_INC) tools/make_shi4.cpp $(BUILD)/shi4_fit.o $(BUILD)/vk_fit.o $(BUILD)/vk.o $(BUILD)/hsa_rt.o -o $@ -lvulkan $(HSA_LINK)

$(BUILD)/convert_inkling_shi4: tools/convert_inkling_shi4.cpp $(BUILD)/vk_fit.o $(BUILD)/vk.o $(BUILD)/spv/.stamp
	$(CXX) $(CXXFLAGS) -Ithird_party tools/convert_inkling_shi4.cpp $(BUILD)/vk_fit.o $(BUILD)/vk.o -o $@ -lvulkan

$(BUILD)/convert_qwen4_shi4: tools/convert_qwen4_shi4.cpp $(BUILD)/vk_fit.o $(BUILD)/vk.o $(BUILD)/spv/.stamp
	$(CXX) $(CXXFLAGS) -Ithird_party tools/convert_qwen4_shi4.cpp $(BUILD)/vk_fit.o $(BUILD)/vk.o -o $@ -lvulkan

$(BUILD)/test_a4: hip/test_a4.cpp $(BUILD)/hsa_rt.o $(BUILD)/hip/a4.hsaco $(BUILD)/hip/gemm.hsaco
	$(CXX) $(CXXFLAGS) hip/test_a4.cpp $(BUILD)/hsa_rt.o -o $@ $(HSA_LINK)

$(BUILD)/bench_moe: hip/bench_moe.cpp $(BUILD)/hsa_rt.o $(BUILD)/hip/a4.hsaco $(BUILD)/hip/gemm.hsaco
	$(CXX) $(CXXFLAGS) hip/bench_moe.cpp $(BUILD)/hsa_rt.o -o $@ $(HSA_LINK)

hip: $(BUILD)/bench_gemm $(BUILD)/test_fit $(BUILD)/make_shi4 $(BUILD)/test_a4 $(BUILD)/bench_moe
