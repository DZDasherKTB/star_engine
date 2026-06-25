# ============================================================================
# Makefile — STAR Engine Simulation Build System
# Uses Verilator (cycle-accurate) + cocotb (Python testbench)
# IIT Jammu, 2026
# ============================================================================

# ── Simulation target ──────────────────────────────────────────────────────
SIM      ?= verilator
TOPLEVEL ?= star_top
MODULE   ?= cocotb_tests

# ── RTL sources (in dependency order) ─────────────────────────────────────
VERILOG_SOURCES  = $(RTL_DIR)/exp_unit.sv
VERILOG_SOURCES += $(RTL_DIR)/mac_pe.sv
VERILOG_SOURCES += $(RTL_DIR)/systolic_array.sv
VERILOG_SOURCES += $(RTL_DIR)/online_softmax.sv
VERILOG_SOURCES += $(RTL_DIR)/pv_multiply.sv
VERILOG_SOURCES += $(RTL_DIR)/star_top.sv

# ── Paths ──────────────────────────────────────────────────────────────────
RTL_DIR     = ../rtl
RESULTS_DIR = ../results

# ── Verilator flags ────────────────────────────────────────────────────────
EXTRA_ARGS  = --timing
EXTRA_ARGS += --sv
EXTRA_ARGS += -Wno-WIDTH -Wno-LITENDIAN -Wno-IMPLICIT
EXTRA_ARGS += --coverage
EXTRA_ARGS += --trace
EXTRA_ARGS += --trace-structs

# ── cocotb discovery ───────────────────────────────────────────────────────
include $(shell cocotb-config --makefiles)/Makefile.sim

# ── Clean ──────────────────────────────────────────────────────────────────
clean:
	rm -rf sim_build __pycache__ results.xml *.vcd *.fst dump.* \
	       covhtmlreport coverage.dat

# ── Run individual module tests ────────────────────────────────────────────
test_mac:
	$(MAKE) TOPLEVEL=mac_pe MODULE=cocotb_tests TESTCASE=test_mac_pe

test_systolic:
	$(MAKE) TOPLEVEL=systolic_array MODULE=cocotb_tests TESTCASE=test_systolic

test_traffic:
	$(MAKE) TOPLEVEL=star_top MODULE=cocotb_tests TESTCASE=test_memory_traffic

test_accuracy:
	$(MAKE) TOPLEVEL=star_top MODULE=cocotb_tests TESTCASE=test_numerical_accuracy

test_all:
	$(MAKE) TOPLEVEL=star_top MODULE=cocotb_tests

.PHONY: clean test_mac test_systolic test_traffic test_accuracy test_all
