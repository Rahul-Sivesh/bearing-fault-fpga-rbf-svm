#!/bin/bash
# Re-run both testbenches with Verilator (Linux). Run from this sim/ folder.
set -e
python3 ../tb/make_tb_vectors.py .
verilator --binary --timing -Wno-fatal -Wno-WIDTH -O2 ../rtl/svm_core.v ../tb/tb_svm_core.sv --top-module tb_svm_core -o tb_core
./obj_dir/tb_core +Z=tv_test_z.mem   +EXP=tv_test_exp.mem   +N=1534
./obj_dir/tb_core +Z=tv_unseen_z.mem +EXP=tv_unseen_exp.mem +N=2817
verilator --binary --timing -Wno-fatal -Wno-WIDTH -O2 ../rtl/svm_core.v ../rtl/svm_top.v ../tb/tb_svm_top.sv --top-module tb_svm_top -o tb_top
./obj_dir/tb_top +NS=150
